
import math
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from mamba_ssm import Mamba

from model.ctrgcn import (
    import_class,
    conv_init,
    bn_init,
    unit_tcn,
    unit_gcn,
    TCN_GCN_unit,
    MultiScale_TemporalConv,
)


class TemporalMambaAdapter(nn.Module):
    """
    In-block temporal adapter.
    Input/Output: [N, C, T, V]
    """

    def __init__(self, channels, d_state=16, d_conv=4, expand=2, drop=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.mamba = Mamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.drop = nn.Dropout(drop)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        n, c, t, v = x.shape
        y = x.permute(0, 3, 2, 1).contiguous().view(n * v, t, c)
        y = self.norm(y)
        y = self.mamba(y)
        y = y.view(n, v, t, c).permute(0, 3, 2, 1).contiguous()
        return x + self.alpha * self.drop(y)


class TCN_GCN_Mamba_unit(nn.Module):
    """
    x -> GCN -> TemporalMambaAdapter -> original temporal conv -> residual -> ReLU
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        A,
        stride=1,
        residual=True,
        adaptive=True,
        kernel_size=5,
        dilations=(1, 2),
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_drop=0.0,
    ):
        super().__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive)
        self.tmamba = TemporalMambaAdapter(
            out_channels,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            drop=mamba_drop,
        )
        self.tcn1 = MultiScale_TemporalConv(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilations=dilations,
            residual=False,
        )
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        y = self.gcn1(x)
        y = self.tmamba(y)
        y = self.tcn1(y)
        y = y + self.residual(x)
        y = self.relu(y)
        return y


def _parse_stage_ids(mamba_stages):
    if isinstance(mamba_stages, int):
        return {mamba_stages}
    if isinstance(mamba_stages, str):
        return {int(x) for x in mamba_stages.split(',') if x.strip()}
    return set(mamba_stages)


def _build_backbone(
    obj,
    A,
    adaptive,
    in_channels,
    num_person,
    num_point,
    mamba_stages,
    mamba_d_state,
    mamba_d_conv,
    mamba_expand,
    mamba_drop,
):
    obj.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
    base_channel = 64
    stages = _parse_stage_ids(mamba_stages)

    def make_block(stage_id, in_c, out_c, stride=1, residual=True):
        if stage_id in stages:
            return TCN_GCN_Mamba_unit(
                in_c,
                out_c,
                A,
                stride=stride,
                residual=residual,
                adaptive=adaptive,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
                mamba_drop=mamba_drop,
            )
        return TCN_GCN_unit(
            in_c,
            out_c,
            A,
            stride=stride,
            residual=residual,
            adaptive=adaptive,
        )

    obj.l1 = make_block(1, in_channels, base_channel, residual=False)
    obj.l2 = make_block(2, base_channel, base_channel)
    obj.l3 = make_block(3, base_channel, base_channel)
    obj.l4 = make_block(4, base_channel, base_channel)
    obj.l5 = make_block(5, base_channel, base_channel * 2, stride=2)
    obj.l6 = make_block(6, base_channel * 2, base_channel * 2)
    obj.l7 = make_block(7, base_channel * 2, base_channel * 2)
    obj.l8 = make_block(8, base_channel * 2, base_channel * 4, stride=2)
    obj.l9 = make_block(9, base_channel * 4, base_channel * 4)
    obj.l10 = make_block(10, base_channel * 4, base_channel * 4)
    obj.fc = nn.Linear(base_channel * 4, obj.num_class)
    nn.init.normal_(obj.fc.weight, 0, math.sqrt(2.0 / obj.num_class))
    bn_init(obj.data_bn, 1)
    return base_channel


def _build_text_heads(obj, head):
    obj.linear_head = nn.ModuleDict()
    obj.logit_scale = nn.Parameter(torch.ones(1, 5) * np.log(1 / 0.07))

    obj.part_list = nn.ModuleList()
    for _ in range(4):
        obj.part_list.append(nn.Linear(256, 512))

    obj.head = head
    if 'ViT-B/32' in obj.head:
        obj.linear_head['ViT-B/32'] = nn.Linear(256, 512)
        conv_init(obj.linear_head['ViT-B/32'])

    if 'ViT-B/16' in obj.head:
        obj.linear_head['ViT-B/16'] = nn.Linear(256, 512)
        conv_init(obj.linear_head['ViT-B/16'])

    if 'ViT-L/14' in obj.head:
        obj.linear_head['ViT-L/14'] = nn.Linear(256, 768)
        conv_init(obj.linear_head['ViT-L/14'])

    if 'ViT-L/14@336px' in obj.head:
        obj.linear_head['ViT-L/14@336px'] = nn.Linear(256, 768)
        conv_init(obj.linear_head['ViT-L/14@336px'])

    if 'RN50x64' in obj.head:
        obj.linear_head['RN50x64'] = nn.Linear(256, 1024)
        conv_init(obj.linear_head['RN50x64'])

    if 'RN50x16' in obj.head:
        obj.linear_head['RN50x16'] = nn.Linear(256, 768)
        conv_init(obj.linear_head['RN50x16'])


class _BaseGAPMambaNTU(nn.Module):
    def __init__(
        self,
        num_class=60,
        num_point=25,
        num_person=2,
        graph=None,
        graph_args=dict(),
        in_channels=3,
        drop_out=0,
        adaptive=True,
        head=['ViT-B/32'],
        k=0,
        mamba_stages=(10,),
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_drop=0.0,
        part_indices=None,
    ):
        super().__init__()
        if graph is None:
            raise ValueError()
        Graph = import_class(graph)
        self.graph = Graph(**graph_args)
        A = self.graph.A

        self.A_vector = self.get_A(graph, k).float()
        self.num_class = num_class
        self.num_point = num_point

        _build_backbone(
            self,
            A=A,
            adaptive=adaptive,
            in_channels=in_channels,
            num_person=num_person,
            num_point=num_point,
            mamba_stages=mamba_stages,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
            mamba_drop=mamba_drop,
        )
        _build_text_heads(self, head)

        if drop_out:
            self.drop_out = nn.Dropout(drop_out)
        else:
            self.drop_out = lambda x: x

        if part_indices is None:
            raise ValueError('part_indices must be provided')
        self.head_list = torch.tensor(part_indices['head'], dtype=torch.long)
        self.hand_list = torch.tensor(part_indices['hand'], dtype=torch.long)
        self.foot_list = torch.tensor(part_indices['foot'], dtype=torch.long)
        self.hip_list = torch.tensor(part_indices['hip'], dtype=torch.long)

    def get_A(self, graph, k):
        Graph = import_class(graph)()
        A_outward = Graph.A_outward_binary
        I = np.eye(Graph.num_node)
        if k == 0:
            return torch.from_numpy(I)
        return torch.from_numpy(I - np.linalg.matrix_power(A_outward, k))

    def _forward_backbone(self, x):
        if len(x.shape) == 3:
            n, t, vc = x.shape
            x = x.view(n, t, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)

        n, c, t, v, m = x.size()
        x = rearrange(x, 'n c t v m -> (n m t) v c', m=m, v=v).contiguous()
        x = self.A_vector.to(x.device).expand(n * m * t, -1, -1) @ x
        x = rearrange(x, '(n m t) v c -> n (m v c) t', m=m, t=t).contiguous()
        x = self.data_bn(x)
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous().view(n * m, c, t, v)

        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.l8(x)
        x = self.l9(x)
        x = self.l10(x)
        return x, n, m

    def _part_features(self, x, n, m):
        c_new = x.size(1)
        t_new = x.size(2)
        v = x.size(3)
        feature = x.view(n, m, c_new, t_new, v)

        head_list = self.head_list.to(x.device)
        hand_list = self.hand_list.to(x.device)
        foot_list = self.foot_list.to(x.device)
        hip_list = self.hip_list.to(x.device)

        head_feature = self.part_list[0](feature[:, :, :, :, head_list].mean(4).mean(3).mean(1))
        hand_feature = self.part_list[1](feature[:, :, :, :, hand_list].mean(4).mean(3).mean(1))
        foot_feature = self.part_list[2](feature[:, :, :, :, foot_list].mean(4).mean(3).mean(1))
        hip_feature = self.part_list[3](feature[:, :, :, :, hip_list].mean(4).mean(3).mean(1))

        return [head_feature, hand_feature, hip_feature, foot_feature]

    def forward(self, x):
        x, n, m = self._forward_backbone(x)
        part_feature_list = self._part_features(x, n, m)

        c_new = x.size(1)
        x = x.view(n, m, c_new, -1)
        x = x.mean(3).mean(1)

        feature_dict = {}
        for name in self.head:
            feature_dict[name] = self.linear_head[name](x)

        x = self.drop_out(x)
        return self.fc(x), feature_dict, self.logit_scale, part_feature_list


class Model_lst_4part_mamba(_BaseGAPMambaNTU):
    def __init__(
        self,
        num_class=60,
        num_point=25,
        num_person=2,
        graph=None,
        graph_args=dict(),
        in_channels=3,
        drop_out=0,
        adaptive=True,
        head=['ViT-B/32'],
        k=0,
        mamba_stages=(10,),
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_drop=0.0,
    ):
        super().__init__(
            num_class=num_class,
            num_point=num_point,
            num_person=num_person,
            graph=graph,
            graph_args=graph_args,
            in_channels=in_channels,
            drop_out=drop_out,
            adaptive=adaptive,
            head=head,
            k=k,
            mamba_stages=mamba_stages,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
            mamba_drop=mamba_drop,
            part_indices={
                'head': [2, 3, 20],
                'hand': [4, 5, 6, 7, 8, 9, 10, 11, 21, 22, 23, 24],
                'foot': [12, 13, 14, 15, 16, 17, 18, 19],
                'hip': [0, 1, 2, 12, 16],
            },
        )


class Model_lst_4part_bone_mamba(_BaseGAPMambaNTU):
    def __init__(
        self,
        num_class=60,
        num_point=25,
        num_person=2,
        graph=None,
        graph_args=dict(),
        in_channels=3,
        drop_out=0,
        adaptive=True,
        head=['ViT-B/32'],
        k=1,
        mamba_stages=(10,),
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_drop=0.0,
    ):
        super().__init__(
            num_class=num_class,
            num_point=num_point,
            num_person=num_person,
            graph=graph,
            graph_args=graph_args,
            in_channels=in_channels,
            drop_out=drop_out,
            adaptive=adaptive,
            head=head,
            k=k,
            mamba_stages=mamba_stages,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
            mamba_drop=mamba_drop,
            part_indices={
                'head': [2, 3],
                'hand': [4, 5, 6, 7, 8, 9, 10, 11, 20, 22, 23, 24],
                'foot': [12, 13, 14, 15, 16, 17, 18, 19],
                'hip': [0, 1, 12, 16],
            },
        )
