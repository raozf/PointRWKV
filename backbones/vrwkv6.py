# Copyright (c) Shanghai AI Lab. All rights reserved.
from typing import Sequence
import math, os

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.runner.base_module import BaseModule, ModuleList
from mmcls.models.builder import BACKBONES
from mmcls.models.utils import resize_pos_embed
from mmcls.models.backbones.base_backbone import BaseBackbone

from mmcls_custom.models.utils import DropPath

logger = logging.getLogger(__name__)

T_MAX = 256
HEAD_SIZE = 8
#torch.cuda.reset_peak_memory_stats()
#torch.cuda.empty_cache()  # Clear cache memory
from torch.utils.cpp_extension import load

wkv6_cuda = load(name="wkv6", sources=["backbones/cuda_v6/wkv6_op.cpp", "backbones/cuda_v6/wkv6_cuda.cu"],
                verbose=True, extra_cuda_cflags=["-res-usage", "--use_fast_math", "-O3", "-Xptxas -O3", "--extra-device-vectorization", f"-D_N_={HEAD_SIZE}", f"-D_T_={T_MAX}"])

# 定义适用于点云数据的 shift 函数

class Q_shift(nn.Module):
    def __init__(self, channel_dim):
        super(Q_shift, self).__init__()
        # µ℧ is a learnable parameter vector of the same size as the channel dimension
        self.mu = nn.Parameter(torch.rand(channel_dim))
        self.weights_a = nn.Parameter(torch.randn(1))
        self.weights_b = nn.Parameter(torch.randn(1))
        # self.conv_X = nn.Conv1d(in_channels=channel_dim, out_channels=channel_dim, kernel_size=1, bias=False)
        # self.conv_global = nn.Linear(channel_dim, channel_dim, bias=False)
        # self.linear = nn.Linear(channel_dim, channel_dim, bias=False)
    def forward(self, X):
        B, N, C = X.shape
        C_quarter = C // 2
        # Prepare slices X1, X2, X3, X4
        # Handle edge cases for batches and points by using modulo operations
        X1 = X[:, (torch.arange(N) - 1) % N, :C_quarter]
        X2 = X[:, (torch.arange(N) + 1) % N, C_quarter:]
        # Concatenate X1, and X2 along the channel dimension
        X_star = torch.cat((self.weights_a*X1, self.weights_b*X2), dim=2)
        # Compute BQE formula: X + (1 − µ℧) * X⋆
        output = X +  self.mu * X_star 
        return output
    
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.training and self.drop_prob > 0.:
            keep_prob = 1 - self.drop_prob
            mask = torch.rand(x.size(0), 1, 1, 1, device=x.device) < keep_prob
            x = x / keep_prob * mask  # Scale the output
            return x * mask
        return x
# 定义 CUDA 加速的 WKV_6 函数
class WKV_6(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B, T, C, H, r, k, v, w, u):
        with torch.no_grad():
            assert HEAD_SIZE == C // H
            ctx.B = B
            ctx.T = T
            ctx.C = C
            ctx.H = H
            assert r.is_contiguous()
            assert k.is_contiguous()
            assert v.is_contiguous()
            assert w.is_contiguous()
            assert u.is_contiguous()
            ew = (-torch.exp(w.float())).contiguous()
            ctx.save_for_backward(r, k, v, ew, u)
            y = torch.empty((B, T, C), device=r.device, dtype=torch.float32, memory_format=torch.contiguous_format)
            wkv6_cuda.forward(B, T, C, H, r, k, v, ew, u, y)
            return y

    @staticmethod
    def backward(ctx, gy):
        with torch.no_grad():
            B = ctx.B
            T = ctx.T
            C = ctx.C
            H = ctx.H
            assert gy.is_contiguous()
            r, k, v, ew, u = ctx.saved_tensors
            gr = torch.empty((B, T, C), device=gy.device, dtype=torch.float32, memory_format=torch.contiguous_format)
            gk = torch.empty((B, T, C), device=gy.device, dtype=torch.float32, memory_format=torch.contiguous_format)
            gv = torch.empty((B, T, C), device=gy.device, dtype=torch.float32, memory_format=torch.contiguous_format)
            gw = torch.empty((B, T, C), device=gy.device, dtype=torch.float32, memory_format=torch.contiguous_format)
            gu = torch.empty((B, C), device=gy.device, dtype=torch.float32, memory_format=torch.contiguous_format)
            wkv6_cuda.backward(B, T, C, H, r, k, v, ew, u, gy, gr, gk, gv, gw, gu)
            gu = torch.sum(gu, 0).view(H, C//H)
            return (None, None, None, None, gr, gk, gv, gw, gu)
def RUN_CUDA_RWKV6(B, T, C, H, r, k, v, w, u):
    return WKV_6.apply(B, T, C, H, r, k, v, w, u)


# 定义 VRWKV_SpatialMix_V6 类
class VRWKV_SpatialMix_V6(BaseModule):
    def __init__(self, n_embd, n_head, n_layer, layer_id, shift_mode='pc_shift',
                 shift=1, init_mode='fancy', key_norm=False, with_cls_token=False, 
                 with_cp=False):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.attn_sz = n_embd

        self.n_head = n_head
        self.head_size = self.attn_sz // self.n_head
        assert self.head_size == HEAD_SIZE
        self._init_weights(init_mode)
        self.with_cls_token = with_cls_token
        self.shift = shift
        self.shift_mode = shift_mode
        self.shift_func = Q_shift(channel_dim = 256)  # 使用适用于点云的 shift 函数

        self.key = nn.Linear(self.n_embd, self.attn_sz, bias=False)
        self.value = nn.Linear(self.n_embd, self.attn_sz, bias=False)
        self.receptance = nn.Linear(self.n_embd, self.attn_sz, bias=False)
        self.gate = nn.Linear(self.n_embd, self.attn_sz, bias=False)
        if key_norm:
            self.key_norm = nn.LayerNorm(n_embd)
        else:
            self.key_norm = None
        self.output = nn.Linear(self.attn_sz, n_embd, bias=False)

        self.ln_x = nn.GroupNorm(self.n_head, self.attn_sz, eps=1e-5)
        self.with_cp = with_cp

    def _init_weights(self, init_mode):
        if init_mode=='fancy':
            with torch.no_grad():
                ratio_0_to_1 = self.layer_id / (self.n_layer - 1)  # 0 to 1
                ratio_1_to_almost0 = 1.0 - (self.layer_id / self.n_layer)  # 1 to ~0
                ddd = torch.linspace(0, 1, steps=self.n_embd).unsqueeze(0).unsqueeze(0)

                # fancy time_mix
                self.time_maa_x = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
                self.time_maa_w = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
                self.time_maa_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0))
                self.time_maa_v = nn.Parameter(1.0 - (torch.pow(ddd, ratio_1_to_almost0) + 0.3 * ratio_0_to_1))
                self.time_maa_r = nn.Parameter(1.0 - torch.pow(ddd, 0.5 * ratio_1_to_almost0))
                self.time_maa_g = nn.Parameter(1.0 - torch.pow(ddd, 0.5 * ratio_1_to_almost0))

                TIME_MIX_EXTRA_DIM = 32 # generate TIME_MIX for w,k,v,r,g
                self.time_maa_w1 = nn.Parameter(torch.zeros(self.n_embd, TIME_MIX_EXTRA_DIM*5).uniform_(-1e-4, 1e-4))
#                self.time_maa_w1_1 = nn.Parameter(torch.zeros(self.n_embd, TIME_MIX_EXTRA_DIM*5).uniform_(-1e-4, 1e-4))
                self.time_maa_w2 = nn.Parameter(torch.zeros(5, TIME_MIX_EXTRA_DIM, self.n_embd).uniform_(-1e-4, 1e-4))

                # fancy time_decay
                decay_speed = torch.ones(self.attn_sz)
                for n in range(self.attn_sz):
                    decay_speed[n] = -6 + 5 * (n / (self.attn_sz - 1)) ** (0.7 + 1.3 * ratio_0_to_1)
                self.time_decay = nn.Parameter(decay_speed.reshape(1,1,self.attn_sz))

                TIME_DECAY_EXTRA_DIM = 64
                self.time_decay_w1 = nn.Parameter(torch.zeros(self.n_embd, TIME_DECAY_EXTRA_DIM).uniform_(-1e-4, 1e-4))
                self.time_decay_w2 = nn.Parameter(torch.zeros(TIME_DECAY_EXTRA_DIM, self.attn_sz).uniform_(-1e-4, 1e-4))

                tmp = torch.zeros(self.attn_sz)
                for n in range(self.attn_sz):
                    zigzag = ((n + 1) % 3 - 1) * 0.1
                    tmp[n] = ratio_0_to_1 * (1 - (n / (self.attn_sz - 1))) + zigzag

                self.time_faaaa = nn.Parameter(tmp.reshape(self.n_head, self.head_size))
        else:
            raise NotImplementedError
    def generate_hippo_matrix(self, N, device):
        # 创建一个 N x N 的零矩阵
        hippo_matrix = torch.zeros((N, N), device=device)

        # 计算主对角线及其下方的值
        n_indices = torch.arange(N, device=device).unsqueeze(1)  # 形状 (N, 1)
        k_indices = torch.arange(N, device=device).unsqueeze(0)  # 形状 (1, N)

        # 计算需要的值
        values = torch.sqrt(2 * n_indices + 1) * torch.sqrt(2 * k_indices + 1)

        # 只保留主对角线及其下方的值
        hippo_matrix[n_indices >= k_indices] = values[n_indices >= k_indices]
        return hippo_matrix
    
    def jit_func(self, x):
        device = x.device
        # Mix x with the shifted timestep to produce xk, xv, xr
        B, T, C = x.size()
#        hippo_matrix = self.generate_hippo_matrix(T, device = device)
#        xx = torch.zeros_like(x)  # No shift operation; use zero tensor
        xx = self.shift_func(x)
        xxx = x + xx * self.time_maa_x  # [B, T, C]
        xxx = torch.tanh(xxx @ self.time_maa_w1).view(B*T, 5, -1).transpose(0, 1)
        # [5, B*T, TIME_MIX_EXTRA_DIM]
        xxx = torch.bmm(xxx, self.time_maa_w2).view(5, B, T, -1)
        # [5, B, T, C]
        mw, mk, mv, mr, mg = xxx.unbind(dim=0)
        
        xw = x + xx * (self.time_maa_w + mw)
        xk = x + xx * (self.time_maa_k + mk)
        xv = x + xx * (self.time_maa_v + mv)
        xr = x + xx * (self.time_maa_r + mr)
        xg = x + xx * (self.time_maa_g + mg)

        r = self.receptance(xr)
        k = self.key(xk)
        v = self.value(xv)
        g = F.silu(self.gate(xg))

        ww = torch.tanh(xw @ self.time_decay_w1) @ self.time_decay_w2
        # [B, T, C]
        w = self.time_decay + ww

        return r, k, v, g, w

    def jit_func_2(self, x, g):
        B, T, C = x.size()
        x = x.view(B * T, C)
        x = self.ln_x(x).view(B, T, C)
        x = self.output(x * g)
        return x

    def forward(self, x):
        def _inner_forward(x):
            B, T, C = x.size()

            r, k, v, g, w = self.jit_func(x)
            x = RUN_CUDA_RWKV6(B, T, C, self.n_head, r, k, v, w, u=self.time_faaaa)
            if self.key_norm is not None:
                x = self.key_norm(x)
            return self.jit_func_2(x, g)
        if self.with_cp and x.requires_grad:
            x = torch.utils.checkpoint.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x

# 修改 VRWKV_ChannelMix 类，适配点云数据
class VRWKV_ChannelMix(BaseModule):
    def __init__(self, n_embd, n_head, n_layer, layer_id, shift_mode='pc_shift',
                 shift=1, hidden_rate=4, init_mode='fancy', key_norm=False, 
                 with_cls_token=False, with_cp=False):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.attn_sz = n_embd
        self.n_head = n_head
        self.head_size = self.attn_sz // self.n_head
        assert self.head_size == HEAD_SIZE
        self.with_cp = with_cp
        self._init_weights(init_mode)
        self.with_cls_token = with_cls_token
        self.shift = shift
        self.shift_mode = shift_mode
        self.shift_func = Q_shift(256)  # 使用点云的 shift 函数

        hidden_sz = hidden_rate * n_embd
        self.key = nn.Linear(n_embd, hidden_sz, bias=False)
        if key_norm:
            self.key_norm = nn.LayerNorm(hidden_sz)
        else:
            self.key_norm = None
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(hidden_sz, n_embd, bias=False)

    def _init_weights(self, init_mode):
        if init_mode == 'fancy':
            with torch.no_grad():  # fancy init of time_mix
                ratio_1_to_almost0 = (1.0 - (self.layer_id / self.n_layer))  # 1 to ~0
                x = torch.linspace(0, 1, steps=self.n_embd).unsqueeze(0).unsqueeze(0)
                self.spatial_mix_k = nn.Parameter(torch.pow(x, ratio_1_to_almost0))
                self.spatial_mix_r = nn.Parameter(torch.pow(x, ratio_1_to_almost0))
        else:
            raise NotImplementedError

    def forward(self, x):
        def _inner_forward(x):
            xx = self.shift_func(x)
            xk = x * self.spatial_mix_k + xx * (1 - self.spatial_mix_k)
            xr = x * self.spatial_mix_r + xx * (1 - self.spatial_mix_r)

            k = self.key(xk)
            k = torch.square(torch.relu(k))
            if self.key_norm is not None:
                k = self.key_norm(k)
            kv = self.value(k)
            x = torch.sigmoid(self.receptance(xr)) * kv
            return x
        if self.with_cp and x.requires_grad:
            x = torch.utils.checkpoint.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x

# 修改 Block 类，适配点云数据
class Block(BaseModule):
    def __init__(self, n_embd, n_head, n_layer, layer_id, shift_mode='pc_shift',
                 shift=1, drop_path=0., hidden_rate=4, init_mode='fancy',
                 init_values=None, post_norm=False, key_norm=False, with_cls_token=False,
                 with_cp=False):
        super().__init__()
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        if self.layer_id == 0:
            self.ln0 = nn.LayerNorm(n_embd)

        self.att = VRWKV_SpatialMix_V6(n_embd, n_head, n_layer, layer_id, shift_mode,
                                       shift, init_mode, key_norm=key_norm,
                                       with_cls_token=with_cls_token)

        self.ffn = VRWKV_ChannelMix(n_embd, n_head, n_layer, layer_id, shift_mode,
                                    shift, hidden_rate, init_mode, key_norm=key_norm,
                                    with_cls_token=with_cls_token)
        self.layer_scale = (init_values is not None)
        self.post_norm = post_norm
        if self.layer_scale:
            self.gamma1 = nn.Parameter(init_values * torch.ones((n_embd)), requires_grad=True)
            self.gamma2 = nn.Parameter(init_values * torch.ones((n_embd)), requires_grad=True)
        self.with_cp = with_cp

    def forward(self, x):
        def _inner_forward(x):
            if self.layer_id == 0:
                x = self.ln0(x)
            if self.post_norm:
                if self.layer_scale:
                    x = x + self.drop_path(self.gamma1 * self.ln1(self.att(x)))
                    x = x + self.drop_path(self.gamma2 * self.ln2(self.ffn(x)))
                else:
                    x = x + self.drop_path(self.ln1(self.att(x)))
                    x = x + self.drop_path(self.ln2(self.ffn(x)))
            else:
                if self.layer_scale:
                    x = x + self.drop_path(self.gamma1 * self.att(self.ln1(x)))
                    x = x + self.drop_path(self.gamma2 * self.ffn(self.ln2(x)))
                else:
                    x = x + self.drop_path(self.att(self.ln1(x)))
                    x = x + self.drop_path(self.ffn(self.ln2(x)))
            return x
        if self.with_cp and x.requires_grad:
            x = torch.utils.checkpoint.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x

# 定义 VRWKV6 主干网络，适配点云数据
@BACKBONES.register_module()
class VRWKV6(BaseBackbone):
    def __init__(self,
                 embed_dims=192,
                 num_heads=4,
                 depth=12,
                 drop_path_rate=0.,
                 shift=1,
                 shift_mode='pc_shift',
                 init_mode='fancy',
                 post_norm=False,
                 key_norm=False,
                 init_values=None,
                 hidden_rate=4,
                 final_norm=True,
                 output_cls_token=False,
                 with_cls_token=False,
                 with_cp=False):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_extra_tokens = 0
        self.num_layers = depth
        self.drop_path_rate = drop_path_rate

        # 设置 cls_token
        if output_cls_token:
            assert with_cls_token is True, f'with_cls_token must be True if ' \
                f'set output_cls_token to True, but got {with_cls_token}'
        self.with_cls_token = with_cls_token
        self.output_cls_token = output_cls_token
        if self.with_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dims))

        self.drop_after_pos = nn.Dropout(p=0.)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.layers = ModuleList()
        for i in range(self.num_layers):
            self.layers.append(Block(
                n_embd=embed_dims,
                n_head=num_heads,
                n_layer=depth,
                layer_id=i,
                shift=shift,
                shift_mode=shift_mode,
                hidden_rate=hidden_rate,
                drop_path=dpr[i],
                init_mode=init_mode,
                post_norm=post_norm,
                key_norm=key_norm,
                init_values=init_values,
                with_cls_token=with_cls_token,
                with_cp=with_cp
            ))
        self.final_norm = final_norm
        if final_norm:
            self.ln1 = nn.LayerNorm(self.embed_dims)
    def forward(self, x):
        B, N, C = x.size()
        if self.with_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat((x, cls_tokens), dim=1)
        x = self.drop_after_pos(x)
        outs = []
        for i, layer in enumerate(self.layers):
            x = layer(x)

            if i == len(self.layers) - 1 and self.final_norm:
                x = self.ln1(x)
            # 您可以根据需要设置输出
            outs.append(x)
        return outs