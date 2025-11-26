import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import math
from torch.utils.cpp_extension import load

# Define the maximum sequence length (adjust as needed)
T_MAX = 1024  # For example, set T_MAX to 1024

# Load the custom CUDA extension
wkv_cuda = load(
    name="wkv",
    sources=["backbones/cuda/wkv_op.cpp", 
             "backbones/cuda/wkv_cuda.cu"],
    verbose=True,
    extra_cuda_cflags=[
        '-res-usage', '--maxrregcount=60', '--use_fast_math', '-O3',
        '-Xptxas', '-O3', f'-DTmax={T_MAX}'
    ]
)

# DropPath implementation (Stochastic Depth)
class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in residual blocks)."""
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)
    
def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths per sample."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    # Generate binary tensor mask
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

# WKV autograd Function
class WKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B, T, C, w, u, k, v):
        # Save tensors for backward
        ctx.save_for_backward(w, u, k, v)
        ctx.B = B
        ctx.T = T
        ctx.C = C

        # Prepare output tensor
        y = torch.empty((B, T, C), device='cuda', memory_format=torch.contiguous_format)

        # Call the CUDA forward function
        wkv_cuda.forward(B, T, C, w, u, k, v, y)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        B = ctx.B
        T = ctx.T
        C = ctx.C
        w, u, k, v = ctx.saved_tensors

        # Prepare gradient tensors
        gw = torch.zeros((B, C), device='cuda')
        gu = torch.zeros((B, C), device='cuda')
        gk = torch.zeros((B, T, C), device='cuda')
        gv = torch.zeros((B, T, C), device='cuda')

        # Call the CUDA backward function
        wkv_cuda.backward(B, T, C, w, u, k, v, grad_y.contiguous(), gw, gu, gk, gv)

        # Sum over the batch dimension
        gw = torch.sum(gw, dim=0)
        gu = torch.sum(gu, dim=0)

        return (None, None, None, gw, gu, gk, gv)
    
def RUN_CUDA(B, T, C, w, u, k, v):
    return WKV.apply(B, T, C, w, u, k, v)

# Point Cloud Embedding module
class PointCloudEmbed(nn.Module):
    """Embedding layer for point cloud data."""
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.proj = nn.Linear(in_channels, embed_dim)
    def forward(self, x):
        # x shape: [B, N, C_in]
        x = self.proj(x)  # [B, N, embed_dim]
        return x

# VRWKV Spatial Mix module adapted for point clouds
class VRWKV_SpatialMix(nn.Module):
    def __init__(self, n_embd, n_layer, layer_id,
                 init_mode='fancy',
                 key_norm=False, with_cp=False):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.device = None
        
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        if key_norm:
            self.key_norm = nn.LayerNorm(n_embd)
        else:
            self.key_norm = None
        self.output = nn.Linear(n_embd, n_embd, bias=False)
        
        self._init_weights(init_mode)
        self.with_cp = with_cp

    def _init_weights(self, init_mode):
        if init_mode == 'fancy':
            with torch.no_grad():
                ratio_0_to_1 = self.layer_id / (self.n_layer - 1)
                ratio_1_to_almost0 = 1.0 - (self.layer_id / self.n_layer)

                decay_speed = torch.ones(self.n_embd)
                for h in range(self.n_embd):
                    decay_speed[h] = -5 + 8 * (h / (self.n_embd - 1)) ** (0.7 + 1.3 * ratio_0_to_1)
                self.spatial_decay = nn.Parameter(decay_speed)

                zigzag = (torch.tensor([(i + 1) % 3 - 1 for i in range(self.n_embd)]) * 0.5)
                self.spatial_first = nn.Parameter(torch.ones(self.n_embd) * math.log(0.3) + zigzag)

        elif init_mode == 'local':
            self.spatial_decay = nn.Parameter(torch.ones(self.n_embd))
            self.spatial_first = nn.Parameter(torch.ones(self.n_embd))

        elif init_mode == 'global':
            self.spatial_decay = nn.Parameter(torch.zeros(self.n_embd))
            self.spatial_first = nn.Parameter(torch.zeros(self.n_embd))

        else:
            raise NotImplementedError(f"Unknown init_mode: {init_mode}")

    def jit_func(self, x):
        # Mix x to produce k, v, r
        k = self.key(x)
        v = self.value(x)
        r = self.receptance(x)
        sr = torch.sigmoid(r)
        return sr, k, v

    def forward(self, x):
        def _inner_forward(x):
            B, T, C = x.size()
            self.device = x.device

            sr, k, v = self.jit_func(x)
            x = RUN_CUDA(B, T, C, self.spatial_decay / T, self.spatial_first / T, k, v)
            if self.key_norm is not None:
                x = self.key_norm(x)
            x = sr * x
            x = self.output(x)
            return x
        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x

# VRWKV Channel Mix module adapted for point clouds
class VRWKV_ChannelMix(nn.Module):
    def __init__(self, n_embd, n_layer, layer_id,
                 hidden_rate=4, init_mode='fancy',
                 key_norm=False, with_cp=False):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.with_cp = with_cp

        hidden_sz = hidden_rate * n_embd
        self.key = nn.Linear(n_embd, hidden_sz, bias=False)
        if key_norm:
            self.key_norm = nn.LayerNorm(hidden_sz)
        else:
            self.key_norm = None
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(hidden_sz, n_embd, bias=False)

        self._init_weights(init_mode)

    def _init_weights(self, init_mode):
        if init_mode == 'fancy':
            with torch.no_grad():
                ratio_1_to_almost0 = 1.0 - (self.layer_id / self.n_layer)
                x = torch.ones(1, 1, self.n_embd)
                for i in range(self.n_embd):
                    x[0, 0, i] = i / self.n_embd
                self.spatial_mix_k = nn.Parameter(torch.pow(x, ratio_1_to_almost0))
                self.spatial_mix_r = nn.Parameter(torch.pow(x, ratio_1_to_almost0))

        elif init_mode == 'local':
            self.spatial_mix_k = nn.Parameter(torch.ones(1, 1, self.n_embd))
            self.spatial_mix_r = nn.Parameter(torch.ones(1, 1, self.n_embd))

        elif init_mode == 'global':
            self.spatial_mix_k = nn.Parameter(torch.ones(1, 1, self.n_embd) * 0.5)
            self.spatial_mix_r = nn.Parameter(torch.ones(1, 1, self.n_embd) * 0.5)

        else:
            raise NotImplementedError(f"Unknown init_mode: {init_mode}")

    def forward(self, x):
        def _inner_forward(x):
            k = self.key(x)
            k = torch.square(F.relu(k))
            if self.key_norm is not None:
                k = self.key_norm(k)
            kv = self.value(k)
            x = torch.sigmoid(self.receptance(x)) * kv
            return x
        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x

# VRWKV Block adapted for point clouds
class Block(nn.Module):
    def __init__(self, n_embd, n_layer, layer_id,
                 drop_path=0., hidden_rate=4,
                 init_mode='fancy', init_values=None, post_norm=False, key_norm=False,
                 with_cp=False):
        super().__init__()
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        if self.layer_id == 0:
            self.ln0 = nn.LayerNorm(n_embd)

        self.att = VRWKV_SpatialMix(n_embd, n_layer, layer_id, init_mode,
                                    key_norm=key_norm, with_cp=with_cp)
        self.ffn = VRWKV_ChannelMix(n_embd, n_layer, layer_id, hidden_rate,
                                    init_mode, key_norm=key_norm, with_cp=with_cp)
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
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x

# VRWKV Backbone adapted for point clouds
class VRWKV(nn.Module):
    def __init__(self,
                 in_channels=3,
                 out_indices=-1,
                 drop_rate=0.,
                 embed_dims=256,
                 depth=12,
                 drop_path_rate=0.,
                 init_mode='fancy',
                 post_norm=False,
                 key_norm=False,
                 init_values=None,
                 hidden_rate=4,
                 final_norm=True,
                 with_cp=False):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_layers = depth
        self.drop_path_rate = drop_path_rate

        self.point_embed = PointCloudEmbed(
            in_channels=in_channels,
            embed_dim=self.embed_dims)

        self.drop_after_embed = nn.Dropout(p=drop_rate)

        if isinstance(out_indices, int):
            out_indices = [out_indices]
        self.out_indices = []
        for i, index in enumerate(out_indices):
            if index < 0:
                out_index = self.num_layers + index
            else:
                out_index = index
            assert 0 <= out_index < self.num_layers, \
                f'Invalid out_indices {index}'
            self.out_indices.append(out_index)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            self.layers.append(Block(
                n_embd=embed_dims,
                n_layer=depth,
                layer_id=i,
                hidden_rate=hidden_rate,
                drop_path=dpr[i],
                init_mode=init_mode,
                post_norm=post_norm,
                key_norm=key_norm,
                init_values=init_values,
                with_cp=with_cp
            ))
        self.final_norm = final_norm
        if final_norm:
            self.ln1 = nn.LayerNorm(self.embed_dims)

    def forward(self, x):
        B, N, _ = x.shape
        x = self.point_embed(x)
        x = self.drop_after_embed(x)

        outs = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == len(self.layers) - 1 and self.final_norm:
                x = self.ln1(x)
            if i in self.out_indices:
                out = x.permute(0, 2, 1)  # [B, embed_dim, N]
                outs.append(out)
        return tuple(outs)