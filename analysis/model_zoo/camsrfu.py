import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import torch.nn.functional as F
from functools import partial
from typing import Callable
from basicsr.utils.registry import ARCH_REGISTRY
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
from einops import repeat


class ChannelAttention(nn.Module):
    """Channel attention used in RCAN.
    Args:
        num_feat (int): Channel number of intermediate features.
        squeeze_factor (int): Channel squeeze factor. Default: 16. """
    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid())

    def forward(self, x):
        y = self.attention(x)
        return x * y


class CAB(nn.Module):
    def __init__(self, num_feat=36, compress_ratio=2, squeeze_factor=30):
        super().__init__()
        inter_channels = num_feat // compress_ratio
        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, inter_channels, 1, 1, 0),
            nn.Conv2d(inter_channels, inter_channels, 3, 1, 1,groups=inter_channels),
            nn.GELU(),
            nn.Conv2d(inter_channels, num_feat, 1, 1, 0),
            nn.Conv2d(num_feat, num_feat, 3,1,padding=2,groups=num_feat,dilation=2),
            ChannelAttention(num_feat, squeeze_factor)
        )

    def forward(self, x):
        return self.cab(x)


class HybridCAB(nn.Module):
    """Lightweight module combining local and short-range global context.
       Uses depthwise conv + asymmetric conv + channel attention. """
    def __init__(self, num_feat=36, compress_ratio=2, squeeze_factor=30):
        super().__init__()
        inter_channels = num_feat // compress_ratio
        self.conv_reduce = nn.Conv2d(num_feat, inter_channels, 1, 1, 0)
        self.act = nn.GELU()

        # Local branch: depthwise 3x3
        self.local_conv = nn.Conv2d(inter_channels, inter_channels, 3, 1, 1, groups=inter_channels)
        # Global-like branch: 1x7 + 7x1 (vertical and horizontal)
        self.global_h = nn.Conv2d(inter_channels, inter_channels, (1, 7), 1, (0, 3), groups=inter_channels)
        self.global_v = nn.Conv2d(inter_channels, inter_channels, (7, 1), 1, (3, 0), groups=inter_channels)

        self.fuse_conv = nn.Conv2d(inter_channels, inter_channels, 1, 1, 0)
        self.conv_expand = nn.Conv2d(inter_channels, num_feat, 1, 1, 0)
        self.channel_attention = ChannelAttention(num_feat, squeeze_factor)

    def forward(self, x):
        x = self.conv_reduce(x)
        x = self.act(x)

        local = self.local_conv(x)
        global_h = self.global_h(x)
        global_v = self.global_v(x)
        x = local + global_h + global_v
        x = self.fuse_conv(x)
        x = self.act(x)

        x = self.conv_expand(x)
        x = self.channel_attention(x)
        return x


def window_partition(x, window_size):
    """         x: (B, H, W, C)     window_size (int): window size
    Returns-    (num_windows*B, window_size, window_size, C) """
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
    return windows


def window_reverse(windows, window_size, h, w):
    """ windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
    Returns-    (B, H, W, C) """
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.
    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH
        trunc_normal_(self.relative_position_bias_table, std=.02)

        # relative position index for SW-MSA  存储到缓冲区，self调用
        relative_position_index = self.calculate_rpi_sa()
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def calculate_rpi_sa(self):
        # calculate relative position index for SW-MSA
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        return relative_position_index

    def forward(self, x, mask=None):
        """ x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None """
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            mask = mask.to(x.device)
            attn = attn.view(B // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class WindowMHSA(nn.Module):    # [B H W C] ==> [B H W C]
    """ Shifted Window-based Multi-head Self-Attention with dynamic mask and padding """
    def __init__(self, dim, input_resolution, num_heads=4, window_size=7, shift_size=0, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution   # 调整窗口大小
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        self.attn = WindowAttention(dim, window_size=to_2tuple(self.window_size), num_heads=num_heads, qkv_bias=qkv_bias)

    def calculate_mask(self, H, W):
        """动态生成注意力掩码，基于实际尺寸 H, W"""
        img_mask = torch.zeros((1, H, W, 1))
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)          # (nW, ws, ws, 1)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask   # (nW, N, N)

    def forward(self, x):
        B, H, W, C = x.shape
        # Padding
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h), mode='reflect')
        _, Hp, Wp, _ = x.shape

        # Cyclic shift and Mask calc
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self.calculate_mask(Hp, Wp).to(x.device)
        else:
            shifted_x = x
            attn_mask = None

        # Partition windows
        x_windows = window_partition(shifted_x, self.window_size)            # (nW*B, ws, ws, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # (nW*B, N, C)
        # Window Attention
        attn_windows = self.attn(x_windows, mask=attn_mask)                  # (nW*B, N, C)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)   # (B, Hp, Wp, C)

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        # unpadding
        if pad_h > 0 or pad_w > 0:
            x = x[:, :H, :W, :]
        return x


class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
                       nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
                       nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
                       nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),)
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,**factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,**factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,**factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,**factory_kwargs),)
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)  # (K=4, D, N)

        self.selective_scan = selective_scan_fn
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
                   "n -> d n", d=d_inner,).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (1, 4, 192, 3136)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)
        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        assert y1.dtype == torch.float32
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class DPFBlock(nn.Module):
    """ Dual-Path Fusion Block: A dynamic fusion gate with SSM layer and window MHSA
            All params will be allocate by BasicLayer, indeed inherit by CamSR.
            input: [B H*W C] ==> return: [B H*W C]
        Args:
            hidden_dim (int): Number of input channels.
            input_resolution (tuple[int, int]): Input spatial resolution (H, W).
            num_heads (int): Number of attention heads for WindowMHSA.
            window_size (int): Local window size for shifted window attention.
            shift_size (int): Shift size for SW-MSA; 0 means regular window attention.
            drop_path (float): Stochastic depth rate.
            norm_layer (Callable): Normalization layer, default LayerNorm(eps=1e-6).
            attn_drop_rate (float): Attention dropout rate.
            d_state (int): SSM state dimension.
            expand (float): Expansion ratio of the SSM inner FFN.
        """
    def __init__(
            self,
            hidden_dim: int = 0,
            input_resolution: [int, int] = [64, 64],
            num_heads: int = 4,
            window_size: int = 16,
            shift_size: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            expand: float = 2.,
            hybrid_cab: bool = True,  # HybridCAB消融
            fusion_type: str = 'gate',
            **kwargs,
    ):
        super().__init__()
        assert fusion_type in ('gate', 'add', 'concat', 'ssm_only', 'mhsa_only'), f"Unknown fusion_type: {fusion_type}"
        self.fusion_type = fusion_type
        self.ln_1 = norm_layer(hidden_dim)

        # ---- 按需实例化分支 ----
        self.use_mhsa = fusion_type not in ('ssm_only',)
        self.use_ssm = fusion_type not in ('mhsa_only',)

        self.hybrid_cab = hybrid_cab
        if self.use_mhsa:
            self.mhsa = WindowMHSA(dim=hidden_dim, input_resolution=input_resolution, num_heads=num_heads,
                                   window_size=window_size, shift_size=shift_size, qkv_bias=True)
        if self.use_ssm:
            self.ssm_attn = SS2D(d_model=hidden_dim, d_state=d_state, expand=expand, dropout=attn_drop_rate, **kwargs)

        # ---- 按融合策略实例化对应的融合参数 ----
        if fusion_type == 'gate':
            self.fusion_gate = nn.Parameter(torch.ones(hidden_dim) * 0.5)
        elif fusion_type == 'concat':
            self.concat_proj = nn.Linear(2 * hidden_dim, hidden_dim)

        self.drop_path = DropPath(drop_path)
        self.skip_scale1 = nn.Parameter(torch.ones(hidden_dim))
        self.conv_blk = HybridCAB(hidden_dim) if self.hybrid_cab else CAB(hidden_dim)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.skip_scale2 = nn.Parameter(torch.ones(hidden_dim))

    def _fuse(self, attn_out, ssm_out):
        if self.fusion_type == 'gate':
            gate = torch.sigmoid(self.fusion_gate)  # [C]
            return gate * ssm_out + (1 - gate) * attn_out
        if self.fusion_type == 'add':
            return attn_out + ssm_out
        if self.fusion_type == 'concat':
            return self.concat_proj(torch.cat([attn_out, ssm_out], dim=-1))
        raise ValueError(self.fusion_type)

    def forward(self, x, x_size):
        B, L, C = x.shape
        x = x.view(B, *x_size, C).contiguous()  # [B,H,W,C]
        x = self.ln_1(x)

        if self.fusion_type == 'ssm_only':
            fused = self.ssm_attn(x)
        elif self.fusion_type == 'mhsa_only':
            fused = self.mhsa(x)
        else:
            attn_out = self.mhsa(x)
            ssm_out = self.ssm_attn(x)
            fused = self._fuse(attn_out, ssm_out)

        shortcut = x * self.skip_scale1 + self.drop_path(fused)  # [B,H,W,C]

        y = self.ln_2(shortcut).permute(0, 3, 1, 2).contiguous()
        y = self.conv_blk(y).permute(0, 2, 3, 1).contiguous()
        y = shortcut * self.skip_scale2 + y

        y = y.view(B, -1, C).contiguous()
        return y


class BasicLayer(nn.Module):
    """ Basic Layer in one
        input: [B H*W C] ==> return: [B H*W C]
    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """
    def __init__(self,
                 dim,
                 num_heads,
                 window_size,
                 input_resolution,
                 depth,
                 d_state,
                 mlp_ratio,
                 drop_path,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 hybrid_cab=True,
                 fusion_type='gate'):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(DPFBlock(
                hidden_dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=nn.LayerNorm,
                attn_drop_rate=0,
                d_state=d_state,
                expand=self.mlp_ratio,
                input_resolution=input_resolution,
                hybrid_cab=hybrid_cab,
                fusion_type=fusion_type,))
        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size):
        shortcut = x
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return shortcut + x


class SFRB(nn.Module):
    """Shallow Feature Refinement Block(SFRB) 浅层特征细化模块  [B C H W] ==> [B C H W]
    MFFN:image super-resolution via multi-level features fusion network (MTSR_Mamba TDSR)"""
    def __init__(self, in_channels: int):
        super().__init__()
        self.pwconv = nn.Conv2d(in_channels, in_channels, 1)

        def make_dsconv(k):
            return nn.Sequential(
                nn.Conv2d(in_channels, in_channels, k, padding=k // 2, groups=in_channels, bias=False),
                nn.Conv2d(in_channels, in_channels, 1, bias=False),
            )
        self.dsconv3 = make_dsconv(3)
        self.dsconv5 = make_dsconv(5)
        self.dsconv7 = make_dsconv(7)

        self.alpha1 = nn.Parameter(torch.tensor(0.5))
        self.alpha2 = nn.Parameter(torch.tensor(0.5))
        self.logits = nn.Parameter(torch.zeros(3))  # 可学习权重 (Softmax 约束)

        # 通道注意力 (SE)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )

        self.beta = nn.Parameter(torch.tensor(1.0))
        self.layer_norm = nn.LayerNorm(in_channels)

    def forward(self, x):
        Fs = self.pwconv(x)

        FL1 = self.dsconv3(Fs)
        FL2 = self.dsconv5(Fs + self.alpha1 * FL1)  # 逐级聚合
        FL3 = self.dsconv7(Fs + self.alpha2 * FL2)

        # Softmax 加权融合 + SE 注意力增强
        weights = torch.softmax(self.logits, dim=0)
        fused = weights[0] * FL1 + weights[1] * FL2 + weights[2] * FL3
        fused = fused * self.se(fused)

        # 残差连接
        fused = x + fused
        fused = fused.permute(0, 2, 3, 1)
        fused = self.layer_norm(fused)
        fused = fused.permute(0, 3, 1, 2)

        return self.beta * fused


class PatchEmbed(nn.Module):
    r""" transfer 2D feature map into 1D token sequence   [B C H W] ==> [B L C]
    Args:
        img_size (int): Image size.  Default: None.
        patch_size (int): Patch token size. Default: None.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """
    def __init__(self, img_size=224, patch_size=4, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.patches_resolution = patches_resolution
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    r""" return 2D feature map from 1D token sequence   [B L C] ==> [B C H W]
    Args:
        img_size (int): Image size.  Default: None.
        patch_size (int): Patch token size. Default: None.
        embed_dim (int): Number of linear projection output channels. Default: 96.
    """
    def __init__(self, img_size=224, patch_size=4, embed_dim=96):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.patches_resolution = patches_resolution
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])  # b Ph*Pw c
        return x


class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.
    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """
    def __init__(self, scale, num_feat, num_out_ch):
        self.num_feat = num_feat
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)


class Upsample(nn.Sequential):
    """Upsample module.
    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


class CamSRfu(nn.Module):
    r""" CamSR Model：A Collaborative Network of Window-Attention and Mamba for Image Super-Resolution
       Args:
           upscale: Upscale factor. 2/3/4 for image SR, 1 for denoising
           in_chans (int): Number of input image channels. Default: 3
           img_size (int | tuple(int)): Input image size. Default 64
           img_range: Image range. 1. or 255.
           d_state (int): num of hidden state in the state space model. Default: 16
           depths (tuple(int)): Depth of BasicLayer
           embed_dim (int): Patch embedding dimension. Default: 48
           num_heads (int): Number of attention heads. Default: 4
           window_size (int): Window size. Default: 16
           mlp_ratio (float): enlarge ratio for inner dim. Default: 1.5.
           upsampler: The reconstruction module. 'pixelshuffle'/'pixelshuffledirect'/None
           patch_size (int | tuple(int)): Patch size. Default: 1
           drop_rate (float): Dropout rate. Default: 0
           drop_path_rate (float): Stochastic depth rate. Default: 0.1
           norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
           patch_norm (bool): If True, add normalization after patch embedding. Default: True
           use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
           use_sfrb (bool): Ablation setting of Shallow Feature Refinement Block(SFRB). Default: True
           use_mhsa (bool): Ablation setting of windowMHSA. Default: True
           hybrid_cab (bool): Ablation setting of Hybrid or Common CAB. Default: True
       """

    def __init__(self,
                 upscale=2,
                 in_chans=3,
                 img_size=64,
                 img_range=1.,
                 d_state=16,
                 depths=(6, 6),
                 embed_dim=48,
                 num_heads=4,
                 window_size=16,
                 mlp_ratio=1.5,
                 upsampler='',
                 patch_size=1,
                 drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 use_checkpoint=False,
                 use_sfrb=True,
                 hybrid_cab=True,
                 fusion_type='gate',
                 res=True,
                 **kwargs):
        super(CamSRfu, self).__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.mlp_ratio = mlp_ratio
        self.use_sfrb = use_sfrb
        self.res = res

        # ------------------------- 1, shallow feature extraction ------------------------- #
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)
        if self.use_sfrb:
            self.sfrb = SFRB(in_channels=embed_dim)
        self.rate = 1 if self.res else 0

        # ------------------------- 2, deep feature extraction ------------------------- #
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim

        # transfer 2D feature map into 1D token sequence,  [B C H W] ==> [B L C]
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution
        # return 2D feature map from 1D token sequence,  [B L C] ==> [B C H W]
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build Deep Feature Extraction Core Block
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=embed_dim,
                num_heads=num_heads,
                window_size=window_size,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                d_state=d_state,
                depth=depths[i_layer],
                mlp_ratio=self.mlp_ratio,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                hybrid_cab=hybrid_cab,
                fusion_type=fusion_type)
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        # -------------------------3. high-quality image reconstruction ------------------------ #
        if self.upsampler == 'pixelshuffle':  # classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':  # lightweight SR
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch)
        else:  # image denoising
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):  # [B C H W] ==> [B C H W]
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)  # B,L,C
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x, x_size)

        x = self.norm(x)  # B,L,C
        x = self.patch_unembed(x, x_size)
        return x

    def forward(self, x):
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        if self.upsampler == 'pixelshuffle':
            # classical SR
            x = self.conv_first(x)
            x = self.forward_features(x) + x
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))

        elif self.upsampler == 'pixelshuffledirect':
            # lightweight SR
            x = self.conv_first(x)  # [B C H W] ==> [B embed_dim H W]
            if self.use_sfrb:
                x = x * self.rate + self.sfrb(x) + self.forward_features(x)  # [B embed_dim H W]
                # x = self.sfrb(x) + self.forward_features(x)  # [B embed_dim H W]
            else:
                x = x + self.forward_features(x)
            x = self.upsample(x)  # [B embed_dim H W] ==> [B embed_dim H*scale W*scale]

        else:
            # image denoising
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            x = x + self.conv_last(res)

        x = x / self.img_range + self.mean
        return x

def buildCamSRfu_all(upscale=2):
    return CamSRfu(upscale=upscale,
                   in_chans=3,
                   img_size=64,
                   img_range=1.,
                   d_state=16,
                   depths=[12],
                   embed_dim=48,
                   num_heads=4,
                   window_size=16,
                   mlp_ratio=1.5,
                   upsampler='pixelshuffledirect',
                   use_sfrb=True,
                   hybrid_cab=True,
                   fusion_type='gate')

def buildCamSRfu_add(upscale=2):
    return CamSRfu(upscale=upscale,
                   in_chans=3,
                   img_size=64,
                   img_range=1.,
                   d_state=16,
                   depths=[12],
                   embed_dim=48,
                   num_heads=4,
                   window_size=16,
                   mlp_ratio=1.5,
                   upsampler='pixelshuffledirect',
                   use_sfrb=True,
                   hybrid_cab=True,
                   fusion_type='add')

def buildCamSRfu_concat(upscale=2):
    return CamSRfu(upscale=upscale,
                   in_chans=3,
                   img_size=64,
                   img_range=1.,
                   d_state=16,
                   depths=[12],
                   embed_dim=48,
                   num_heads=4,
                   window_size=16,
                   mlp_ratio=1.5,
                   upsampler='pixelshuffledirect',
                   use_sfrb=True,
                   hybrid_cab=True,
                   fusion_type='concat')

def buildCamSRfu_onlyssm(upscale=2):
    return CamSRfu(upscale=upscale,
                   in_chans=3,
                   img_size=64,
                   img_range=1.,
                   d_state=16,
                   depths=[12],
                   embed_dim=48,
                   num_heads=4,
                   window_size=16,
                   mlp_ratio=1.5,
                   upsampler='pixelshuffledirect',
                   use_sfrb=True,
                   hybrid_cab=True,
                   fusion_type='ssm_only')

def buildCamSRfu_onlymhsa(upscale=2):
    return CamSRfu(upscale=upscale,
                   in_chans=3,
                   img_size=64,
                   img_range=1.,
                   d_state=16,
                   depths=[12],
                   embed_dim=48,
                   num_heads=4,
                   window_size=16,
                   mlp_ratio=1.5,
                   upsampler='pixelshuffledirect',
                   use_sfrb=True,
                   hybrid_cab=True,
                   fusion_type='mhsa_only')

