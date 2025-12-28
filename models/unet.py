# models/unet.py
"""
UNet模型
用于扩散模型的去噪网络
"""

import math
from functools import partial
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


class SinusoidalTimeEmbedding(nn.Module):
    """时间步的正弦位置编码"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class TimeMLPEmbedding(nn.Module):
    """
    时间嵌入MLP
    dim: 输入维度
    time_dim: 输出维度
    """
    
    def __init__(self, dim: int, time_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            SinusoidalTimeEmbedding(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        return self.mlp(time)


class ConditionEmbedding(nn.Module):
    """条件嵌入处理"""
    
    def __init__(self, cond_dim: int, embed_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.mlp(cond)


class Downsample(nn.Module):
    """下采样模块"""
    
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.conv = nn.Conv1d(dim_in, dim_out, kernel_size=3, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """上采样模块"""
    
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim_in, dim_out, kernel_size=4, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Block(nn.Module):
    """基础卷积块"""
    
    def __init__(
        self, 
        dim_in: int, 
        dim_out: int, 
        dropout: float = 0.0
    ):
        super().__init__()
        self.proj = nn.Conv1d(dim_in, dim_out, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(min(8, dim_out), dim_out)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(
        self, 
        x: torch.Tensor, 
        scale_shift: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x)
        
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        
        x = self.act(x)
        x = self.dropout(x)
        return x


class ResnetBlock(nn.Module):
    """ResNet块，带时间和条件嵌入"""
    
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        time_emb_dim: Optional[int] = None,
        cond_emb_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_scale_shift_norm: bool = True
    ):
        super().__init__()
        
        self.use_scale_shift_norm = use_scale_shift_norm
        
        # 时间嵌入MLP
        if exists(time_emb_dim):
            self.time_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, dim_out * 2 if use_scale_shift_norm else dim_out)
            )
        else:
            self.time_mlp = None
        
        # 条件嵌入MLP
        if exists(cond_emb_dim):
            self.cond_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(cond_emb_dim, dim_out * 2 if use_scale_shift_norm else dim_out)
            )
        else:
            self.cond_mlp = None
        
        self.block1 = Block(dim_in, dim_out, dropout=dropout)
        self.block2 = Block(dim_out, dim_out, dropout=dropout)
        
        # 残差连接
        self.res_conv = nn.Conv1d(dim_in, dim_out, 1) if dim_in != dim_out else nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        time_emb: Optional[torch.Tensor] = None,
        cond_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: 输入特征，shape: [B, C, L]
            time_emb: 时间嵌入，shape: [B, time_emb_dim]
            cond_emb: 条件嵌入，shape: [B, cond_emb_dim]
        """
        scale_shift = None
        
        # 处理时间嵌入
        if exists(self.time_mlp) and exists(time_emb):
            time_emb = self.time_mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1')
            
            if self.use_scale_shift_norm:
                time_scale, time_shift = time_emb.chunk(2, dim=1)
                scale_shift = (time_scale, time_shift)
        
        # 处理条件嵌入
        if exists(self.cond_mlp) and exists(cond_emb):
            cond_emb = self.cond_mlp(cond_emb)
            cond_emb = rearrange(cond_emb, 'b c -> b c 1')
            
            if self.use_scale_shift_norm:
                cond_scale, cond_shift = cond_emb.chunk(2, dim=1)
                if scale_shift is not None:
                    scale_shift = (
                        scale_shift[0] + cond_scale,
                        scale_shift[1] + cond_shift
                    )
                else:
                    scale_shift = (cond_scale, cond_shift)
        
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        
        return h + self.res_conv(x)


class Attention(nn.Module):
    """自注意力模块"""
    
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        
        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(
            nn.Conv1d(hidden_dim, dim, 1),
            nn.GroupNorm(min(8, dim), dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) n -> b h c n', h=self.heads), qkv)
        
        q = q * self.scale
        
        # 注意力计算
        sim = torch.einsum('b h c i, b h c j -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        
        out = torch.einsum('b h i j, b h c j -> b h c i', attn, v)
        out = rearrange(out, 'b h c n -> b (h c) n')
        
        return self.to_out(out)


class LinearAttention(nn.Module):
    """线性注意力模块（更高效）"""
    
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        
        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(
            nn.Conv1d(hidden_dim, dim, 1),
            nn.GroupNorm(min(8, dim), dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) n -> b h c n', h=self.heads), qkv)
        
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        
        q = q * self.scale
        
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)
        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c n -> b (h c) n')
        
        return self.to_out(out)


class PreNorm(nn.Module):
    """归一化后执行函数"""
    
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.fn = fn
        self.norm = nn.GroupNorm(min(8, dim), dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.fn(x)


class Residual(nn.Module):
    """残差连接包装器"""
    
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn
    
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.fn(x, *args, **kwargs) + x


class UNet(nn.Module):
    """
    条件UNet模型
    用于扩散模型的去噪
    """
    
    def __init__(
        self,
        dim: int = 64,
        layer_channels: List[int] = None,
        init_ch: int = 1,
        final_ch: int = 1,
        cond_dim: int = 192,
        self_condition: bool = False,
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = None,
        dropout: float = 0.0,
        use_scale_shift_norm: bool = True,
        use_linear_attention: bool = True
    ):
        """
        Args:
            dim: 基础维度（用于时间嵌入）
            layer_channels: 每层通道数
            init_ch: 输入通道数
            final_ch: 输出通道数
            cond_dim: 条件嵌入维度
            self_condition: 是否使用自条件
            num_res_blocks: 每层残差块数量
            attention_resolutions: 使用注意力的分辨率列表
            dropout: Dropout率
            use_scale_shift_norm: 是否使用scale-shift归一化
            use_linear_attention: 是否使用线性注意力
        """
        super().__init__()
        
        # 默认值
        layer_channels = default(layer_channels, [64, 128, 256])
        attention_resolutions = default(attention_resolutions, [16])
        
        self.dim = dim
        self.init_ch = init_ch
        self.final_ch = final_ch
        self.self_condition = self_condition
        
        # 计算实际输入通道
        input_ch = init_ch * 2 if self_condition else init_ch
        
        # 初始卷积
        self.init_conv = nn.Conv1d(input_ch, layer_channels[0], kernel_size=3, padding=1)
        
        # 时间嵌入
        time_dim = dim * 4
        self.time_mlp = TimeMLPEmbedding(dim, time_dim)
        
        # 条件嵌入
        self.cond_mlp = ConditionEmbedding(cond_dim, time_dim)
        
        # 选择注意力类型
        AttentionClass = LinearAttention if use_linear_attention else Attention
        
        # 构建层
        in_out = list(zip(layer_channels[:-1], layer_channels[1:]))
        num_resolutions = len(in_out)
        
        # 下采样路径
        self.downs = nn.ModuleList([])
        current_resolution = 64  # 假设输入是64长度
        
        for ind, (ch_in, ch_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            use_attention = current_resolution in attention_resolutions
            
            blocks = []
            for _ in range(num_res_blocks):
                blocks.append(
                    ResnetBlock(
                        ch_in, ch_in,
                        time_emb_dim=time_dim,
                        cond_emb_dim=time_dim,
                        dropout=dropout,
                        use_scale_shift_norm=use_scale_shift_norm
                    )
                )
            
            if use_attention:
                blocks.append(Residual(PreNorm(ch_in, AttentionClass(ch_in))))
            else:
                blocks.append(nn.Identity())
            
            if not is_last:
                blocks.append(Downsample(ch_in, ch_out))
                current_resolution //= 2
            else:
                blocks.append(nn.Conv1d(ch_in, ch_out, 3, padding=1))
            
            self.downs.append(nn.ModuleList(blocks))
        
        # 中间块
        mid_dim = layer_channels[-1]
        self.mid_block1 = ResnetBlock(
            mid_dim, mid_dim,
            time_emb_dim=time_dim,
            cond_emb_dim=time_dim,
            dropout=dropout,
            use_scale_shift_norm=use_scale_shift_norm
        )
        self.mid_attn = Residual(PreNorm(mid_dim, AttentionClass(mid_dim)))
        self.mid_block2 = ResnetBlock(
            mid_dim, mid_dim,
            time_emb_dim=time_dim,
            cond_emb_dim=time_dim,
            dropout=dropout,
            use_scale_shift_norm=use_scale_shift_norm
        )
        
        # 上采样路径
        self.ups = nn.ModuleList([])
        
        for ind, (ch_in, ch_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            use_attention = current_resolution in attention_resolutions
            
            blocks = []
            for i in range(num_res_blocks):
                res_in_ch = ch_out + ch_in if i == 0 else ch_out
                blocks.append(
                    ResnetBlock(
                        res_in_ch, ch_out,
                        time_emb_dim=time_dim,
                        cond_emb_dim=time_dim,
                        dropout=dropout,
                        use_scale_shift_norm=use_scale_shift_norm
                    )
                )
            
            if use_attention:
                blocks.append(Residual(PreNorm(ch_out, AttentionClass(ch_out))))
            else:
                blocks.append(nn.Identity())
            
            if not is_last:
                blocks.append(Upsample(ch_out, ch_in))
                current_resolution *= 2
            else:
                blocks.append(nn.Conv1d(ch_out, ch_in, 3, padding=1))
            
            self.ups.append(nn.ModuleList(blocks))
        
        # 最终块
        self.final_res_block = ResnetBlock(
            layer_channels[0] * 2, layer_channels[0],
            time_emb_dim=time_dim,
            cond_emb_dim=time_dim,
            dropout=dropout,
            use_scale_shift_norm=use_scale_shift_norm
        )
        self.final_conv = nn.Conv1d(layer_channels[0], final_ch, 1)
    
    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        cond: torch.Tensor,
        x_self_cond: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: 噪声输入，shape: [B, C, L]
            time: 时间步，shape: [B]
            cond: 条件嵌入，shape: [B, cond_dim]
            x_self_cond: 自条件输入，shape: [B, C, L]
        
        Returns:
            预测输出，shape: [B, C, L]
        """
        # 自条件
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat([x_self_cond, x], dim=1)
        
        # 初始卷积
        x = self.init_conv(x)
        r = x.clone()  # 保存初始特征
        
        # 时间嵌入
        t = self.time_mlp(time)
        
        # 条件嵌入
        c = self.cond_mlp(cond)
        
        # 下采样
        h = []
        for blocks in self.downs:
            for block in blocks[:-2]:
                if isinstance(block, ResnetBlock):
                    x = block(x, t, c)
                else:
                    x = block(x)
            x = blocks[-2](x)
            h.append(x)
            x = blocks[-1](x)
        
        # 中间块
        x = self.mid_block1(x, t, c)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t, c)
        
        # 上采样
        for blocks in self.ups:
            for i, block in enumerate(blocks[:-2]):
                if i == 0:
                    x = torch.cat([x, h.pop()], dim=1)
                if isinstance(block, ResnetBlock):
                    x = block(x, t, c)
                else:
                    x = block(x)
            
            # Attention
            x = blocks[-2](x)
            
            # Upsample
            x = blocks[-1](x)
        
        # 最终输出
        x = torch.cat([x, r], dim=1)
        x = self.final_res_block(x, t, c)
        x = self.final_conv(x)
        
        return x


def get_unet(cfg) -> nn.Module:
    """根据配置获取UNet模型"""
    
    return UNet(
        dim=                    cfg.model.unet.dim,
        layer_channels=         cfg.model.unet.layer_channels,
        init_ch=                cfg.model.unet.init_ch,
        final_ch=               cfg.model.unet.final_ch,
        cond_dim=               cfg.model.fused_cond_dim,
        self_condition=         cfg.model.unet.self_condition,
        num_res_blocks=         cfg.model.unet.num_res_blocks,
        attention_resolutions=  cfg.model.unet.attention_resolutions,
        dropout=                cfg.model.unet.dropout,
        use_scale_shift_norm=   cfg.model.unet.use_scale_shift_norm
    )
