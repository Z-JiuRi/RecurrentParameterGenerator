# models/denoiser.py


import math
from functools import partial
from typing import Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from models.modules import AdaGN, TimeMLPEmbedding, ConditionEmbedding


def get_denoiser(cfg):
    model_type = cfg.model.denoiser.model_type.lower()
    
    if model_type == "unet":
        # UNet 模块
        unet_cfg = cfg.model.denoiser.unet
        return UNet(
            base_dim=cfg.model.rpg.hidden_dim,
            layer_channels=unet_cfg.layer_channels,
            init_ch=unet_cfg.init_ch,
            final_ch=unet_cfg.final_ch,
            cond_dim=cfg.model.rpg.cond_dim,
            proto_dim=cfg.model.rnn.prototype_dim,
            num_res_blocks=unet_cfg.num_res_blocks,
            attention_resolutions=unet_cfg.attention_resolutions,
            dropout=unet_cfg.dropout,
            use_linear_attention=unet_cfg.use_linear_attention
        )
    elif model_type == "transformer":
        # DiT (Transformer) 模块
        transformer_cfg = cfg.model.denoiser.transformer
        return DiT(
            input_dim=cfg.model.rpg.hidden_dim,
            hidden_size=transformer_cfg.dim,
            depth=transformer_cfg.depth,
            num_heads=transformer_cfg.heads,
            mlp_ratio=transformer_cfg.mlp_ratio,
            cond_dim=cfg.model.rpg.cond_dim,
            proto_dim=cfg.model.rnn.prototype_dim,
            dropout=transformer_cfg.dropout
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Must be 'unet' or 'transformer'")


# ==========================================================================================
# DiT
def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    AdaLN 调制操作：对归一化后的特征进行平移(shift)和缩放(scale)
    
    Args:
        x: 输入特征 (B, L, D)
        shift: 平移参数 (B, D)
        scale: 缩放参数 (B, D)
        
    Returns:
        out: 调制后的特征 (B, L, D)
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """
    DiT Transformer Block (基于 DiT 论文架构)
    
    包含以下关键特性：
    1. AdaLN-Zero: 使用条件向量预测 6 个调制参数 (shift, scale, gate)，并采用零初始化策略加速收敛。
    2. Flash Attention: 使用 PyTorch 的 scaled_dot_product_attention 进行高效计算。
    
    Args:
        hidden_dim: Transformer隐藏层维度
        num_heads: 注意力头数
        mlp_ratio: MLP扩展比例 (通常为 4.0)
        cond_dim: 条件向量维度 (时间步 + 外部条件)
        dropout: dropout概率
    
    Returns:
        out: (batch_size, seq_len, hidden_dim)
    """
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        cond_dim: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        head_dim = hidden_dim // num_heads
        self.scale = head_dim ** -0.5
        self.dropout = dropout

        # 1. Attention 部分的层归一化 (使用 AdaLN，这里仅实例化 LayerNorm 基础结构，不带可学习参数)
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        
        # 2. QKV 投影层
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

        # 3. MLP 部分的层归一化
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        
        # 4. 前馈网络 (MLP)
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_dim),
        )

        # 5. AdaLN-Zero 调制网络
        # 预测 6 个参数: 
        # shift_msa, scale_msa, gate_msa (用于 Attention 块)
        # shift_mlp, scale_mlp, gate_mlp (用于 MLP 块)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_dim, bias=True)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """
        初始化权重，特别是实现 AdaLN-Zero 策略
        """
        # AdaLN-Zero 策略核心：将调制层的最后一层全零初始化
        # 这样初始状态下 gate=0，shift=0，scale=0
        # 使得整个 Block 在训练初期表现为恒等映射 (Identity mapping)
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

        # 其他层使用 Xavier 初始化
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.xavier_uniform_(self.mlp[0].weight)
        nn.init.xavier_uniform_(self.mlp[2].weight)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入序列特征 (batch_size, seq_len, hidden_dim)
            cond: 条件特征 (batch_size, cond_dim)
            
        Returns:
            x: 输出序列特征 (batch_size, seq_len, hidden_dim)
        """
        B, L, D = x.shape
        
        # 1. 计算 AdaLN 参数
        # cond: (B, cond_dim) -> (B, 6 * hidden_dim)
        # 将结果切分为 6 份，每份维度为 (B, hidden_dim)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(cond).chunk(6, dim=1)

        # -----------------------------------------------------------
        # Block 1: Self-Attention (With Flash Attention)
        # -----------------------------------------------------------
        
        # 归一化 + 调制
        # x: (B, L, D) -> norm -> modulate -> (B, L, D)
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)

        # 计算 Q, K, V
        # qkv: (B, L, 3 * D)
        qkv = self.qkv(x_norm)
        
        # 重排维度以适应 Attention 计算
        # q, k, v: (B, num_heads, seq_len, head_dim)
        q, k, v = rearrange(qkv, 'b l (three h d) -> three b h l d', three=3, h=self.num_heads)
        
        # Flash Attention
        dropout_p = self.dropout if self.training else 0.0
        # x_attn: (B, num_heads, seq_len, head_dim)
        x_attn = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        
        # 输出投影
        # (B, num_heads, seq_len, head_dim) -> (B, seq_len, hidden_dim)
        x_attn = rearrange(x_attn, 'b h l d -> b l (h d)')
        x_attn = self.proj(x_attn)

        # 应用门控 (Gate) 并执行残差连接
        # gate_msa: (B, D) -> (B, 1, D)
        x = x + gate_msa.unsqueeze(1) * x_attn

        # -----------------------------------------------------------
        # Block 2: MLP (Feed Forward)
        # -----------------------------------------------------------
        
        # 归一化 + 调制
        # x_norm: (B, L, D)
        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        
        # MLP 计算
        # x_mlp: (B, L, D)
        x_mlp = self.mlp(x_norm)
        
        # 应用门控 (Gate) 并执行残差连接
        x = x + gate_mlp.unsqueeze(1) * x_mlp

        return x


class DiT(nn.Module):
    """
    DiT 主模型架构
    
    Args:
        input_dim: 输入通道数
        hidden_dim: Transformer隐藏层维度
        depth: Transformer Block 层数
        num_heads: 注意力头数
        mlp_ratio: MLP扩展比例
        cond_dim: 全局条件向量维度
        proto_dim: 原型向量维度
        dropout: dropout概率
        use_pos_emb: 是否使用位置编码
        max_seq_len: 最大序列长度 (用于初始化位置编码表)
    """
    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 64,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        cond_dim: int = 512,
        proto_dim: int = 64,
        dropout: float = 0.1,
        use_pos_emb: bool = True,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.use_pos_emb = use_pos_emb

        # 时间嵌入网络
        time_dim = hidden_dim * 4
        self.time_embed = TimeMLPEmbedding(hidden_dim, time_dim)
        
        # 输入投影层: (Channels) -> (Hidden Dim)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # 原型投影层
        if proto_dim != input_dim:
            self.proto_proj = nn.Linear(proto_dim, input_dim)
        else:
            self.proto_proj = nn.Identity()

        # 位置编码 (可学习参数)
        if self.use_pos_emb:
            # pos_embed: (1, max_seq_len, hidden_dim)
            self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, hidden_dim))
            # 使用截断正态分布初始化
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # 条件融合层: 融合时间嵌入和外部条件
        self.cond_fusion = nn.Sequential(
            nn.Linear(time_dim + cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim)
        )
        
        # 堆叠 DiT Blocks
        self.blocks = nn.ModuleList([
            DiTBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                cond_dim=cond_dim,
                dropout=dropout
            )
            for _ in range(depth)
        ])
        
        # 最终输出层结构 (参考 DiT 论文)
        # 包括: LayerNorm -> AdaLN Modulation -> Linear Projection
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(), 
            nn.Linear(cond_dim, 2 * hidden_dim, bias=True) # 预测 shift 和 scale
        )
        
        # 对最终的 AdaLN 调制层也进行零初始化
        nn.init.constant_(self.final_adaLN[-1].weight, 0)
        nn.init.constant_(self.final_adaLN[-1].bias, 0)

        # 输出投影层: (Hidden Dim) -> (Input Dim)
        self.output_proj = nn.Linear(hidden_dim, input_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        proto: torch.Tensor,
        cond: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 噪声输入 (batch_size, channels, seq_len)
            time: 时间步索引 (batch_size,)
            proto: 原型输入 (batch_size, channels, seq_len)
            cond: 全局条件向量 (batch_size, cond_dim)
            
        Returns:
            out: 去噪结果 (batch_size, channels, seq_len)
        """
        
        # 1. 维度调整与原型处理
        # proto: (B, C, L) -> (B, L, C)
        proto = rearrange(proto, 'b c l -> b l c')
        
        # 投影原型到输入维度 (如果需要)
        # proto: (B, L, C) -> (B, L, input_dim)
        if isinstance(self.proto_proj, nn.Linear):
            proto = self.proto_proj(proto)

        # 2. 输入特征投影
        # x: (B, C, L) -> (B, L, C)
        x = rearrange(x, 'b c l -> b l c')
        # x: (B, L, C) -> (B, L, hidden_dim)
        x = self.input_proj(x)
        
        # 3. 注入原型 (残差连接)
        x = x + proto

        # 4. 注入位置编码
        if self.use_pos_emb:
            seq_len = x.shape[1]
            # 检查序列长度是否越界
            if seq_len > self.pos_embed.shape[1]:
                 raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.pos_embed.shape[1]}")
            # 切片对应长度的位置编码并相加
            # pos_embed: (1, L, D) -> 广播到 (B, L, D)
            x = x + self.pos_embed[:, :seq_len, :]

        # 5. 时间和条件嵌入融合
        # time: (B,) -> time_emb: (B, time_dim)
        time_emb = self.time_embed(time)
        
        # 拼接时间嵌入和条件向量
        # fused_cond: (B, time_dim + cond_dim)
        fused_cond = torch.cat([time_emb, cond], dim=1)
        
        # 融合后的条件向量 c: (B, cond_dim)
        c = self.cond_fusion(fused_cond)

        # 6. 通过 Transformer Blocks
        for block in self.blocks:
            # x: (B, L, hidden_dim)
            x = block(x, c)

        # 7. 最终输出层
        # 预测最终的平移和缩放参数
        # shift, scale: (B, hidden_dim)
        shift, scale = self.final_adaLN(c).chunk(2, dim=1)
        
        # 归一化并调制
        # x: (B, L, hidden_dim)
        x = modulate(self.final_norm(x), shift, scale)
        
        # 投影回输入维度
        # x: (B, L, input_dim)
        x = self.output_proj(x)
        
        # 8. 恢复原始形状
        # x: (B, L, C) -> (B, C, L)
        x = rearrange(x, 'b l c -> b c l')
        
        return x
    
    
# ==========================================================================================
# UNet

"""
UNet模型
用于扩散模型的去噪网络
集成AdaGN和Prototype条件 (Prototype与Noise相加模式)
"""

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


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
    """
    基础卷积块，使用AdaGN进行条件归一化
    """
    def __init__(
        self, 
        dim_in: int, 
        dim_out: int, 
        cond_dim: int,
        groups: int = 8,
        dropout: float = 0.0
    ):
        super().__init__()
        self.proj = nn.Conv1d(dim_in, dim_out, kernel_size=3, padding=1)
        self.norm = AdaGN(num_groups=min(groups, dim_out), num_channels=dim_out, cond_dim=cond_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(
        self, 
        x: torch.Tensor, 
        cond: torch.Tensor
    ) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x, cond)
        x = self.act(x)
        x = self.dropout(x)
        return x

class ResnetBlock(nn.Module):
    """
    ResNet块，集成AdaGN和时间嵌入
    """
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        time_emb_dim: int,
        cond_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out)
        )
        
        self.block1 = Block(dim_in, dim_out, cond_dim=cond_dim, dropout=dropout)
        self.block2 = Block(dim_out, dim_out, cond_dim=cond_dim, dropout=dropout)
        
        self.res_conv = nn.Conv1d(dim_in, dim_out, 1) if dim_in != dim_out else nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        cond: torch.Tensor
    ) -> torch.Tensor:
        t = self.time_mlp(time_emb)
        t = rearrange(t, 'b c -> b c 1')
        
        h = self.block1(x, cond)
        h = h + t
        h = self.block2(h, cond)
        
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
        sim = torch.einsum('b h c i, b h c j -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        
        out = torch.einsum('b h i j, b h c j -> b h c i', attn, v)
        out = rearrange(out, 'b h c n -> b (h c) n')
        
        return self.to_out(out)

class LinearAttention(nn.Module):
    """线性注意力模块"""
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
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.fn = fn
        self.norm = nn.GroupNorm(min(8, dim), dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.fn(x)

class Residual(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn
    
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.fn(x, *args, **kwargs) + x



class UNet(nn.Module):
    '''
        Args:
            base_dim: 基础通道数
            layer_channels: 每个下采样/上采样层的通道数
            init_ch: 输入数据的通道数
            final_ch: 输出数据的通道数
            cond_dim: 条件向量的维度
            proto_dim: 原型向量的维度
            num_res_blocks: 每个下采样/上采样层的残差块数
            attention_resolutions: 应用注意力机制的分辨率
            dropout:  dropout 概率
            use_linear_attention: 是否使用线性注意力机制
    '''
    def __init__(
        self,
        base_dim: int = 64,
        layer_channels: List[int] = None,
        init_ch: int = 64,
        final_ch: int = 64,
        cond_dim: int = 512,
        proto_dim: int = 64,
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = None,
        dropout: float = 0.0,
        use_linear_attention: bool = True
    ):
        super().__init__()

        layer_channels = default(layer_channels, [64, 128, 256])
        attention_resolutions = default(attention_resolutions, [16])
        
        self.base_dim = base_dim
        self.init_ch = init_ch
        
        # --- 修改点 1: 输入通道仅为 init_ch ---
        input_ch = init_ch
        
        # --- 修改点 2: 原型投影层 ---
        # 如果原型维度和输入维度不一致，添加一个 1x1 卷积进行投影
        if proto_dim != init_ch:
            self.proto_proj = nn.Conv1d(proto_dim, init_ch, 1)
        else:
            self.proto_proj = nn.Identity()
        
        # 初始卷积
        self.init_conv = nn.Conv1d(input_ch, layer_channels[0], kernel_size=3, padding=1)
        
        # 时间嵌入
        time_dim = base_dim * 4
        self.time_mlp = TimeMLPEmbedding(base_dim, time_dim)
        
        # 注意力类型
        AttentionClass = LinearAttention if use_linear_attention else Attention
        
        # 构建层
        in_out = list(zip(layer_channels[:-1], layer_channels[1:]))
        num_resolutions = len(in_out)
        
        # 下采样
        self.downs = nn.ModuleList([])
        current_resolution = 64
        
        for ind, (ch_in, ch_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            use_attention = current_resolution in attention_resolutions
            
            blocks = []
            for _ in range(num_res_blocks):
                blocks.append(
                    ResnetBlock(
                        ch_in, ch_in,
                        time_emb_dim=time_dim,
                        cond_dim=cond_dim,
                        dropout=dropout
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
            cond_dim=cond_dim,
            dropout=dropout
        )
        self.mid_attn = Residual(PreNorm(mid_dim, AttentionClass(mid_dim)))
        self.mid_block2 = ResnetBlock(
            mid_dim, mid_dim,
            time_emb_dim=time_dim,
            cond_dim=cond_dim,
            dropout=dropout
        )
        
        # 上采样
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
                        cond_dim=cond_dim,
                        dropout=dropout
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
            cond_dim=cond_dim,
            dropout=dropout
        )
        self.final_conv = nn.Conv1d(layer_channels[0], final_ch, 1)
    
    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        proto: torch.Tensor,
        cond: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: 噪声输入 [B, C, L]
            time: 时间步 [B]
            proto: 原型 [B, proto_C, L]
            cond: 全局条件 [B, cond_dim]
        """
        # --- 修改点 3: 投影并相加 ---
        # 确保 prototype 通道数与 x 一致
        proto = self.proto_proj(proto)
        # 将原型加到输入上，而不是拼接
        x = x + proto
        
        # 初始卷积
        x = self.init_conv(x)
        r = x.clone()
        
        # 计算时间嵌入
        t = self.time_mlp(time)
        
        # 下采样
        h = []
        for blocks in self.downs:
            for block in blocks[:-2]:
                if isinstance(block, ResnetBlock):
                    x = block(x, t, cond)
                else:
                    x = block(x)
            x = blocks[-2](x)
            h.append(x)
            x = blocks[-1](x)
        
        # 中间层
        x = self.mid_block1(x, t, cond)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t, cond)
        
        # 上采样
        for blocks in self.ups:
            for i, block in enumerate(blocks[:-2]):
                if i == 0:
                    x = torch.cat([x, h.pop()], dim=1)
                
                if isinstance(block, ResnetBlock):
                    x = block(x, t, cond)
                else:
                    x = block(x)
            x = blocks[-2](x)
            x = blocks[-1](x)
        
        # 最终层
        x = torch.cat([x, r], dim=1)
        x = self.final_res_block(x, t, cond)
        x = self.final_conv(x)
        
        return x