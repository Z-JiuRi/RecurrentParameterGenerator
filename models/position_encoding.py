# models/position_encoding.py
import torch
import torch.nn as nn
import math
from typing import Optional


class SinusoidalPositionalEncoding(nn.Module):
    """正弦位置编码"""
    
    def __init__(self, dim: int, max_len: int = 5000):
        super().__init__()
        self.dim = dim
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)  # (max_len, dim)
    
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: (batch_size, seq_len) 或 (seq_len,)
        
        Returns:
            position_encoding: (batch_size, seq_len, dim) 或 (seq_len, dim)
        """
        if positions.dim() == 1:
            positions = positions.unsqueeze(0)
        
        batch_size, seq_len = positions.shape
        
        # 获取位置编码
        pe = self.pe[positions.view(-1)]  # (batch_size*seq_len, dim)
        pe = pe.view(batch_size, seq_len, self.dim)
        
        return pe


class LearnedPositionalEncoding(nn.Module):
    """可学习位置编码"""
    
    def __init__(self, dim: int, max_len: int):
        super().__init__()
        self.embedding = nn.Embedding(max_len, dim)
        
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: (batch_size, seq_len) 或 (seq_len,)
        
        Returns:
            position_encoding: (batch_size, seq_len, dim) 或 (seq_len, dim)
        """
        return self.embedding(positions)


class LayerTokenPositionEncoding(nn.Module):
    """
    两层位置编码：层号 + 层内token位置
    
    支持两种融合方式：
    - add: 层编码 + token编码
    - concat: 拼接后线性投影
    """
    
    def __init__(self, hidden_dim: int, num_layers: int = 4, 
                 token_pos_type: str = "sinusoidal", 
                 fusion_type: str = "add",
                 max_token_pos: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.fusion_type = fusion_type
        
        # 层编码
        self.layer_embedding = nn.Embedding(num_layers, hidden_dim)
        
        # token位置编码
        if token_pos_type == "sinusoidal":
            self.token_pos_encoding = SinusoidalPositionalEncoding(hidden_dim, max_len=max_token_pos)
        elif token_pos_type == "learned":
            self.token_pos_encoding = LearnedPositionalEncoding(hidden_dim, max_len=max_token_pos)
        else:
            raise ValueError(f"未知的token_pos_type: {token_pos_type}")
        
        # 如果是concat方式，需要线性投影
        if fusion_type == "concat":
            self.proj = nn.Linear(hidden_dim * 2, hidden_dim)
        elif fusion_type == "add":
            self.proj = nn.Identity()
        else:
            raise ValueError(f"未知的fusion_type: {fusion_type}")
    
    def forward(self, layer_indices: torch.Tensor, 
                token_in_layer_indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            layer_indices: (batch_size, seq_len) 或 (seq_len,)
            token_in_layer_indices: (batch_size, seq_len) 或 (seq_len,)
        
        Returns:
            position_encoding: (batch_size, seq_len, hidden_dim)
        """
        # 确保是2D张量
        if layer_indices.dim() == 1:
            layer_indices = layer_indices.unsqueeze(0)
            token_in_layer_indices = token_in_layer_indices.unsqueeze(0)
        
        batch_size, seq_len = layer_indices.shape
        
        # 层编码
        layer_emb = self.layer_embedding(layer_indices)  # (batch_size, seq_len, hidden_dim)
        
        # token位置编码
        token_emb = self.token_pos_encoding(token_in_layer_indices)  # (batch_size, seq_len, hidden_dim)
        
        # 融合
        if self.fusion_type == "add":
            pos_emb = layer_emb + token_emb
        elif self.fusion_type == "concat":
            combined = torch.cat([layer_emb, token_emb], dim=-1)  # (batch_size, seq_len, hidden_dim*2)
            pos_emb = self.proj(combined)  # (batch_size, seq_len, hidden_dim)
        
        return pos_emb


def get_position_encoding(cfg):
    """获取位置编码模块"""
    return LayerTokenPositionEncoding(
        hidden_dim=cfg.model.rpg.hidden_dim,
        num_layers=4,  # 固定4个LoRA层
        token_pos_type=cfg.model.position.token_pos_type,
        fusion_type=cfg.model.position.layer_token_fusion,
        max_token_pos=cfg.model.position.max_token_pos
    )