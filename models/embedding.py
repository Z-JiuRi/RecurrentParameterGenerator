# models/position_embedding.py
import torch
import torch.nn as nn
import math
from typing import Optional

from utils.tools import z_score


# ======================================================================
class SinusoidalTimeEmbedding(nn.Module):
    """时间步的正弦位置编码"""
    
    def __init__(self, output_dim: int):
        super().__init__()
        self.output_dim = output_dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.output_dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings # [batch_size, output_dim]

class TimeMLPEmbedding(nn.Module):
    """时间嵌入MLP"""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            SinusoidalTimeEmbedding(output_dim),
            nn.Linear(output_dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim)
        )
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        return self.mlp(time) # [batch_size, output_dim]

# ======================================================================
class ConditionEmbedding(nn.Module):
    """条件嵌入"""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim)
        )
    
    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        x, _, _ = z_score(self.mlp(condition))
        return x # [batch_size, output_dim]

# ======================================================================
class SinusoidalPositionalEmbedding(nn.Module):
    """正弦位置编码"""
    
    def __init__(self, output_dim: int, max_len: int = 5000):
        super().__init__()
        self.output_dim = output_dim
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, output_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, output_dim, 2).float() * (-math.log(10000.0) / output_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)  # (max_len, output_dim)
    
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: (batch_size, seq_len) 或 (seq_len,)
        
        Returns:
            position_embedding: (batch_size, seq_len, output_dim) 或 (seq_len, output_dim)
        """
        if positions.dim() == 1:
            positions = positions.unsqueeze(0)
        
        batch_size, seq_len = positions.shape
        
        # 获取位置编码
        pe = self.pe[positions.view(-1)]  # (batch_size*seq_len, output_dim)
        pe = pe.view(batch_size, seq_len, self.output_dim)
        
        return pe


class LearnablePositionalEmbedding(nn.Module):
    """可学习位置编码"""
    
    def __init__(self, output_dim: int, max_len: int):
        super().__init__()
        self.embedding = nn.Embedding(max_len, output_dim)
        
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: (batch_size, seq_len) 或 (seq_len,)
        
        Returns:
            position_embedding: (batch_size, seq_len, output_dim) 或 (seq_len, output_dim)
        """
        return self.embedding(positions)


class LayerTokenPositionEmbedding(nn.Module):
    """
    两层位置编码：层号 + 层内token位置
    
    支持两种融合方式：
    - add: 层编码 + token编码
    - concat: 拼接后线性投影
    """
    
    def __init__(self, hidden_dim: int, 
                 token_pe_type: str = "sinusoidal", 
                 pe_fusion_type: str = "add", 
                 max_layers: int = 4,
                 max_tokens: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_layers = max_layers
        self.pe_fusion_type = pe_fusion_type
        
        # 层编码
        self.layer_pos_embedding = nn.Embedding(max_layers, hidden_dim)
        
        # token位置编码
        if token_pe_type == "sinusoidal":
            self.token_pos_embedding = SinusoidalPositionalEmbedding(hidden_dim, max_len=max_tokens)
        elif token_pe_type == "learnable":
            self.token_pos_embedding = LearnablePositionalEmbedding(hidden_dim, max_len=max_tokens)
        else:
            raise ValueError(f"未知的token_pe_type: {token_pe_type}")
        
        # 如果是concat方式，需要线性投影
        if pe_fusion_type == "concat":
            self.proj = nn.Linear(hidden_dim * 2, hidden_dim)
        elif pe_fusion_type == "add":
            self.proj = nn.Identity()
        else:
            raise ValueError(f"未知的pe_fusion_type: {pe_fusion_type}")
    
    def forward(self, layer_indices: torch.Tensor, 
                token_in_layer_indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            layer_indices: (batch_size, seq_len) 或 (seq_len,)
            token_in_layer_indices: (batch_size, seq_len) 或 (seq_len,)
        
        Returns:
            position_embedding: (batch_size, seq_len, hidden_dim)
        """
        # 确保是2D张量
        if layer_indices.dim() == 1:
            layer_indices = layer_indices.unsqueeze(0)
            token_in_layer_indices = token_in_layer_indices.unsqueeze(0)
                
        # 层编码
        layer_emb = self.layer_pos_embedding(layer_indices)  # (batch_size, seq_len, hidden_dim)
        
        # token位置编码
        token_emb = self.token_pos_embedding(token_in_layer_indices)  # (batch_size, seq_len, hidden_dim)
        
        # 融合
        if self.pe_fusion_type == "add":
            pos_emb = layer_emb + token_emb
        elif self.pe_fusion_type == "concat":
            combined = torch.cat([layer_emb, token_emb], dim=-1)  # (batch_size, seq_len, hidden_dim*2)
            pos_emb = self.proj(combined)  # (batch_size, seq_len, hidden_dim)
        
        return pos_emb
