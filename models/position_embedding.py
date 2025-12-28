# models/position_embedding.py
import torch
import torch.nn as nn
import math
from typing import Optional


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
    
    def __init__(self, hidden_dim: int, num_layers: int = 4, 
                 token_pe_type: str = "sinusoidal", 
                 pe_fusion_type: str = "add",
                 max_token_pos: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pe_fusion_type = pe_fusion_type
        
        # 层编码
        self.layer_embedding = nn.Embedding(num_layers, hidden_dim)
        
        # token位置编码
        if token_pe_type == "sinusoidal":
            self.token_pos_embedding = SinusoidalPositionalEmbedding(hidden_dim, max_len=max_token_pos)
        elif token_pe_type == "learnable":
            self.token_pos_embedding = LearnablePositionalEmbedding(hidden_dim, max_len=max_token_pos)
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
        
        batch_size, seq_len = layer_indices.shape
        
        # 层编码
        layer_emb = self.layer_embedding(layer_indices)  # (batch_size, seq_len, hidden_dim)
        
        # token位置编码
        token_emb = self.token_pos_embedding(token_in_layer_indices)  # (batch_size, seq_len, hidden_dim)
        
        # 融合
        if self.pe_fusion_type == "add":
            pos_emb = layer_emb + token_emb
        elif self.pe_fusion_type == "concat":
            combined = torch.cat([layer_emb, token_emb], dim=-1)  # (batch_size, seq_len, hidden_dim*2)
            pos_emb = self.proj(combined)  # (batch_size, seq_len, hidden_dim)
        
        return pos_emb


def get_position_embedding(cfg):
    """获取位置编码模块"""
    return LayerTokenPositionEmbedding(
        hidden_dim=cfg.model.rpg.hidden_dim,
        num_layers=cfg.model.position.num_layers,  # 固定4个LoRA层
        token_pe_type=cfg.model.position.token_pe_type,
        pe_fusion_type=cfg.model.position.pe_fusion_type,
        max_token_pos=cfg.model.position.max_token_pos
    )

# # 测试代码
# if __name__ == "__main__":
#     from omegaconf import OmegaConf
#     # 模拟输入
#     batch_size = 2
#     seq_len = 10
#     layer_indices = torch.randint(0, 4, (batch_size, seq_len))  # 模拟4层
#     token_in_layer_indices = torch.randint(0, 64, (batch_size, seq_len))  # 模拟64个token
    
#     print(layer_indices.shape,'\n',layer_indices)
#     print(token_in_layer_indices.shape,'\n',token_in_layer_indices)
    
#     cfg = OmegaConf.create({
#         "model": {
#             "rpg": {
#                 "hidden_dim": 64
#             },
#             "position": {
#                 "num_layers": 4,
#                 "token_pe_type": "learnable",
#                 "pe_fusion_type": "concat",
#                 "max_token_pos": 64
#             }
#         }
#     })
    
#     # 创建模型
#     model = get_position_embedding(cfg)
    
#     # 前向传播
#     output = model(layer_indices, token_in_layer_indices)
#     print(output.shape)  # 应输出 (2, 10, hidden_dim)
