import torch
import torch.nn as nn
import torch.nn.functional as F
import math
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


# ======================================================================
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
        return self.mlp(z_score(condition)) # [batch_size, output_dim]


# ======================================================================
class AdaGN(nn.Module):
    """
    Adaptive Group Normalization
    将条件注入到GroupNorm中
    在diffusion模型中，用于条件化生成

    Args:
        num_groups: 分组数
        num_channels: 通道数
        cond_dim: 条件向量维度

    Returns:
        out: (batch_size, channels, length)
    
    
    forward:
        Args:
            x: (batch_size, channels, length)
            cond: (batch_size, cond_dim)
        
        Returns:
            normalized_x: (batch_size, channels, length)
    """
    def __init__(self, num_groups: int, num_channels: int, cond_dim: int):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        
        # 条件投影层
        self.cond_proj = ConditionEmbedding(cond_dim, num_channels * 2)
        
        # GroupNorm
        self.norm = nn.GroupNorm(num_groups, num_channels)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, channels, length)  # GroupNorm 的标准格式
            cond: (batch_size, cond_dim)
        
        Returns:
            normalized_x: (batch_size, channels, length)
        """
        # 计算GroupNorm
        x_norm = self.norm(x)
        
        # 从条件计算scale和shift
        cond_params = self.cond_proj(cond)          # (batch_size, num_channels*2)
        scale, shift = cond_params.chunk(2, dim=1)  # 各(batch_size, num_channels)
        scale = scale.unsqueeze(-1)                 # (batch_size, num_channels, 1)
        shift = shift.unsqueeze(-1)                 # (batch_size, num_channels, 1)
        
        # 应用自适应归一化
        return x_norm * (1 + scale) + shift         # [batch_size, channels, length]


# ======================================================================
class AdaLN(nn.Module):
    """
    Adaptive Layer Normalization
    将条件注入到LayerNorm中
    在diffusion模型中，用于条件化生成
    
    Args:
        hidden_size: 隐藏层维度
        num_channels: 通道数
        cond_dim: 条件向量维度
    
    Returns:
        out: (batch_size, length, channels)
        
    forward:
        Args:
            x: (batch_size, length, channels)
            cond: (batch_size, cond_dim)
        
        Returns:
            normalized_x: (batch_size, length, channels)
    """
    def __init__(self, num_channels: int, cond_dim: int):
        super().__init__()
        self.num_channels = num_channels
        
        # 条件投影层
        self.cond_proj = ConditionEmbedding(cond_dim, num_channels * 2)
        
        # LayerNorm (归一化最后一个维度)
        self.norm = nn.LayerNorm(num_channels)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, length, channels)  # LayerNorm 的标准格式
            cond: (batch_size, cond_dim)
        
        Returns:
            normalized_x: (batch_size, length, channels)
        """
        # 计算LayerNorm (在最后一个维度上归一化)
        x_norm = self.norm(x)
        
        # 从条件计算scale和shift
        cond_params = self.cond_proj(cond)          # (batch_size, num_channels*2)
        scale, shift = cond_params.chunk(2, dim=1)  # 各(batch_size, num_channels)
        scale = scale.unsqueeze(1)                  # (batch_size, 1, num_channels)
        shift = shift.unsqueeze(1)                  # (batch_size, 1, num_channels)
        
        # 应用自适应归一化
        return x_norm * (1 + scale) + shift         # [batch_size, length, channels]


# ======================================================================
def linear_beta_scheduler(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    """线性beta调度"""
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_scheduler(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """余弦beta调度"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def sigmoid_beta_scheduler(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    """Sigmoid beta调度"""
    betas = torch.linspace(-6, 6, timesteps)
    betas = torch.sigmoid(betas) * (beta_end - beta_start) + beta_start
    return betas


def get_beta_scheduler(schedule_type: str, timesteps: int, **kwargs) -> torch.Tensor:
    """获取beta调度"""
    if schedule_type == "linear":
        return linear_beta_scheduler(timesteps, **kwargs)
    elif schedule_type == "cosine":
        return cosine_beta_scheduler(timesteps)
    elif schedule_type == "sigmoid":
        return sigmoid_beta_scheduler(timesteps, **kwargs)
    else:
        raise ValueError(f"Unknown beta schedule: {schedule_type}")


# ======================================================================







