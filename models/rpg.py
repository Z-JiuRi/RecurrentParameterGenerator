import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, Any

from models.prototype.prototype import PrototypeGenerator
from models.diffusion.ddpm import GaussianDiffusion
from models.diffusion.denoiser import get_denoiser
from models.embedding import LayerTokenPositionEmbedding


class RecurrentParameterGenerator(nn.Module):
    """
    端到端的 RecurrentParameterGenerator 模型
    
    包含模块:
    1. PositionEmbedding: 生成层/Token位置编码
    2. Prototype Generator: 生成每个Token对应的Prototype
    3. denoiser_model: 扩散模型的去噪网络，接收 (x_t, t, proto, cond)
    4. DDPM: 控制扩散过程
    
    forward:
        Args:
            x_0 (torch.Tensor): 初始输入，形状 (batch_size, channels, seq_len)
            cond (torch.Tensor): 条件输入，形状 (batch_size, cond_dim)
            layer_idx (torch.Tensor): 层索引，形状 (batch_size, seq_len)
            token_idx (torch.Tensor): Token索引，形状 (batch_size, seq_len)
            perm_state_indices (torch.Tensor): 置换状态索引，形状 (batch_size,)
        
        Returns:
            torch.Tensor: 去噪后的输出，形状 (batch_size, channels, seq_len)
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        # 1. 位置编码模块
        self.pos_embedding = LayerTokenPositionEmbedding(
            hidden_dim=cfg.model.rpg.hidden_dim,
            token_pe_type=cfg.model.position.token_pe_type,
            pe_fusion_type=cfg.model.position.pe_fusion_type,
            max_layers=cfg.model.position.max_layers,
            max_tokens=cfg.model.position.max_tokens
        )
        
        # 2. 原型生成模块
        self.proto_generator = PrototypeGenerator(
            hidden_dim=cfg.model.rpg.hidden_dim,
            cond_dim=cfg.model.rpg.cond_dim,
            proto_drop=cfg.model.rpg.proto_drop,
            num_seeds=cfg.model.rpg.num_seeds,
            learnable_null=cfg.model.rpg.learnable_null,
            rnn_type=cfg.model.rnn.type,
            num_layers=cfg.model.rnn.num_layers,
            dropout=cfg.model.rnn.dropout,
            bidirectional=cfg.model.rnn.bidirectional,
            nhead=cfg.model.rnn.head,
            dim_feedforward=cfg.model.rnn.dim_feedforward,
            d_state=cfg.model.rnn.d_state,
            d_conv=cfg.model.rnn.d_conv,
            expand=cfg.model.rnn.expand,
        )
        
        # 3. 去噪模型模块
        self.denoiser = get_denoiser(cfg)
        
        # 4. DDPM 模块
        self.diffusion = GaussianDiffusion(
            denoiser=self.denoiser,
            timesteps=cfg.model.diffusion.timesteps,
            beta_scheduler=cfg.model.diffusion.beta_scheduler,
            beta_start=cfg.model.diffusion.beta_start,
            beta_end=cfg.model.diffusion.beta_end,
            prediction_type=cfg.model.diffusion.prediction_type
        )

    def get_prototypes(
        self,
        condition: torch.Tensor,
        layer_indices: torch.Tensor,
        token_indices: torch.Tensor,
        permutation_state_indices: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        辅助函数：生成Prototypes
        """
        # 生成位置编码
        pos_emb = self.pos_embedding(layer_indices, token_indices)
        
        # 生成Prototypes
        # pos_emb: (batch, seq_len, hidden_dim)
        # prototypes: (batch, prototype_dim, seq_len) - 内部已经做了transpose
        prototypes = self.proto_generator(
            condition=condition,
            permutation_state_indices=permutation_state_indices,
            position_emb=pos_emb
        )
        return prototypes

    def forward(
        self, 
        x_0: torch.Tensor, 
        condition: torch.Tensor,
        layer_indices: torch.Tensor,
        token_indices: torch.Tensor,
        permutation_state_indices: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        训练前向传播
        
        Args:
            x_0 (torch.Tensor): 目标数据，形状 (batch_size, channels, seq_len)
            condition (torch.Tensor): 条件向量，形状 (batch_size, cond_dim)
            layer_indices (torch.Tensor): 层索引，形状 (batch_size, seq_len)
            token_indices (torch.Tensor): Token索引，形状 (batch_size, seq_len)
            permutation_state_indices (Optional[torch.Tensor]): 置换状态索引，形状 (batch_size,)
            
        Returns:
            Dict[str, torch.Tensor]: 包含 loss, cos 等指标
        """
        # 1. 获取 Prototypes
        # [Batch, ProtoDim, SeqLen]
        prototypes = self.get_prototypes(condition, layer_indices, token_indices, permutation_state_indices)
        
        # 2. 计算 DDPM Loss
        # 这里会将 prototypes 作为条件传入 UNet
        loss_dict = self.diffusion(
            x_0=x_0,
            proto=prototypes,
            cond=condition,
            noise=None # 自动生成噪声
        )
        
        return loss_dict

    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        layer_indices: torch.Tensor,
        token_indices: torch.Tensor,
        use_ddim: bool = False,
        ddim_steps: int = 50,
        eta: float = 0.0
    ) -> torch.Tensor:
        """
        推理/采样函数
        
        Args:
            condition (torch.Tensor): 条件向量，形状 (batch_size, cond_dim)
            layer_indices (torch.Tensor): 目标生成的层索引，形状 (batch_size, seq_len)
            token_indices (torch.Tensor): 目标生成的Token索引，形状 (batch_size, seq_len)
            use_ddim (bool): 是否使用DDIM加速
            
        Returns:
            torch.Tensor: 生成的数据，形状 (batch_size, channels, seq_len)
        """
        # 1. 获取 Prototypes (推理模式下 permutation_state_indices 为 None)
        prototypes = self.get_prototypes(
            condition=condition,
            layer_indices=layer_indices,
            token_indices=token_indices,
            permutation_state_indices=None
        )
        
        # 2. DDPM 采样
        # 注意: ddpm.sample 会调用 denoiser, denoiser 需要 (x_t, t, proto, cond)
        # prototypes 和 condition 会被自动传递
        samples = self.diffusion.sample(
            proto=prototypes,
            cond=condition,
            use_ddim=use_ddim,
            ddim_steps=ddim_steps,
            eta=eta
        )
        
        return samples
