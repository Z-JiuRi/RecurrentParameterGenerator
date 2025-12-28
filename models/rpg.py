# models/rpg.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .rnn import get_rnn_model


class RecurrentPrototypeGenerator(nn.Module):
    """
    RPG原型生成器
    
    生成流程:
    1. condition -> 原型0
    2. condition + permutation_state -> 原型1
    3. 位置编码 -> 原型2...原型N (通过RNN)
    
    训练时随机丢弃原型，推理时只有condition
    """
    
    def __init__(self, cfg, num_seeds: int):
        super().__init__()
        self.cfg = cfg
        self.hidden_dim = cfg.model.rpg.hidden_dim
        self.cond_dim = cfg.model.rpg.cond_dim
        self.guidance_p = cfg.model.rpg.guidance_p
        
        # 条件嵌入
        self.condition_embedding = nn.Sequential(
            nn.Linear(cfg.model.rpg.cond_dim, cfg.model.rpg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.model.rpg.hidden_dim, cfg.model.rpg.hidden_dim)
        )
        
        # 置换状态嵌入 (seed嵌入)
        self.permutation_embedding = nn.Embedding(num_seeds, cfg.model.rpg.hidden_dim)
        
        # 可学习的空嵌入（用于原型丢弃）
        if cfg.model.rpg.learnable_null:
            self.null_embedding = nn.Parameter(torch.randn(1, 1, cfg.model.rpg.hidden_dim))
        else:
            self.register_buffer('null_embedding', torch.zeros(1, 1, cfg.model.rpg.hidden_dim))
        
        # 原型0生成器 (仅条件)
        self.prototype0_generator = nn.Sequential(
            nn.Linear(cfg.model.rpg.hidden_dim, cfg.model.rpg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.model.rpg.hidden_dim, cfg.model.rpg.hidden_dim)
        )
        
        # 原型1生成器 (条件 + 置换状态)
        self.prototype1_generator = nn.Sequential(
            nn.Linear(cfg.model.rpg.hidden_dim * 2, cfg.model.rpg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.model.rpg.hidden_dim, cfg.model.rpg.hidden_dim)
        )
        
        # RNN用于生成后续原型
        self.rnn = get_rnn_model(cfg)
        
        # 原型投影层 (将RNN输出投影到原型维度)
        self.prototype_proj = nn.Linear(
            cfg.model.rpg.hidden_dim, 
            cfg.model.rnn.prototype_dim
        )
    
    def forward(self, condition: torch.Tensor, 
                permutation_state: Optional[torch.Tensor] = None,
                position_emb: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
        """
        Args:
            condition: (batch_size, cond_dim)
            permutation_state: (batch_size,) 训练时提供，推理时为None
            position_emb: (batch_size, seq_len, hidden_dim) 位置编码
            
        Returns:
            prototypes: (batch_size, seq_len, prototype_dim)
        """
        batch_size = condition.shape[0]
        
        # 编码条件
        cond_emb = self.condition_embedding(condition)  # (batch_size, hidden_dim)
        
        # 生成原型0 (仅条件)
        prototype0 = self.prototype0_generator(cond_emb)  # (batch_size, hidden_dim)
        
        # 生成原型1 (条件 + 置换状态)
        if permutation_state is not None:
            # 训练模式：有置换状态
            perm_emb = self.permutation_embedding(permutation_state)  # (batch_size, hidden_dim)
            prototype1_input = torch.cat([cond_emb, perm_emb], dim=-1)  # (batch_size, hidden_dim*2)
            prototype1 = self.prototype1_generator(prototype1_input)  # (batch_size, hidden_dim)
        else:
            # 推理模式：没有置换状态，使用条件生成替代
            # FIXME: 这里是否需要单独的网络来生成替代的原型1？置换状态加一个空的
            prototype1 = self.prototype1_generator(
                torch.cat([cond_emb, cond_emb], dim=-1)
            )  # (batch_size, hidden_dim)
        
        # 训练时随机丢弃原型 (Classifier-Free Guidance)
        if self.training and self.guidance_p > 0:
            # 创建丢弃掩码
            drop_mask0 = torch.rand(batch_size, device=condition.device) < self.guidance_p
            drop_mask1 = torch.rand(batch_size, device=condition.device) < self.guidance_p
            
            # 应用丢弃
            prototype0 = torch.where(
                drop_mask0.view(-1, 1), 
                self.null_embedding.expand(batch_size, -1), 
                prototype0
            )
            prototype1 = torch.where(
                drop_mask1.view(-1, 1),
                self.null_embedding.expand(batch_size, -1),
                prototype1
            )
        
        # 准备RNN输入
        if position_emb is not None:
            # 如果有位置编码，与原型拼接
            seq_len = position_emb.shape[1]
            
            # 扩展原型到序列长度
            prototype0 = prototype0.unsqueeze(1).expand(-1, seq_len, -1)  # (batch_size, seq_len, hidden_dim)
            prototype1 = prototype1.unsqueeze(1).expand(-1, seq_len, -1)  # (batch_size, seq_len, hidden_dim)
            
            # 将原型0和1作为RNN的前两个时间步输入
            # 这里我们需要将原型与位置编码结合
            # 一种方式是将原型作为初始隐藏状态或添加到输入中
            # FIXME: 需要更优雅的方式将原型整合到RNN中
            
            # 简单实现：将原型与位置编码结合后输入RNN
            combined_input = position_emb + prototype0 + prototype1
            rnn_output = self.rnn(combined_input)  # (batch_size, seq_len, hidden_dim)
            
        else:
            # 如果没有位置编码，只生成前两个原型
            rnn_output = None
        
        # 投影到原型维度
        if rnn_output is not None:
            prototypes = self.prototype_proj(rnn_output)  # (batch_size, seq_len, prototype_dim)
        else:
            # 只返回前两个原型
            prototypes = torch.stack([prototype0, prototype1], dim=1)  # (batch_size, 2, prototype_dim)
            prototypes = self.prototype_proj(prototypes)
        
        return prototypes
    
    @torch.no_grad()
    def inference(self, condition: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """
        推理接口：仅使用条件生成原型
        
        Args:
            condition: (batch_size, cond_dim)
            num_tokens: 每个样本的token数
            
        Returns:
            prototypes: (batch_size, num_tokens, prototype_dim)
        """
        return self.forward(
            condition=condition,
            permutation_state=None,
            position_emb=None,  # FIXME: 推理时需要位置编码
            num_tokens=num_tokens
        )


def get_prototype_generator(cfg, num_seeds: int):
    """获取原型生成器"""
    return PrototypeGenerator(cfg, num_seeds)