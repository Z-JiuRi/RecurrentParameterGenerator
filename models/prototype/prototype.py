# models/rpg.py 根据条件，置换状态和位置编码生成原型
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from models.prototype.rnn import get_rnn_model

from models.embedding import ConditionEmbedding

class PrototypeGenerator(nn.Module):
    def __init__(
        self, 
        hidden_dim: int,
        cond_dim: int,
        proto_drop: float,
        num_seeds: int,
        learnable_null: bool = True,
        rnn_type: str = 'mamba',
        num_layers: int = 2,
        dropout: float = 0.0,
        bidirectional: bool = True,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        """
        原型生成器
        
        生成流程:
        1. condition -> 原型0
        2. permutation_state_indices -> 原型1
        3. 位置编码 -> 原型2...原型N (通过RNN)
        
        训练时随机丢弃原型，推理时只有condition
        
        Args:
            hidden_dim: 隐藏层维度
            cond_dim: 条件维度
            proto_drop: 原型丢弃概率
            num_seeds: 种子数量 (置换状态的维度)
            learnable_null: 是否学习可学习的空嵌入
            rnn_type: RNN模型类型
            num_layers: RNN层数
            dropout: RNN dropout概率
            bidirectional: 是否双向RNN
            nhead: Transformer头数
            dim_feedforward: Transformer前馈网络维度
            d_state: Mamba状态维度
            d_conv: Mamba卷积核大小
            expand: Mamba扩展因子
        
        Returns:
            prototypes: (batch_size, seq_len, hidden_dim)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.proto_drop = proto_drop
        self.num_seeds = num_seeds
        self.learnable_null = learnable_null
        
        # 条件嵌入
        self.condition_embedding = ConditionEmbedding(self.cond_dim, self.hidden_dim)
        
        # 置换状态嵌入 (seed嵌入)
        self.permutation_embedding = nn.Embedding(self.num_seeds, self.hidden_dim)
        
        # 可学习的空嵌入（用于原型丢弃）
        if self.learnable_null:
            self.null_embedding = nn.Parameter(torch.randn(1, self.hidden_dim)) # (1, hidden_dim)
        else:
            self.register_buffer('null_embedding', torch.zeros(1, self.hidden_dim)) # (1, hidden_dim)
        
        # 原型前缀生成器
        self.rnn_prefix_generator = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim) 
        )
        
        # RNN用于生成后续原型
        self.rnn = get_rnn_model(
            rnn_type=rnn_type,
            d_model=self.hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        
        # 原型投影层 (将RNN输出投影到原型维度)
        self.prototype_proj = nn.Linear(
            self.hidden_dim, 
            self.hidden_dim
        )
    
    def forward(self, 
                condition: torch.Tensor, 
                permutation_state_indices: Optional[torch.Tensor] = None,
                position_emb: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
        """
        Args:
            condition: (batch_size, cond_dim)
            permutation_state_indices: (batch_size,) 训练时提供，推理时为None
            position_emb: (batch_size, seq_len, hidden_dim) 位置编码
            
        Returns:
            prototypes: (batch_size, seq_len, hidden_dim)
        """
        batch_size = condition.shape[0]
        
        # 编码条件
        cond_emb = self.condition_embedding(condition)  # (batch_size, hidden_dim)
        
        # 根据置空概率随机置空条件嵌入
        drop_mask = torch.rand(batch_size, device=condition.device) < self.proto_drop
        cond_emb = torch.where(
            drop_mask.view(-1, 1),
            self.null_embedding.expand(batch_size, -1),
            cond_emb
        )
        
        # 编码置换状态
        if permutation_state_indices is not None: # 训练模式：有置换状态
            perm_emb = self.permutation_embedding(permutation_state_indices)  # (batch_size, hidden_dim)
            # 再随机置空置换状态嵌入
            drop_mask = torch.rand(batch_size, device=condition.device) < self.proto_drop
            perm_emb = torch.where(
                drop_mask.view(-1, 1),
                self.null_embedding.expand(batch_size, -1),
                perm_emb
            )
        else: # 推理模式：没有置换状态，置换状态使用null_embedding替代，然后再与条件拼接
            perm_emb = self.null_embedding.expand(batch_size, -1)  # (batch_size, hidden_dim)
        
        # 生成rnn输入序列0 (仅条件)
        rnn_input0 = self.rnn_prefix_generator(cond_emb).unsqueeze(1)  # (batch_size, 1, hidden_dim)
        
        # 生成rnn输入序列1 (置换状态)
        rnn_input1 = self.rnn_prefix_generator(perm_emb).unsqueeze(1)  # (batch_size, 1, hidden_dim)
        
        # 准备RNN输入，将rnn输入序列0和1 concat 到位置编码序列的头部
        combined_input = torch.cat([rnn_input0, rnn_input1, position_emb], dim=1)  # (batch_size, seq_len + 2, hidden_dim)
        
        rnn_output = self.rnn(combined_input)  # (batch_size, seq_len + 2, hidden_dim)
        
        # 投影到原型维度
        prototypes = self.prototype_proj(rnn_output)  # (batch_size, seq_len + 2, hidden_dim)
        
        # 只返回位置编码序列对应的原型
        return prototypes[:, 2:, :].transpose(1, 2)  # (batch_size, hidden_dim, seq_len)
