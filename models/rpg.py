# models/rpg.py 根据条件，置换状态和位置编码生成原型
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from models.rnn import get_rnn_model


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
            self.null_embedding = nn.Parameter(torch.randn(1, cfg.model.rpg.hidden_dim)) # (1, hidden_dim)
        else:
            self.register_buffer('null_embedding', torch.zeros(1, cfg.model.rpg.hidden_dim)) # (1, hidden_dim)
        
        # 原型0生成器 (仅条件)
        self.rnn_input0_generator = nn.Sequential(
            nn.Linear(cfg.model.rpg.hidden_dim, cfg.model.rpg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.model.rpg.hidden_dim, cfg.model.rpg.hidden_dim)
        )
        
        # 原型1生成器 (条件 + 置换状态)
        self.rnn_input1_generator = nn.Sequential(
            nn.Linear(cfg.model.rpg.hidden_dim * 2, cfg.model.rpg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.model.rpg.hidden_dim, cfg.model.rpg.hidden_dim)
        )
        
        # RNN用于生成后续原型 # FIXME: 为rnn设计初始隐藏状态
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
        # 根据置空概率随机置空条件嵌入
        drop_mask = torch.rand(batch_size, device=condition.device) < self.guidance_p
        cond_emb = torch.where(
            drop_mask.view(-1, 1),
            self.null_embedding.expand(batch_size, -1),
            cond_emb
        )
        
        # 编码置换状态
        if permutation_state is not None: # 训练模式：有置换状态
            perm_emb = self.permutation_embedding(permutation_state)  # (batch_size, hidden_dim)
            # 再随机置空置换状态嵌入
            drop_mask = torch.rand(batch_size, device=condition.device) < self.guidance_p
            perm_emb = torch.where(
                drop_mask.view(-1, 1),
                self.null_embedding.expand(batch_size, -1),
                perm_emb
            )
        else: # 推理模式：没有置换状态，置换状态使用null_embedding替代，然后再与条件拼接
            perm_emb = self.null_embedding.expand(batch_size, -1)  # (batch_size, hidden_dim)
        
        # 生成rnn输入序列0 (仅条件)
        rnn_input0 = self.rnn_input0_generator(cond_emb)  # (batch_size, hidden_dim)
        rnn_input0 = rnn_input0.unsqueeze(1) # 扩展成 (batch_size, 1, hidden_dim)
        
        # 生成rnn输入序列1 (条件 + 置换状态)
        rnn_input1 = self.rnn_input1_generator(torch.cat([cond_emb, perm_emb], dim=-1))  # (batch_size, hidden_dim)
        rnn_input1 = rnn_input1.unsqueeze(1) # 扩展成 (batch_size, 1, hidden_dim)
        
        # 准备RNN输入，将rnn输入序列0和1 concat 到位置编码序列的头部
        combined_input = torch.cat([rnn_input0, rnn_input1, position_emb], dim=1)  # (batch_size, seq_len + 2, hidden_dim)
        
        rnn_output = self.rnn(combined_input)  # (batch_size, seq_len + 2, hidden_dim)
        
        # 投影到原型维度
        prototypes = self.prototype_proj(rnn_output)  # (batch_size, seq_len + 2, prototype_dim)
        
        # 只返回位置编码序列对应的原型
        return prototypes[:, 2:, :].transpose(1, 2)  # (batch_size, prototype_dim, seq_len)

# # 测试代码
# if __name__ == "__main__":
#     from omegaconf import OmegaConf
    
#     # 加载配置
#     cfg = OmegaConf.create({
#         "model": {
#             "rpg": {
#                 "cond_dim": 512,
#                 "hidden_dim": 512,
#                 "guidance_p": 0.1,
#                 "learnable_null": True
#             },
#             "rnn": {
#                 "type": "GRU",
#                 "prototype_dim": 128,
#             },
#             "gru": {
#                 "hidden_dim": 512,
#                 "num_layers": 2,
#                 "bidirectional": True,
#                 "dropout": 0.1
#             }
#         }
#     })
    
#     # 初始化模型
#     model = RecurrentPrototypeGenerator(cfg, num_seeds=10)
    
#     # 模拟输入
#     batch_size = 10
#     cond_dim = cfg.model.rpg.cond_dim
#     seq_len = 5
    
#     condition = torch.randn(batch_size, cond_dim)
#     permutation_state = torch.randint(0, 10, (batch_size,))
#     position_emb = torch.randn(batch_size, seq_len, cfg.model.rpg.hidden_dim)
    
#     # 前向传播
#     prototypes = model(
#         condition=condition,
#         # permutation_state=permutation_state,
#         position_emb=position_emb
#     )
    
#     print(f"Output shape: {prototypes.shape}")  # 应输出 (batch_size, seq_len, prototype_dim)