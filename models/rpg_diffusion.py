import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, Any

import sys
sys.path.append('../')

from models.rpg import RecurrentPrototypeGenerator
from models.ddpm import GaussianDiffusion
from models.unet import UNet
from models.position_embedding import LayerTokenPositionEmbedding

class RPGDiffusion(nn.Module):
    """
    端到端的RPG-DDPM模型
    
    包含模块:
    1. PositionEmbedding: 生成层/Token位置编码
    2. RPG (Recurrent Prototype Generator): 生成每个Token对应的Prototype
    3. UNet: 扩散模型的去噪网络，接收 (x_t, t, proto, cond)
    4. DDPM: 控制扩散过程
    
    forward:
        Args:
            x_0 (torch.Tensor): 初始输入，形状 [B, init_ch, L]
            cond (torch.Tensor): 条件输入，形状 [B, cond_dim]
            layer_idx (torch.Tensor): 层索引，形状 [B, L]
            token_idx (torch.Tensor): Token索引，形状 [B, L]
            perm_state (torch.Tensor): 置换状态，形状 [B]
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        # 1. 位置编码模块
        self.pos_embedding = LayerTokenPositionEmbedding(
            hidden_dim=cfg.model.rpg.hidden_dim,
            num_layers=cfg.model.position.num_layers,
            token_pe_type=cfg.model.position.token_pe_type,
            pe_fusion_type=cfg.model.position.pe_fusion_type,
            max_token_pos=cfg.model.position.max_token_pos
        )
        
        # 2. RPG 模块
        # 注意: num_seeds 通常对应置换状态的数量，这里假设cfg中有定义
        num_seeds = cfg.model.rpg.num_seeds
        self.rpg = RecurrentPrototypeGenerator(cfg, num_seeds=num_seeds)
        
        # 3. UNet 模块
        self.unet = UNet(
            base_dim=cfg.model.diffusion.unet.base_dim,
            layer_channels=cfg.model.diffusion.unet.layer_channels,
            init_ch=cfg.model.diffusion.unet.init_ch,
            final_ch=cfg.model.diffusion.unet.final_ch,
            cond_dim=cfg.model.rpg.cond_dim,
            proto_dim=cfg.model.rnn.prototype_dim,
            num_res_blocks=cfg.model.diffusion.unet.num_res_blocks,
            attention_resolutions=cfg.model.diffusion.unet.attention_resolutions,
            dropout=cfg.model.diffusion.unet.dropout,
            use_linear_attention=cfg.model.diffusion.unet.use_linear_attention
        )
        
        # 4. DDPM 模块
        self.diffusion = GaussianDiffusion(
            denoiser_model=self.unet,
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
        permutation_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        辅助函数：生成Prototypes
        """
        # 生成位置编码
        pos_emb = self.pos_embedding(layer_indices, token_indices)
        
        # 生成Prototypes
        # pos_emb: (batch, seq_len, hidden_dim)
        # prototypes: (batch, prototype_dim, seq_len) - RPG内部已经做了transpose
        prototypes = self.rpg(
            condition=condition,
            permutation_state=permutation_state,
            position_emb=pos_emb
        )
        return prototypes

    def forward(
        self, 
        x_0: torch.Tensor, 
        condition: torch.Tensor,
        layer_indices: torch.Tensor,
        token_indices: torch.Tensor,
        permutation_state: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        训练前向传播
        
        Args:
            x_0: 目标数据 [Batch, Channels, SeqLen]
            condition: 条件向量 [Batch, CondDim]
            layer_indices: 层索引 [Batch, SeqLen]
            token_indices: Token索引 [Batch, SeqLen]
            permutation_state: 置换状态索引 [Batch] (可选，用于RPG训练增强)
            
        Returns:
            loss_dict: 包含 loss, mse, cos 等
        """
        # 1. 获取 Prototypes
        # [Batch, ProtoDim, SeqLen]
        prototypes = self.get_prototypes(condition, layer_indices, token_indices, permutation_state)
        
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
            condition: 条件向量
            layer_indices: 目标生成的层索引
            token_indices: 目标生成的Token索引
            use_ddim: 是否使用DDIM加速
            
        Returns:
            generated_data: [Batch, Channels, SeqLen]
        """
        # 1. 获取 Prototypes (推理模式下 permutation_state 为 None)
        prototypes = self.get_prototypes(
            condition=condition,
            layer_indices=layer_indices,
            token_indices=token_indices,
            permutation_state=None
        )
        
        # 2. DDPM 采样
        # 注意: ddpm.sample 会调用 unet, unet 需要 (x_t, t, proto, cond)
        # prototypes 和 condition 会被自动传递
        samples = self.diffusion.sample(
            proto=prototypes,
            cond=condition,
            use_ddim=use_ddim,
            ddim_steps=ddim_steps,
            eta=eta
        )
        
        return samples

# 测试代码
if __name__ == "__main__":
    from omegaconf import OmegaConf
    import sys
    sys.path.append("../")

    cfg = OmegaConf.load("../configs/config.yaml")
    
    # 实例化模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = RPGDiffusion(cfg).to(device)
    
    from data.data_loader import create_data_loaders
    
    # 创建数据加载器
    train_loader, val_loader, dataset = create_data_loaders(cfg)
    
    # 测试训练前向
    print("Testing Forward...")
    batch = next(iter(train_loader))
    x_0 = batch["tokens"].transpose(1, 2).to(device)
    cond = batch["condition"].to(device)
    layer_indices = batch["layer_indices"].to(device)
    token_indices = batch["token_indices"].to(device)
    perm_state = batch["perm_state"].to(device)
    loss_dict = model(x_0, cond, layer_indices, token_indices, perm_state)
    print(f"Loss: {loss_dict['loss'].item()}")