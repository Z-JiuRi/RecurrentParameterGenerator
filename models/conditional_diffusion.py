# models/conditional_diffusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
from .ddpm import GaussianDiffusion
from .unet import UNet, get_unet


class AdaGN(nn.Module):
    """
    Adaptive Group Normalization
    将条件注入到GroupNorm中
    """
    def __init__(self, num_groups: int, num_channels: int, cond_dim: int):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        
        # 条件投影层
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, num_channels * 2),
            nn.GELU(),
            nn.Linear(num_channels * 2, num_channels * 2)
        )
        
        # GroupNorm
        self.norm = nn.GroupNorm(num_groups, num_channels)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, channels, length)
            cond: (batch_size, cond_dim)
        
        Returns:
            normalized_x: (batch_size, channels, length)
        """
        batch_size = x.shape[0]
        
        # 计算GroupNorm
        x_norm = self.norm(x)
        
        # 从条件计算scale和shift
        cond_params = self.cond_proj(cond)  # (batch_size, num_channels*2)
        cond_params = cond_params.view(batch_size, 2, self.num_channels, 1)
        scale, shift = cond_params[:, 0], cond_params[:, 1]  # 各(batch_size, num_channels, 1)
        
        # 应用自适应归一化
        return x_norm * (1 + scale) + shift


class ConditionalUNet(nn.Module):
    """
    条件UNet，支持原型(token级)和条件(全局)两种条件注入
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        # 基础UNet
        self.unet = get_unet(cfg)
        
        # 原型投影层 (投影到UNet输入维度)
        prototype_dim = cfg.model.rnn.prototype_dim
        unet_cond_dim = cfg.model.unet.cond_dim
        
        self.prototype_proj = nn.Linear(prototype_dim, unet_cond_dim)
        
        # 全局条件注入 (AdaGN)
        self.ada_gn_layers = nn.ModuleList()
        
        # 为UNet的每个残差块添加AdaGN
        # 这里需要根据UNet的实际结构来调整
        # FIXME: 需要更精细地集成AdaGN到UNet的每个残差块中
        
        # 临时方案：在UNet输入前注入全局条件
        self.global_cond_proj = nn.Sequential(
            nn.Linear(cfg.model.rpg.cond_dim, unet_cond_dim),
            nn.GELU(),
            nn.Linear(unet_cond_dim, unet_cond_dim)
        )
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, 
                prototypes: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 噪声输入 (batch_size, channels, length)
            t: 时间步 (batch_size,)
            prototypes: 原型 (batch_size, num_tokens, prototype_dim)
            global_cond: 全局条件 (batch_size, cond_dim)
        
        Returns:
            去噪输出 (batch_size, channels, length)
        """
        batch_size, num_tokens, _ = prototypes.shape
        _, channels, length = x.shape
        
        # 投影原型到UNet条件维度
        prototypes_proj = self.prototype_proj(prototypes)  # (batch_size, num_tokens, unet_cond_dim)
        
        # 将原型加到输入特征上 (token级条件)
        # 需要将原型扩展到与x相同的空间维度
        if prototypes_proj.shape[1] == x.shape[2]:
            # 如果token数与长度匹配，直接添加
            x = x + prototypes_proj.transpose(1, 2)  # (batch_size, unet_cond_dim, length)
        else:
            # 否则需要插值
            prototypes_proj = prototypes_proj.transpose(1, 2)  # (batch_size, unet_cond_dim, num_tokens)
            prototypes_proj = F.interpolate(
                prototypes_proj, 
                size=length,
                mode='linear',
                align_corners=False
            )
            x = x + prototypes_proj
        
        # 投影全局条件
        global_cond_proj = self.global_cond_proj(global_cond)  # (batch_size, unet_cond_dim)
        
        # 调用UNet
        output = self.unet(x, t, global_cond_proj)
        
        return output


class TransformerDiffusion(nn.Module):
    """
    Transformer作为扩散模型的噪声预测器
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        transformer_cfg = cfg.model.diffusion.transformer
        
        self.token_size = cfg.data.token_size
        self.dim = transformer_cfg.dim
        
        # 输入投影
        self.input_proj = nn.Linear(self.token_size, self.dim)
        
        # 时间步嵌入
        self.time_embedding = nn.Sequential(
            nn.Linear(self.dim, self.dim * 4),
            nn.GELU(),
            nn.Linear(self.dim * 4, self.dim)
        )
        
        # Transformer层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.dim,
            nhead=transformer_cfg.heads,
            dim_feedforward=transformer_cfg.mlp_dim,
            dropout=transformer_cfg.dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=transformer_cfg.depth
        )
        
        # 原型条件注入
        self.prototype_proj = nn.Linear(cfg.model.rnn.prototype_dim, self.dim)
        
        # 全局条件注入 (添加到每个token)
        self.global_cond_proj = nn.Linear(cfg.model.rpg.cond_dim, self.dim)
        
        # 输出投影
        self.output_proj = nn.Linear(self.dim, self.token_size)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor,
                prototypes: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, num_tokens, token_size)
            t: (batch_size,)
            prototypes: (batch_size, num_tokens, prototype_dim)
            global_cond: (batch_size, cond_dim)
        
        Returns:
            output: (batch_size, num_tokens, token_size)
        """
        batch_size, num_tokens, _ = x.shape
        
        # 输入投影
        x_proj = self.input_proj(x)  # (batch_size, num_tokens, dim)
        
        # 时间步嵌入
        t_emb = self.time_embedding(t.unsqueeze(-1).float())  # (batch_size, dim)
        t_emb = t_emb.unsqueeze(1).expand(-1, num_tokens, -1)  # (batch_size, num_tokens, dim)
        
        # 原型条件
        prototype_cond = self.prototype_proj(prototypes)  # (batch_size, num_tokens, dim)
        
        # 全局条件
        global_cond_proj = self.global_cond_proj(global_cond)  # (batch_size, dim)
        global_cond_proj = global_cond_proj.unsqueeze(1).expand(-1, num_tokens, -1)  # (batch_size, num_tokens, dim)
        
        # 组合所有特征
        combined = x_proj + t_emb + prototype_cond + global_cond_proj
        
        # Transformer处理
        transformer_output = self.transformer(combined)  # (batch_size, num_tokens, dim)
        
        # 输出投影
        output = self.output_proj(transformer_output)  # (batch_size, num_tokens, token_size)
        
        return output


class ConditionalDiffusion(nn.Module):
    """
    完整的条件扩散模型
    整合原型生成和扩散过程
    """
    
    def __init__(self, cfg, num_seeds: int, num_tokens: int):
        super().__init__()
        self.cfg = cfg
        self.num_tokens = num_tokens
        self.token_size = cfg.data.token_size
        
        # 位置编码
        self.position_encoding = get_position_encoding(cfg)
        
        # 原型生成器
        self.prototype_generator = get_prototype_generator(cfg, num_seeds)
        
        # 扩散噪声预测器
        if cfg.model.diffusion.model_type == "unet":
            self.diffusion_model = ConditionalUNet(cfg)
        elif cfg.model.diffusion.model_type == "transformer":
            self.diffusion_model = TransformerDiffusion(cfg)
        else:
            raise ValueError(f"未知的扩散模型类型: {cfg.model.diffusion.model_type}")
        
        # 扩散过程
        self.diffusion = GaussianDiffusion(
            model=self.diffusion_model,
            timesteps=cfg.model.diffusion.num_timesteps,
            beta_schedule=cfg.model.diffusion.beta_schedule,
            prediction_type=cfg.model.diffusion.prediction_type,
            loss_type=cfg.model.diffusion.loss_type
        )
    
    def forward(self, tokens: torch.Tensor, condition: torch.Tensor,
                seed_ids: torch.Tensor, layer_indices: torch.Tensor,
                token_in_layer_indices: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        训练前向传播
        
        Args:
            tokens: (batch_size, num_tokens, token_size)
            condition: (batch_size, cond_dim)
            seed_ids: (batch_size,)
            layer_indices: (batch_size, num_tokens)
            token_in_layer_indices: (batch_size, num_tokens)
        
        Returns:
            损失字典
        """
        batch_size, num_tokens, token_size = tokens.shape
        
        # 位置编码
        position_emb = self.position_encoding(layer_indices, token_in_layer_indices)
        
        # 生成原型
        prototypes = self.prototype_generator(
            condition=condition,
            permutation_state=seed_ids,
            position_emb=position_emb,
            num_tokens=num_tokens
        )  # (batch_size, num_tokens, prototype_dim)
        
        # 将tokens reshape为扩散模型期望的形状
        if self.cfg.model.diffusion.model_type == "unet":
            # UNet期望 (batch_size, channels, length)
            x_0 = tokens.transpose(1, 2)  # (batch_size, token_size, num_tokens)
        else:
            # Transformer期望 (batch_size, num_tokens, token_size)
            x_0 = tokens
        
        # 计算扩散损失
        loss_dict = self.diffusion(
            x_0=x_0,
            cond={
                'prototypes': prototypes,
                'global_cond': condition
            }
        )
        
        return loss_dict
    
    @torch.no_grad()
    def sample(self, condition: torch.Tensor, layer_indices: torch.Tensor,
               token_in_layer_indices: torch.Tensor, use_ddim: bool = False,
               ddim_steps: int = 50, eta: float = 0.0) -> torch.Tensor:
        """
        采样生成LoRA权重
        
        Args:
            condition: (batch_size, cond_dim)
            layer_indices: (batch_size, num_tokens)
            token_in_layer_indices: (batch_size, num_tokens)
            use_ddim: 是否使用DDIM
            ddim_steps: DDIM步数
            eta: DDIM随机性参数
        
        Returns:
            generated_tokens: (batch_size, num_tokens, token_size)
        """
        batch_size = condition.shape[0]
        
        # 位置编码
        position_emb = self.position_encoding(layer_indices, token_in_layer_indices)
        
        # 生成原型 (推理模式)
        prototypes = self.prototype_generator.inference(
            condition=condition,
            num_tokens=self.num_tokens
        )  # (batch_size, num_tokens, prototype_dim)
        
        # 采样形状
        if self.cfg.model.diffusion.model_type == "unet":
            shape = (batch_size, self.token_size, self.num_tokens)
        else:
            shape = (batch_size, self.num_tokens, self.token_size)
        
        # 采样
        if use_ddim:
            generated = self.diffusion.ddim_sample(
                shape=shape,
                cond={
                    'prototypes': prototypes,
                    'global_cond': condition
                },
                ddim_steps=ddim_steps,
                eta=eta
            )
        else:
            generated = self.diffusion.p_sample_loop(
                shape=shape,
                cond={
                    'prototypes': prototypes,
                    'global_cond': condition
                }
            )
        
        # 调整形状
        if self.cfg.model.diffusion.model_type == "unet":
            generated = generated.transpose(1, 2)  # (batch_size, num_tokens, token_size)
        
        return generated
    
    def reconstruct_tokens(self, generated_tokens: torch.Tensor, 
                           dataset_info: Dict) -> Dict[str, torch.Tensor]:
        """
        将生成的tokens重组为4个LoRA矩阵
        
        Args:
            generated_tokens: (batch_size, num_tokens, token_size)
            dataset_info: 数据集信息
        
        Returns:
            lora_matrices: 包含4个LoRA矩阵的字典
        """
        batch_size = generated_tokens.shape[0]
        lora_matrices = {}
        
        # 获取层信息
        num_tokens_per_layer = dataset_info['num_tokens_per_layer']
        layer_token_starts = dataset_info['layer_token_starts']
        original_shapes = {
            'a1': (2, 64),
            'b1': (2048, 2),
            'a2': (2, 2048),
            'b2': (64, 2)
        }
        
        # 重组每个矩阵
        for layer_name in ['a1', 'b1', 'a2', 'b2']:
            start_idx = layer_token_starts[layer_name]
            num_tokens = num_tokens_per_layer[layer_name]
            
            # 提取该层的tokens
            layer_tokens = generated_tokens[:, start_idx:start_idx+num_tokens, :]  # (batch_size, num_tokens, 64)
            
            # 展平
            batch_flattened = []
            for i in range(batch_size):
                # 展平tokens
                flattened = layer_tokens[i].reshape(-1)  # (num_tokens*64,)
                
                # 截取到正确长度
                original_shape = original_shapes[layer_name]
                total_elements = original_shape[0] * original_shape[1]
                flattened = flattened[:total_elements]
                
                # reshape为原始形状
                matrix = flattened.reshape(original_shape)
                batch_flattened.append(matrix)
            
            # 堆叠
            lora_matrices[layer_name] = torch.stack(batch_flattened, dim=0)
        
        return lora_matrices


def get_conditional_diffusion(cfg, num_seeds: int, num_tokens: int):
    """获取条件扩散模型"""
    return ConditionalDiffusion(cfg, num_seeds, num_tokens)