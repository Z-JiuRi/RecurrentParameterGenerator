# core/inferencer.py
import os
import torch
import numpy as np
from tqdm import tqdm
import pickle
from typing import Dict, Optional, List, Tuple, Any



from data.data_loader import LoRADataset
from models.rpg import RecurrentParameterGenerator


class Inferencer:
    """推理器"""
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.data.loader.device if torch.cuda.is_available() else "cpu")
        
        # 模型
        print("初始化模型...")
        self.model = RecurrentParameterGenerator(cfg).to(self.device)
        
        # 加载检查点
        ckpt_path = getattr(self.cfg.inference, 'checkpoint_path', None)
        if ckpt_path is None:
            ckpt_path = self.cfg.train.exp_dir + "/ckpts/best.pt"
        if not os.path.exists(ckpt_path):
            alt_path = os.path.join(self.cfg.train.exp_dir, "ckpts", "best.pt")
            ckpt_path = alt_path if os.path.exists(alt_path) else ckpt_path
        self.load_checkpoint(ckpt_path)
        
        token_size = self.cfg.data.token_size
        ori_shape = self.cfg.data.ori_shape
        self.num_tokens_per_layer = {
            'a1': ori_shape['a1'][0] * ori_shape['a1'][1] // token_size,
            'b1': ori_shape['b1'][0] * ori_shape['b1'][1] // token_size,
            'a2': ori_shape['a2'][0] * ori_shape['a2'][1] // token_size,
            'b2': ori_shape['b2'][0] * ori_shape['b2'][1] // token_size
        }
        
        self.layerid_indices = {
            'a1': 0,
            'b1': 1, 
            'a2': 2,
            'b2': 3
        }
        
        self.original_shapes = {
            'a1': (2, 64),
            'b1': (2048, 2),
            'a2': (2, 2048),
            'b2': (64, 2)
        }
        
        # 设置为评估模式
        self.model.eval()
        
        # 创建输出目录
        self.output_dir = cfg.inference.output_dir
        os.makedirs(self.output_dir, exist_ok=True)
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        # 加载模型权重
        # if 'ema_shadow' in checkpoint and self.cfg.train.use_ema:
        #     # 使用EMA权重
        #     print("使用EMA权重...")
        #     self.model.load_state_dict(checkpoint['ema_shadow'])
        # else:
        #     # 使用普通权重
        #     self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"从 {checkpoint_path} 加载模型")
    
    
    def generate_from_condition(self, condition: torch.Tensor, 
                                use_ddim: bool = True,
                                ddim_steps: int = 50) -> Dict[str, torch.Tensor]:
        """
        从条件生成LoRA权重
        
        Args:
            condition: (cond_dim,) 或 (batch_size, cond_dim)
            use_ddim: 是否使用DDIM
            ddim_steps: DDIM步数
        
        Returns:
            生成的LoRA矩阵字典
        """
        # 准备条件
        if condition.dim() == 1:
            condition = condition.unsqueeze(0)  # (1, cond_dim)
        
        batch_size = condition.shape[0]
        
        
        # 创建位置索引
        token_indices = torch.cat([torch.arange(self.num_tokens_per_layer['a1'], dtype=torch.long),
                                   torch.arange(self.num_tokens_per_layer['b1'], dtype=torch.long),
                                   torch.arange(self.num_tokens_per_layer['a2'], dtype=torch.long),
                                   torch.arange(self.num_tokens_per_layer['b2'], dtype=torch.long)], dim=0)
        
        layer_indices = torch.cat([torch.full((self.num_tokens_per_layer['a1'],), self.layerid_indices['a1'], dtype=torch.long), 
                                   torch.full((self.num_tokens_per_layer['b1'],), self.layerid_indices['b1'], dtype=torch.long),
                                   torch.full((self.num_tokens_per_layer['a2'],), self.layerid_indices['a2'], dtype=torch.long),
                                   torch.full((self.num_tokens_per_layer['b2'],), self.layerid_indices['b2'], dtype=torch.long)], dim=0)
        
        # 扩展到batch大小
        token_indices = token_indices.unsqueeze(0).expand(batch_size, -1).to(self.device)
        layer_indices = layer_indices.unsqueeze(0).expand(batch_size, -1).to(self.device)
        
        # 生成
        with torch.no_grad():
            generated_tokens = self.model.sample(
                condition=condition.to(self.device),
                layer_indices=layer_indices,
                token_indices=token_indices,
                use_ddim=use_ddim,
                ddim_steps=ddim_steps,
                eta=0.0
            )  # (batch_size, channels, seq_len)
            
            # 转置回 (batch_size, seq_len, token_size)
            generated_tokens = generated_tokens.transpose(1, 2)
        
        # 重组为LoRA矩阵
        lora_matrices = self.reconstruct_tokens(
            generated_tokens=generated_tokens,
            original_shapes=self.original_shapes
        )
        
        return lora_matrices
    
    
    def batch_generate(self, condition_list: list, output_prefix: str = "batch", **kwargs):
        """
        批量生成
        
        Args:
            condition_list: 条件列表
            output_prefix: 输出前缀
        
        Returns:
            所有生成结果
        """
        all_results = []
        
        for i, condition in enumerate(tqdm(condition_list, desc="批量生成")):
            # 生成
            lora_matrices = self.generate_from_condition(
                condition=condition,
                **kwargs
            )
            
            # 保存
            output_path = os.path.join(
                self.output_dir, 
                f"{output_prefix}_{i:04d}.pkl"
            )
            
            with open(output_path, 'wb') as f:
                pickle.dump({
                    'condition': condition.cpu().numpy() if torch.is_tensor(condition) else condition,
                    'lora_matrices': {k: v.cpu().numpy() for k, v in lora_matrices.items()},
                    'index': i
                }, f)
            
            all_results.append(lora_matrices)
        
        return all_results
    
    def reconstruct_tokens(self, generated_tokens: torch.Tensor, original_shapes: Dict[str, Tuple[int, int]]) -> Dict[str, torch.Tensor]:
        """
        从生成的tokens中重组LoRA矩阵
        
        Args:
            generated_tokens: (batch_size, seq_len, token_size)
            original_shapes: 原始形状字典
        
        Returns:
            重组后的LoRA矩阵字典
        """
        lora_matrices = {}
        start_idx = 0
        
        # 顺序必须与 generate_from_condition 中一致: a1, b1, a2, b2
        for layer_name in ['a1', 'b1', 'a2', 'b2']:
            num_tokens = self.num_tokens_per_layer[layer_name]
            end_idx = start_idx + num_tokens
            
            # 提取当前层的tokens
            # generated_tokens: (batch_size, seq_len, token_size)
            layer_tokens = generated_tokens[:, start_idx:end_idx, :] # (batch_size, num_tokens, token_size)
            
            # 重组为原始形状
            # 首先展平后两个维度: (batch_size, num_tokens * token_size)
            flat_layer = layer_tokens.reshape(generated_tokens.shape[0], -1)
            
            target_shape = original_shapes[layer_name] # (d1, d2)
            
            # 检查元素数量是否匹配
            expected_elements = target_shape[0] * target_shape[1]
            if flat_layer.shape[1] != expected_elements:
                # 如果不匹配，可能是padding或者token size不对，这里假设是精确匹配
                # 如果token size是64，num_tokens是计算出来的，应该匹配
                raise ValueError(f"Layer {layer_name} element count mismatch. Expected {expected_elements}, got {flat_layer.shape[1]}")

            # reshape为 (batch_size, d1, d2)
            reconstructed_matrix = flat_layer.reshape(generated_tokens.shape[0], *target_shape)
            
            lora_matrices[layer_name] = reconstructed_matrix
            
            start_idx = end_idx
            
        return lora_matrices
    
    def run(self):
        """运行推理"""
        print("开始推理...")
        
        # 从文件加载条件并生成
        if not hasattr(self.cfg.inference, 'condition_path'):
            return
        condition = torch.load(self.cfg.inference.condition_path, weights_only=False)
        lora_matrices = self.generate_from_condition(condition)
        torch.save(lora_matrices, os.path.join(self.output_dir, "01105.pth"))
        print(f"输出目录: {self.output_dir}")
        print("推理完成!")
