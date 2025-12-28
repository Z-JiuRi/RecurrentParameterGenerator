# core/inferencer.py
import os
import torch
import numpy as np
from tqdm import tqdm
import pickle
from data.data_loader import LoRADataset
from models.conditional_diffusion import get_conditional_diffusion


class Inferencer:
    """推理器"""
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.data.loader.device if torch.cuda.is_available() else "cpu")
        
        # 加载数据集（仅用于获取信息）
        print("加载数据集信息...")
        self.dataset = LoRADataset(
            root_dir=cfg.data.root_dir,
            token_size=cfg.data.token_size
        )
        
        # 模型
        print("初始化模型...")
        self.model = get_conditional_diffusion(
            cfg,
            num_seeds=self.dataset.get_num_seeds(),
            num_tokens=self.dataset.get_num_tokens()
        ).to(self.device)
        
        # 加载检查点
        self.load_checkpoint(cfg.inference.checkpoint_path)
        
        # 设置为评估模式
        self.model.eval()
        
        # 创建输出目录
        self.output_dir = cfg.inference.output_dir
        os.makedirs(self.output_dir, exist_ok=True)
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载模型权重
        if 'ema_shadow' in checkpoint and self.cfg.train.use_ema:
            # 使用EMA权重
            print("使用EMA权重...")
            self.model.load_state_dict(checkpoint['ema_shadow'])
        else:
            # 使用普通权重
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"从 {checkpoint_path} 加载模型")
    
    def generate_from_condition(self, condition: torch.Tensor, 
                                num_samples: int = 1,
                                use_ddim: bool = True,
                                ddim_steps: int = 50) -> Dict[str, torch.Tensor]:
        """
        从条件生成LoRA权重
        
        Args:
            condition: (cond_dim,) 或 (batch_size, cond_dim)
            num_samples: 生成样本数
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
        layer_indices = []
        token_in_layer_indices = []
        
        dataset_info = self.dataset.get_layer_info()
        num_tokens_per_layer = dataset_info['num_tokens_per_layer']
        
        for layer_name in ['a1', 'b1', 'a2', 'b2']:
            num_tokens = num_tokens_per_layer[layer_name]
            layer_idx = dataset_info['layer_indices'][layer_name]
            
            layer_indices.extend([layer_idx] * num_tokens)
            token_in_layer_indices.extend(list(range(num_tokens)))
        
        # 转换为张量并扩展batch维度
        layer_indices = torch.tensor(layer_indices, dtype=torch.long)  # (num_tokens,)
        token_in_layer_indices = torch.tensor(token_in_layer_indices, dtype=torch.long)  # (num_tokens,)
        
        layer_indices = layer_indices.unsqueeze(0).expand(batch_size, -1).to(self.device)  # (batch_size, num_tokens)
        token_in_layer_indices = token_in_layer_indices.unsqueeze(0).expand(batch_size, -1).to(self.device)  # (batch_size, num_tokens)
        
        # 生成
        with torch.no_grad():
            generated_tokens = self.model.sample(
                condition=condition.to(self.device),
                layer_indices=layer_indices,
                token_in_layer_indices=token_in_layer_indices,
                use_ddim=use_ddim,
                ddim_steps=ddim_steps,
                eta=0.0
            )  # (batch_size, num_tokens, token_size)
        
        # 重组为LoRA矩阵
        lora_matrices = self.model.reconstruct_tokens(
            generated_tokens=generated_tokens,
            dataset_info=dataset_info
        )
        
        return lora_matrices
    
    def generate_for_dataid(self, dataid: str, seed: str = None, 
                            num_samples: int = 1, **kwargs):
        """
        为特定dataid生成LoRA权重
        
        Args:
            dataid: 数据ID
            seed: 可选的seed（用于获取条件）
            num_samples: 生成样本数
        
        Returns:
            生成的LoRA矩阵
        """
        # 加载条件
        if seed is None:
            # 使用第一个seed
            seed = list(self.dataset.seed_to_id.keys())[0]
        
        condition_path = os.path.join(
            self.cfg.data.root_dir,
            "conditions",
            seed,
            f"{dataid}.pth"
        )
        
        if not os.path.exists(condition_path):
            raise FileNotFoundError(f"条件文件不存在: {condition_path}")
        
        condition = torch.load(condition_path, map_location='cpu')  # (512,)
        
        # 生成
        lora_matrices = self.generate_from_condition(
            condition=condition,
            num_samples=num_samples,
            **kwargs
        )
        
        # 保存
        output_path = os.path.join(self.output_dir, f"{dataid}_generated.pkl")
        with open(output_path, 'wb') as f:
            pickle.dump({
                'condition': condition.numpy(),
                'lora_matrices': {k: v.cpu().numpy() for k, v in lora_matrices.items()},
                'dataid': dataid,
                'seed': seed
            }, f)
        
        print(f"生成结果已保存到: {output_path}")
        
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
    
    def run(self):
        """运行推理"""
        print("开始推理...")
        
        # 这里可以根据具体需求调用不同的生成方法
        # 例如：
        # 1. 从文件加载条件并生成
        # 2. 批量生成
        # 3. 交互式生成
        
        print(f"输出目录: {self.output_dir}")
        print("推理完成!")