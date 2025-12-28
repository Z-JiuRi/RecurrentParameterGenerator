# data/data_loader.py
import os
import torch
from torch.utils.data import Dataset, DataLoader
import glob
from typing import Dict, List, Tuple
import numpy as np


class LoRADataset(Dataset):
    """
    加载LoRA权重数据集
    数据结构:
    data_dir/
    ├── conditions/
    │   ├── seed_0/
    │   │   ├── dataid_0.pth  # (512,)
    │   │   └── ...
    │   └── seed_1/
    │       └── ...
    └── params/
        ├── seed_0/
        │   ├── dataid_0_a1.pth  # (2, 64)
        │   ├── dataid_0_b1.pth  # (2048, 2)
        │   ├── dataid_0_a2.pth  # (2, 2048)
        │   ├── dataid_0_b2.pth  # (64, 2)
        │   └── ...
        └── seed_1/
            └── ...
    """
    
    def __init__(self, root_dir: str, token_size: int = 64):
        self.root_dir = root_dir
        self.token_size = token_size
        
        # 收集所有数据样本
        self.samples = []
        self.seed_to_id = {}
        self.dataid_to_id = {}
        
        # 扫描所有seed文件夹
        condition_dir = os.path.join(root_dir, "conditions")
        param_dir = os.path.join(root_dir, "params")
        
        if not os.path.exists(condition_dir) or not os.path.exists(param_dir):
            raise ValueError(f"目录结构不正确: {root_dir}")
        
        # 获取所有seed
        seed_dirs = sorted([d for d in os.listdir(condition_dir) 
                          if os.path.isdir(os.path.join(condition_dir, d))])
        
        # 创建seed到id的映射
        for i, seed in enumerate(seed_dirs):
            self.seed_to_id[seed] = i
        
        # 扫描所有数据样本
        sample_id = 0
        for seed in seed_dirs:
            seed_condition_dir = os.path.join(condition_dir, seed)
            seed_param_dir = os.path.join(param_dir, seed)
            
            if not os.path.exists(seed_param_dir):
                continue
                
            # 获取所有condition文件
            condition_files = glob.glob(os.path.join(seed_condition_dir, "*.pth"))
            
            for cond_file in condition_files:
                # 提取dataid
                filename = os.path.basename(cond_file)
                dataid = filename.replace(".pth", "")
                
                # 检查对应的参数文件是否存在
                a1_file = os.path.join(seed_param_dir, f"{dataid}_a1.pth")
                b1_file = os.path.join(seed_param_dir, f"{dataid}_b1.pth")
                a2_file = os.path.join(seed_param_dir, f"{dataid}_a2.pth")
                b2_file = os.path.join(seed_param_dir, f"{dataid}_b2.pth")
                
                if all(os.path.exists(f) for f in [a1_file, b1_file, a2_file, b2_file]):
                    self.samples.append({
                        'seed': seed,
                        'seed_id': self.seed_to_id[seed],
                        'dataid': dataid,
                        'condition_path': cond_file,
                        'a1_path': a1_file,
                        'b1_path': b1_file,
                        'a2_path': a2_file,
                        'b2_path': b2_file
                    })
                    
                    if dataid not in self.dataid_to_id:
                        self.dataid_to_id[dataid] = len(self.dataid_to_id)
                    
                    sample_id += 1
        
        print(f"加载了 {len(self.samples)} 个样本")
        print(f"Seed数量: {len(self.seed_to_id)}")
        print(f"DataID数量: {len(self.dataid_to_id)}")
        
        # 计算每个矩阵的token数量
        self.num_tokens_per_layer = {
            'a1': 2,    # (2*64)/64 = 2 tokens
            'b1': 64,   # (2048*2)/64 = 64 tokens
            'a2': 64,   # (2*2048)/64 = 64 tokens
            'b2': 2     # (64*2)/64 = 2 tokens
        }
        
        # 总token数
        self.total_tokens = sum(self.num_tokens_per_layer.values())  # 132
        
        # 层索引映射
        self.layer_indices = {
            'a1': 0,
            'b1': 1, 
            'a2': 2,
            'b2': 3
        }
        
        # 各层token起始位置
        self.layer_token_starts = {}
        start = 0
        for layer_name, num_tokens in self.num_tokens_per_layer.items():
            self.layer_token_starts[layer_name] = start
            start += num_tokens
    
    def __len__(self):
        return len(self.samples)
    
    def _load_tensor(self, path: str) -> torch.Tensor:
        """加载.pth文件"""
        return torch.load(path, map_location='cpu', weights_only=True)
    
    def _flatten_and_tokenize(self, tensor: torch.Tensor) -> torch.Tensor:
        """展平矩阵并分割成token"""
        # 展平
        flat = tensor.flatten().float()
        
        # 确保长度是token_size的倍数
        assert flat.shape[0] % self.token_size == 0, \
            f"矩阵大小 {flat.shape[0]} 不能被 token_size {self.token_size} 整除"
        
        # 分割成token
        num_tokens = flat.shape[0] // self.token_size
        tokens = flat.reshape(num_tokens, self.token_size)
        
        return tokens
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载条件
        condition = self._load_tensor(sample['condition_path'])  # (512,)
        
        # 加载并处理4个LoRA矩阵
        a1_tokens = self._flatten_and_tokenize(self._load_tensor(sample['a1_path']))  # (2, 64)
        b1_tokens = self._flatten_and_tokenize(self._load_tensor(sample['b1_path']))  # (64, 64)
        a2_tokens = self._flatten_and_tokenize(self._load_tensor(sample['a2_path']))  # (64, 64)
        b2_tokens = self._flatten_and_tokenize(self._load_tensor(sample['b2_path']))  # (2, 64)
        
        # 拼接所有token (132, 64)
        all_tokens = torch.cat([a1_tokens, b1_tokens, a2_tokens, b2_tokens], dim=0)
        
        # 创建层索引 (132,)
        layer_indices = []
        for layer_name, num_tokens in self.num_tokens_per_layer.items():
            layer_idx = self.layer_indices[layer_name]
            layer_indices.extend([layer_idx] * num_tokens)
        layer_indices = torch.tensor(layer_indices, dtype=torch.long)
        
        # 创建层内token索引 (132,)
        token_in_layer_indices = []
        for layer_name, num_tokens in self.num_tokens_per_layer.items():
            token_in_layer_indices.extend(list(range(num_tokens)))
        token_in_layer_indices = torch.tensor(token_in_layer_indices, dtype=torch.long)
        
        # 原始矩阵形状信息（用于推理时重组）
        original_shapes = {
            'a1': (2, 64),
            'b1': (2048, 2),
            'a2': (2, 2048),
            'b2': (64, 2)
        }
        
        return {
            'tokens': all_tokens,  # (132, 64)
            'condition': condition,  # (512,)
            'seed_id': sample['seed_id'],  # scalar
            'layer_indices': layer_indices,  # (132,)
            'token_in_layer_indices': token_in_layer_indices,  # (132,)
            'original_shapes': original_shapes,  # dict
            'dataid': sample['dataid']
        }
    
    def get_num_seeds(self):
        """获取seed数量"""
        return len(self.seed_to_id)
    
    def get_num_tokens(self):
        """获取总token数"""
        return self.total_tokens
    
    def get_layer_info(self):
        """获取层信息"""
        return {
            'num_tokens_per_layer': self.num_tokens_per_layer,
            'layer_indices': self.layer_indices,
            'layer_token_starts': self.layer_token_starts
        }


def create_data_loaders(cfg):
    """创建训练和验证数据加载器"""
    dataset = LoRADataset(
        root_dir=cfg.data.root_dir,
        token_size=cfg.data.token_size
    )
    
    # 分割训练集和验证集 (90%训练, 10%验证)
    total_size = len(dataset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg.train.seed)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data.loader.batch_size,
        shuffle=True,
        num_workers=cfg.data.loader.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.data.loader.batch_size,
        shuffle=False,
        num_workers=cfg.data.loader.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, dataset