# data/data_loader.py
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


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
    加载LoRA权重数据集
    Args:
        data_dir: 数据集根目录
        token_size: 每个LoRA矩阵的token大小 (默认64)
    """
    def __init__(self, data_dir: str, token_size: int = 64):
        self.data_dir = Path(data_dir)
        self.token_size = token_size
        
        # 收集所有数据样本
        self.samples = []
        self.seed2id = {}
        self.dataid2id = {}
        
        # 扫描所有seed文件夹
        condition_dir = self.data_dir / "conditions"
        param_dir = self.data_dir / "params"
        
        if not condition_dir.exists() or not param_dir.exists():
            raise ValueError(f"目录结构不正确: {self.data_dir}")
        
        # 获取所有seed
        seed_dirs = sorted([d.name for d in condition_dir.iterdir() if d.is_dir()])
        
        # 创建seed到id的映射
        for i, seed in enumerate(seed_dirs):
            self.seed2id[seed] = i
        
        # 扫描所有数据样本
        sample_id = 0
        for seed in seed_dirs:
            seed_condition_dir = condition_dir / seed
            seed_param_dir = param_dir / seed
            if not seed_param_dir.exists():
                continue
            
            # 获取所有condition文件
            condition_files = list(seed_condition_dir.glob("*.pth"))
            
            for cond_file in condition_files:
                # 提取dataid
                dataid = cond_file.stem
                
                # 检查对应的参数文件是否存在
                a1_file = seed_param_dir / f"{dataid}_a1.pth"
                b1_file = seed_param_dir / f"{dataid}_b1.pth"
                a2_file = seed_param_dir / f"{dataid}_a2.pth"
                b2_file = seed_param_dir / f"{dataid}_b2.pth"
                
                if all(f.exists() for f in [a1_file, b1_file, a2_file, b2_file]):
                    self.samples.append({
                        'seed': seed,
                        'seed_id': self.seed2id[seed],
                        'dataid': dataid,
                        'condition_path': cond_file,
                        'a1_path': a1_file,
                        'b1_path': b1_file,
                        'a2_path': a2_file,
                        'b2_path': b2_file
                    })
                    
                    if dataid not in self.dataid2id:
                        self.dataid2id[dataid] = len(self.dataid2id)
                    
                    sample_id += 1
        
        print(f"加载了 {len(self.samples)} 个样本")
        print(f"Seed数量: {len(self.seed2id)}")
        print(f"DataID数量: {len(self.dataid2id)}")
        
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
    
    def _load_tensor(self, path) -> torch.Tensor:
        """加载.pth文件"""
        return torch.load(path, map_location='cpu', weights_only=True)
    
    def _flatten_and_tokenize(self, path: Path):
        """展平矩阵并分割成token"""
        tensor = self._load_tensor(path)
        # 展平
        flat = tensor.flatten().float()
        
        # 确保长度是token_size的倍数
        assert flat.shape[0] % self.token_size == 0, \
            f"矩阵大小 {flat.shape[0]} 不能被 token_size {self.token_size} 整除"
        
        # 分割成token
        num_tokens = flat.shape[0] // self.token_size
        tokens = flat.reshape(num_tokens, self.token_size)
        token_indices = torch.arange(num_tokens, dtype=torch.long)
        layer_indices = torch.full((num_tokens,), self.layer_indices[path.stem.split('_')[-1]], dtype=torch.long)
        return tokens, token_indices, layer_indices
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        # 加载条件
        condition = self._load_tensor(sample['condition_path'])  # (512,)
        
        # 加载并处理4个LoRA矩阵
        a1_tokens, a1_token_indices, a1_layer_indices = self._flatten_and_tokenize(sample['a1_path'])
        b1_tokens, b1_token_indices, b1_layer_indices = self._flatten_and_tokenize(sample['b1_path'])
        a2_tokens, a2_token_indices, a2_layer_indices = self._flatten_and_tokenize(sample['a2_path'])
        b2_tokens, b2_token_indices, b2_layer_indices = self._flatten_and_tokenize(sample['b2_path'])
        
        # 拼接所有token (132, 64)
        all_tokens = torch.cat([a1_tokens, b1_tokens, a2_tokens, b2_tokens], dim=0) # (seq_len, token_size)
        all_token_indices = torch.cat([a1_token_indices, b1_token_indices, a2_token_indices, b2_token_indices], dim=0) # (seq_len,)
        all_layer_indices = torch.cat([a1_layer_indices, b1_layer_indices, a2_layer_indices, b2_layer_indices], dim=0) # (seq_len,)
        
        # 原始矩阵形状信息（用于推理时重组）
        original_shapes = {
            'a1': (2, 64),
            'b1': (2048, 2),
            'a2': (2, 2048),
            'b2': (64, 2)
        }
        
        return {
            'tokens': all_tokens,  # (seq_len, token_size)
            'condition': condition,  # (512,)
            'perm_state': sample['seed_id'],  # scalar
            'layer_indices': all_layer_indices,  # (seq_len,)
            'token_indices': all_token_indices,  # (seq_len,)
            'original_shapes': original_shapes,  # dict
            'dataid': sample['dataid']
        }
    
    def get_num_seeds(self):
        """获取seed数量"""
        return len(self.seed2id)
    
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
        data_dir=cfg.data.data_dir,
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

# # 测试代码
# if __name__ == "__main__":
#     # 加载配置
#     from omegaconf import OmegaConf
#     import json
#     cfg = OmegaConf.load("../configs/config.yaml")
    
#     # 创建数据加载器
#     train_loader, val_loader, dataset = create_data_loaders(cfg)
    
#     # 打印数据集信息
#     print(f"训练集样本数: {len(train_loader.dataset)}")
#     print(f"验证集样本数: {len(val_loader.dataset)}")
    
#     def convert_to_serializable(obj):
#         import numpy as np
#         """递归地将Tensor和其他非JSON序列化对象转换为可序列化格式"""
#         if isinstance(obj, torch.Tensor):
#             # 转换为列表，并处理nan和inf
#             obj_np = obj.detach().cpu().numpy()
#             return np.where(np.isfinite(obj_np), obj_np, None).tolist()
        
#         elif isinstance(obj, np.ndarray):
#             # 处理numpy数组
#             return np.where(np.isfinite(obj), obj, None).tolist()
        
#         elif isinstance(obj, (np.integer, np.floating)):
#             # 处理numpy标量类型
#             return obj.item()
        
#         elif isinstance(obj, dict):
#             # 递归处理字典
#             return {key: convert_to_serializable(value) for key, value in obj.items()}
        
#         elif isinstance(obj, (list, tuple)):
#             # 递归处理列表和元组
#             return [convert_to_serializable(item) for item in obj]
        
#         elif hasattr(obj, '__dict__'):
#             # 处理自定义对象
#             return str(obj)
        
#         else:
#             # 处理基本类型或已可序列化的类型
#             return obj

#     def save_batch_to_json(batch, filename="batch_data.json"):
#         """保存一个批次数据到JSON"""
#         try:
#             # 深度转换整个batch
#             serializable_batch = convert_to_serializable(batch)
            
#             # 保存到JSON文件
#             with open(filename, 'w', encoding='utf-8') as f:
#                 json.dump(serializable_batch, f, indent=2, ensure_ascii=False)
            
#             print(f"数据已保存到 {filename}")
            
#             # 打印一些统计信息
#             print(f"批次中的键: {list(batch.keys())}")
#             for key, value in batch.items():
#                 if isinstance(value, torch.Tensor):
#                     print(f"{key}: tensor形状 = {value.shape}, dtype = {value.dtype}")
#                 elif isinstance(value, (list, tuple)):
#                     print(f"{key}: 列表/元组长度 = {len(value)}")
#                 elif isinstance(value, dict):
#                     print(f"{key}: 字典，键数量 = {len(value)}")
            
#             return serializable_batch
            
#         except Exception as e:
#             print(f"保存过程中发生错误: {e}")
#             print(f"错误类型: {type(e)}")
#             return None
    
#     # 打印一个批次的数据
#     batch = next(iter(train_loader))
#     save_batch_to_json(batch)