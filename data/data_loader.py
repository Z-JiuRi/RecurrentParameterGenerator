# data/data_loader.py
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from utils.tools import z_score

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
    def __init__(self, data_dir: str, stats_file: str, token_size: int = 64, ori_shape: dict = None):
        self.data_dir = Path(data_dir)
        self.token_size = token_size
        self.stats_file = Path(stats_file)
        
        # 加载统计信息
        if self.stats_file.exists():
            self.stats = torch.load(self.stats_file, weights_only=True)
        else:
            self.stats = {}
        
        # 收集所有数据样本
        self.samples = []
        self.seed2id = {}
        
        # 扫描所有seed文件夹
        condition_dir = self.data_dir / "conditions"
        param_dir = self.data_dir / "params"
        
        if not condition_dir.exists() or not param_dir.exists():
            raise ValueError(f"目录结构不正确: {self.data_dir}")
        
        # 获取所有seed
        seed_dirs = sorted([d.name for d in condition_dir.iterdir() if d.is_dir()])
        
        # 创建seed到id的映射
        for i, seed_name in enumerate(seed_dirs):
            self.seed2id[seed_name] = i
        
        # 扫描所有数据样本
        for seed_name in seed_dirs:
            seed_condition_dir = condition_dir / seed_name
            seed_param_dir = param_dir / seed_name
            if not seed_param_dir.exists():
                raise ValueError(f"参数目录不存在: {seed_param_dir}")
            
            # 获取所有condition文件
            condition_files = list(seed_condition_dir.glob("*.pth"))
            
            for cond_file in condition_files:
                dataid = cond_file.stem # 提取dataid
                
                # 检查对应的参数文件是否存在
                a1_file = seed_param_dir / f"{dataid}_a1.pth"
                b1_file = seed_param_dir / f"{dataid}_b1.pth"
                a2_file = seed_param_dir / f"{dataid}_a2.pth"
                b2_file = seed_param_dir / f"{dataid}_b2.pth"
                
                if all(f.exists() for f in [a1_file, b1_file, a2_file, b2_file]):
                    self.samples.append({
                        'seed_id': self.seed2id[seed_name],
                        'dataid': dataid,
                        'seed_name': seed_name,
                        'condition_path': cond_file,
                        'a1_path': a1_file,
                        'b1_path': b1_file,
                        'a2_path': a2_file,
                        'b2_path': b2_file
                    })
        
        # # 计算每个矩阵的token数量
        # self.num_tokens_per_layer = {
        #     'a1': ori_shape['a1'][0] * ori_shape['a1'][1] // self.token_size,
        #     'b1': ori_shape['b1'][0] * ori_shape['b1'][1] // self.token_size,
        #     'a2': ori_shape['a2'][0] * ori_shape['a2'][1] // self.token_size,
        #     'b2': ori_shape['b2'][0] * ori_shape['b2'][1] // self.token_size
        # }
        
        # 层索引映射
        self.layer_indices = {
            'a1': 0,
            'b1': 1, 
            'a2': 2,
            'b2': 3
        }
        
    def __len__(self):
        return len(self.samples)
    
    def _load_tensor(self, path) -> torch.Tensor:
        """加载.pth文件"""
        return torch.load(path, map_location='cpu', weights_only=True)
    
    def _flatten_and_tokenize(self, path: Path):
        """展平矩阵并分割成token"""
        tensor = self._load_tensor(path)
        flat = tensor.flatten().float()
        
        # 确保长度是token_size的倍数
        assert flat.shape[0] % self.token_size == 0, \
            f"矩阵大小 {flat.shape[0]} 不能被 token_size {self.token_size} 整除"
        
        # 分割成token
        num_tokens = flat.shape[0] // self.token_size
        tokens = flat.reshape(num_tokens, self.token_size)
        token_indices = torch.arange(num_tokens, dtype=torch.long)
        layer_idx = self.layer_indices[path.stem.split('_')[-1]]
        layer_indices = torch.full((num_tokens,), layer_idx, dtype=torch.long)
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
        
        a1_tokens, a1_mean, a1_std = z_score(a1_tokens)
        b1_tokens, b1_mean, b1_std = z_score(b1_tokens)
        a2_tokens, a2_mean, a2_std = z_score(a2_tokens)
        b2_tokens, b2_mean, b2_std = z_score(b2_tokens)
        
        # 存储统计信息
        if not self.stats_file.exists():
            self.stats[sample['seed_name']] = {
                sample['dataid']: {
                    'a1': {'mean': a1_mean, 'std': a1_std},
                    'b1': {'mean': b1_mean, 'std': b1_std},
                    'a2': {'mean': a2_mean, 'std': a2_std},
                    'b2': {'mean': b2_mean, 'std': b2_std},
                }
            }
        
        # 拼接所有token
        all_tokens = torch.cat([a1_tokens, b1_tokens, a2_tokens, b2_tokens], dim=0) # (seq_len, token_size)
        all_token_indices = torch.cat([a1_token_indices, b1_token_indices, a2_token_indices, b2_token_indices], dim=0) # (seq_len,)
        all_layer_indices = torch.cat([a1_layer_indices, b1_layer_indices, a2_layer_indices, b2_layer_indices], dim=0) # (seq_len,)
        
        return {
            'tokens': all_tokens,  # (seq_len, token_size)
            'condition': condition,  # (512,)
            'perm_state_indices': sample['seed_id'],  # scalar
            'layer_indices': all_layer_indices,  # (seq_len,)
            'token_indices': all_token_indices,  # (seq_len,)
        }
    
    def get_num_seeds(self):
        """获取seed数量"""
        return len(self.seed2id)
    

def create_data_loaders(cfg):
    """创建训练和测试数据加载器"""
    dataset = LoRADataset(
        data_dir=cfg.data.data_dir,
        token_size=cfg.data.token_size,
        stats_file=cfg.data.stats_file,
        ori_shape=cfg.data.ori_shape
    )
    
    if not Path(cfg.data.stats_file).exists():
        torch.save(dataset.stats, cfg.data.stats_file)
    
    # 分割训练集和测试集 (90%训练, 10%测试)
    total_size = len(dataset)
    train_size = int(0.9 * total_size)
    
    indices = list(range(len(dataset)))
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]

    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data.loader.batch_size,
        shuffle=True,
        num_workers=cfg.data.loader.num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.data.loader.batch_size,
        shuffle=False,
        num_workers=cfg.data.loader.num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader