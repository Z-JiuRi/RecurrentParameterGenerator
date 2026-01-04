# utils/tools.py
import torch
import numpy as np
import random
import torch.nn.functional as F
import torch.nn as nn
from pathlib import Path

import logging
logger = logging.getLogger(__name__)

def setup_logger(log_dir: str):
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format=('[%(asctime)s|%(name)s]- %(message)s'),
        datefmt='%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_dir / "output.log"),
            logging.StreamHandler()
        ]
    )

def mkdir(path: str):
    """创建目录，可以直接输入 dir1/dir2/dir3"""
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def setup_seed(seed: int):
    """设置随机种子"""
    logger.info(f"Using seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EMA:
    """
    指数移动平均
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        self.register()
    
    def register(self):
        """注册模型参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """应用EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


def smooth_outliers(W, k=3, alpha=5, beta=100):
    """
    平滑惩罚离群值
    
    k: 离群值阈值，默认3个标准差
    alpha: 惩罚因子，默认5
    beta: softplus sharpness, 数值越大越接近硬阈值，但依旧平滑
    """
    mu = W.mean()
    sigma = W.std()
    d = W - mu

    # 平滑的 outlier 强度因子
    smooth = F.softplus((d.abs() - k * sigma) * beta) / beta

    W_new = mu + d / (1 + alpha * smooth)
    return W_new


def z_score(x, mean=None, std=None):
    if mean is None:
        mean = x.mean()
    if std is None:
        std = x.std()
    return (x - mean) / std, mean, std


def inv_z_score(x, mean, std):
    return x * std + mean