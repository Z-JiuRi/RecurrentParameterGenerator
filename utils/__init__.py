# utils/__init__.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Optional


def setup_seed(seed: int):
    """设置随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def count_parameters(model):
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model, path):
    """保存模型"""
    torch.save(model.state_dict(), path)


def load_model(model, path, device='cpu'):
    """加载模型"""
    model.load_state_dict(torch.load(path, map_location=device))
    return model


def visualize_tokens(tokens, title="Tokens Visualization", save_path=None):
    """可视化tokens"""
    plt.figure(figsize=(12, 8))
    plt.imshow(tokens.cpu().numpy(), aspect='auto', cmap='viridis')
    plt.colorbar()
    plt.title(title)
    plt.xlabel("Token Dimension")
    plt.ylabel("Token Index")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_losses(train_losses, val_losses, save_path=None):
    """绘制损失曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Losses')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()