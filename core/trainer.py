# core/trainer.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import wandb
from tqdm import tqdm
import numpy as np
from typing import Dict, Any
from data.data_loader import create_data_loaders
from models.conditional_diffusion import get_conditional_diffusion


class EMA:
    """指数移动平均"""
    
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # 注册影子参数
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新影子参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data
    
    def apply_shadow(self):
        """应用影子参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class Trainer:
    """训练器"""
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.data.loader.device if torch.cuda.is_available() else "cpu")
        
        # 创建实验目录
        self.exp_dir = cfg.train.exp_dir
        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, "results"), exist_ok=True)
        
        # 设置随机种子
        torch.manual_seed(cfg.train.seed)
        np.random.seed(cfg.train.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.train.seed)
        
        # 初始化WandB
        if self._should_log():
            wandb.init(project="lora-diffusion", config=dict(cfg))
        
        # 数据加载
        print("加载数据...")
        self.train_loader, self.val_loader, self.dataset = create_data_loaders(cfg)
        
        # 模型
        print("初始化模型...")
        self.model = get_conditional_diffusion(
            cfg, 
            num_seeds=self.dataset.get_num_seeds(),
            num_tokens=self.dataset.get_num_tokens()
        ).to(self.device)
        
        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay
        )
        
        # 学习率调度器
        self.lr_scheduler = self._get_lr_scheduler()
        
        # 混合精度训练
        self.scaler = GradScaler() if cfg.train.use_amp else None
        
        # EMA
        self.ema = None
        if cfg.train.use_ema:
            self.ema = EMA(self.model, decay=cfg.train.ema_decay)
        
        # 损失记录
        self.train_losses = []
        self.val_losses = []
        
        # 当前epoch
        self.current_epoch = 0
    
    def _should_log(self):
        """检查是否应该记录日志"""
        return hasattr(self.cfg, 'wandb') and self.cfg.wandb.get('enable', False)
    
    def _get_lr_scheduler(self):
        """获取学习率调度器"""
        if self.cfg.train.lr_scheduler == "cosine_warmup":
            # Cosine annealing with warmup
            def cosine_warmup(epoch):
                warmup_epochs = 10
                if epoch < warmup_epochs:
                    return (epoch + 1) / warmup_epochs
                else:
                    progress = (epoch - warmup_epochs) / (self.cfg.train.num_epochs - warmup_epochs)
                    return 0.5 * (1 + np.cos(np.pi * progress))
            
            scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, cosine_warmup)
        elif self.cfg.train.lr_scheduler == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, 
                T_max=self.cfg.train.num_epochs,
                eta_min=self.cfg.train.min_lr
            )
        else:
            scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=100, gamma=0.5)
        
        return scheduler
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")
        for batch in pbar:
            # 移动到设备
            tokens = batch['tokens'].to(self.device)
            condition = batch['condition'].to(self.device)
            seed_ids = batch['seed_id'].to(self.device)
            layer_indices = batch['layer_indices'].to(self.device)
            token_in_layer_indices = batch['token_in_layer_indices'].to(self.device)
            
            # 前向传播
            if self.scaler is not None:
                # 混合精度训练
                with autocast():
                    loss_dict = self.model(
                        tokens=tokens,
                        condition=condition,
                        seed_ids=seed_ids,
                        layer_indices=layer_indices,
                        token_in_layer_indices=token_in_layer_indices
                    )
                    loss = loss_dict['loss']
                
                # 反向传播
                self.scaler.scale(loss).backward()
                
                # 梯度裁剪
                if self.cfg.train.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.cfg.train.grad_clip
                    )
                
                # 优化器步
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # 普通训练
                loss_dict = self.model(
                    tokens=tokens,
                    condition=condition,
                    seed_ids=seed_ids,
                    layer_indices=layer_indices,
                    token_in_layer_indices=token_in_layer_indices
                )
                loss = loss_dict['loss']
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪
                if self.cfg.train.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.cfg.train.grad_clip
                    )
                
                # 优化器步
                self.optimizer.step()
            
            # 清零梯度
            self.optimizer.zero_grad()
            
            # 更新EMA
            if self.ema is not None:
                self.ema.update()
            
            # 记录损失
            total_loss += loss.item()
            num_batches += 1
            
            # 更新进度条
            pbar.set_postfix({
                'loss': loss.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
            
            # WandB记录
            if self._should_log() and num_batches % 10 == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/lr': self.optimizer.param_groups[0]['lr'],
                    'epoch': self.current_epoch + num_batches / len(self.train_loader)
                })
        
        # 平均损失
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="验证"):
                # 移动到设备
                tokens = batch['tokens'].to(self.device)
                condition = batch['condition'].to(self.device)
                seed_ids = batch['seed_id'].to(self.device)
                layer_indices = batch['layer_indices'].to(self.device)
                token_in_layer_indices = batch['token_in_layer_indices'].to(self.device)
                
                # 前向传播
                loss_dict = self.model(
                    tokens=tokens,
                    condition=condition,
                    seed_ids=seed_ids,
                    layer_indices=layer_indices,
                    token_in_layer_indices=token_in_layer_indices
                )
                
                total_loss += loss_dict['loss'].item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        
        # WandB记录
        if self._should_log():
            wandb.log({
                'val/loss': avg_loss,
                'epoch': self.current_epoch + 1
            })
        
        return avg_loss
    
    def save_checkpoint(self, filename):
        """保存检查点"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'cfg': self.cfg
        }
        
        if self.ema is not None:
            checkpoint['ema_shadow'] = self.ema.shadow
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        checkpoint_path = os.path.join(self.exp_dir, "checkpoints", filename)
        torch.save(checkpoint, checkpoint_path)
        print(f"检查点已保存: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'ema_shadow' in checkpoint and self.ema is not None:
            self.ema.shadow = checkpoint['ema_shadow']
        
        if 'scaler_state_dict' in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        
        print(f"从 epoch {self.current_epoch} 加载检查点")
    
    def run(self):
        """运行训练"""
        print(f"开始训练，共 {self.cfg.train.num_epochs} 个epoch")
        print(f"设备: {self.device}")
        print(f"实验目录: {self.exp_dir}")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.current_epoch, self.cfg.train.num_epochs):
            self.current_epoch = epoch
            
            # 训练
            train_loss = self.train_epoch()
            
            # 验证
            val_loss = self.validate()
            
            # 学习率调度
            self.lr_scheduler.step()
            
            # 打印进度
            print(f"Epoch {epoch+1}/{self.cfg.train.num_epochs}: "
                  f"train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint("best_model.pt")
                print(f"新的最佳验证损失: {val_loss:.6f}")
            
            # 定期保存
            if (epoch + 1) % self.cfg.train.save_interval == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")
            
            # 保存最后一个检查点
            self.save_checkpoint("last_checkpoint.pt")
        
        print("训练完成!")
        
        # 保存最终模型
        self.save_checkpoint("final_model.pt")
        
        # 关闭WandB
        if self._should_log():
            wandb.finish()