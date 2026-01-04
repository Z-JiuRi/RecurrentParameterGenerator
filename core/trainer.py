# core/trainer.py
import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from omegaconf import OmegaConf

from data.data_loader import create_data_loaders
from models.rpg import RecurrentParameterGenerator
from utils.tools import EMA, mkdir, setup_logger, setup_seed
from utils.visualize import setup_global_fonts, plot_heatmap, plot_gaussian, plot_histogram
from utils.scheduler import get_lr_scheduler

import logging
logger = logging.getLogger(__name__)


class Trainer:
    """训练器"""
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.data.loader.device if torch.cuda.is_available() else "cpu")
# ==========================================================================================
        # 创建实验目录
        self.exp_dir = mkdir(cfg.train.exp_dir)
        self.ckpt_dir = mkdir(self.exp_dir / "ckpts")
        self.log_dir = mkdir(self.exp_dir / "logs")
        self.hist_dir = mkdir(self.exp_dir / "results" / "hist")
        self.heatmap_dir = mkdir(self.exp_dir / "results" / "heatmaps")
        self.diff_dir = mkdir(self.exp_dir / "results" / "diff")
        OmegaConf.save(self.cfg, self.log_dir / "config.yaml")
        logger.info(f"config:\n{OmegaConf.to_yaml(self.cfg)}")
# ==========================================================================================        
        setup_global_fonts()
        setup_seed(cfg.train.seed)
        setup_logger(self.log_dir)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
# ==========================================================================================        
        self.train_loader, self.test_loader = create_data_loaders(cfg)
        logger.info(f"[训练]: {len(self.train_loader.dataset)}")
        logger.info(f"[测试]: {len(self.test_loader.dataset)}")
# ==========================================================================================        
        self.model = RecurrentParameterGenerator(cfg).to(self.device)
        logger.info(f"[模型参数量]: {sum(p.numel() for p in self.model.parameters())}")
# ==========================================================================================        
        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay
        )
# ==========================================================================================        
        # 创建学习率调度器
        self.scheduler = get_lr_scheduler(self.optimizer, cfg)
#==========================================================================================       
        # 混合精度训练
        self.scaler = GradScaler()
        
        # EMA 模型
        self.ema = None
        if cfg.train.use_ema:
            self.ema = EMA(self.model, decay=cfg.train.ema_decay)
        
        # 当前epoch
        self.current_epoch = 1
    
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"[Train] Epoch [{self.current_epoch}/{self.cfg.train.num_epochs}]")
        for batch_idx, batch in enumerate(pbar):
            # 移动到设备
            tokens = batch['tokens'].transpose(1, 2).to(self.device) # [batch_size, seq_len, token_size]
            condition = batch['condition'].to(self.device) # [batch_size, cond_dim]
            perm_state_indices = batch['perm_state_indices'].to(self.device) # [batch_size]
            layer_indices = batch['layer_indices'].to(self.device) # [batch_size, seq_len]
            token_indices = batch['token_indices'].to(self.device) # [batch_size, seq_len]
            
            # 前向传播, 混合精度训练
            with autocast(device_type='cuda'):
                loss_dict = self.model(
                    x_0=tokens,
                    condition=condition,
                    layer_indices=layer_indices,
                    token_indices=token_indices,
                    permutation_state_indices=perm_state_indices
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
            
            # 清零梯度
            self.optimizer.zero_grad()
            
            # 更新EMA
            if self.ema is not None:
                self.ema.update()
            
            # 记录损失
            total_loss += loss.item()
            num_batches += 1

            # Tensorboard 记录
            global_step = (self.current_epoch - 1) * len(self.train_loader) + batch_idx
            self.writer.add_scalar('train/loss', loss.item(), global_step)
            self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], global_step)
            self.writer.add_scalar('train/cos', loss_dict['cos'].item(), global_step)
            self.writer.add_scalar('train/euclidean', loss_dict['euclidean'].item(), global_step)
            
            # 绘图
            if batch_idx == len(self.train_loader) - 1 and self.current_epoch % self.cfg.train.plot_interval == 0:
                pre = loss_dict['pre']
                tgt = loss_dict['tgt']
                plot_histogram(pre, tgt, self.hist_dir / f"[Train] {self.current_epoch}")
                plot_heatmap(pre, tgt, self.heatmap_dir / f"[Train] {self.current_epoch}")
                plot_gaussian(pre - tgt, self.diff_dir / f"[Train] {self.current_epoch}")
            
            # 更新进度条
            pbar.set_postfix({
                'loss': loss.item(),
                'lr': self.optimizer.param_groups[0]['lr'],
                'cos': loss_dict['cos'].item(),
                'euclidean': loss_dict['euclidean'].item()
            })
            
        # 平均损失
        avg_loss = total_loss / num_batches
        return avg_loss
# ==========================================================================================    
    def test(self):
        """测试"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc=f"[Test] Epoch [{self.current_epoch}/{self.cfg.train.num_epochs}]")
            for batch_idx, batch in enumerate(pbar):
                # 移动到设备
                tokens = batch['tokens'].transpose(1, 2).to(self.device)
                condition = batch['condition'].to(self.device)
                perm_state_indices = batch['perm_state_indices'].to(self.device)
                layer_indices = batch['layer_indices'].to(self.device)
                token_indices = batch['token_indices'].to(self.device)
                
                # 前向传播
                loss_dict = self.model(
                    x_0=tokens,
                    condition=condition,
                    layer_indices=layer_indices,
                    token_indices=token_indices,
                    permutation_state_indices=perm_state_indices
                )
                
                total_loss += loss_dict['loss'].item()
                num_batches += 1
                
                # Tensorboard 记录
                global_step = (self.current_epoch - 1) * len(self.train_loader) + batch_idx
                self.writer.add_scalar('test/loss', loss_dict['loss'].item(), global_step)
                self.writer.add_scalar('test/cos', loss_dict['cos'].item(), global_step)
                self.writer.add_scalar('test/euclidean', loss_dict['euclidean'].item(), global_step)
                
                # 绘图
                if batch_idx == len(self.test_loader) - 1 and self.current_epoch % self.cfg.train.plot_interval == 0:
                    pre = loss_dict['pre']
                    tgt = loss_dict['tgt']
                    plot_histogram(pre, tgt, self.hist_dir / f"[Test] {self.current_epoch}")
                    plot_heatmap(pre, tgt, self.heatmap_dir / f"[Test] {self.current_epoch}")
                    plot_gaussian(pre - tgt, self.diff_dir / f"[Test] {self.current_epoch}")
                
                # 更新进度条
                pbar.set_postfix({
                    'loss': loss_dict['loss'].item(),
                    'cos': loss_dict['cos'].item(),
                    'euclidean': loss_dict['euclidean'].item()
                })
        avg_loss = total_loss / num_batches        
        return avg_loss
# ==========================================================================================    
    def save_checkpoint(self, filename):
        """保存检查点"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'cfg': self.cfg,
            'scaler_state_dict': self.scaler.state_dict()
        }
        if self.ema is not None:
            checkpoint['ema_shadow'] = self.ema.shadow
        checkpoint_path = self.ckpt_dir / filename
        torch.save(checkpoint, checkpoint_path)
        # logger.info(f"检查点已保存: {checkpoint_path}")
# ==========================================================================================    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        if 'ema_shadow' in checkpoint and self.ema is not None:
            self.ema.shadow = checkpoint['ema_shadow']
# ==========================================================================================        
    def run(self):
        """运行训练"""
        logger.info(f"开始训练，共 {self.cfg.train.num_epochs} 个epoch")
        logger.info(f"设备: {self.device}")
        logger.info(f"实验目录: {self.exp_dir}")
        
        best_test_loss = float('inf')
        
        for epoch in range(self.current_epoch, self.cfg.train.num_epochs + 1):
            self.current_epoch = epoch
            
            # 训练
            train_loss = self.train_epoch()
            
            # 测试
            test_loss = self.test()
            
            # 学习率调度
            self.scheduler.step()
            
            # 打印进度
            logger.info(f"Epoch {epoch}/{self.cfg.train.num_epochs}: "
                  f"train_loss={train_loss:.4e}, test_loss={test_loss:.4e}")
            
            # 保存最佳模型
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                self.save_checkpoint("best.pt")
                # logger.info(f"新的最佳测试损失: {test_loss:.4e}")
            
            self.save_checkpoint(f"latest.pt")
            
        logger.info("训练完成!")
