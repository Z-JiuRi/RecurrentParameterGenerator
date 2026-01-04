# models/ddpm.py
"""
DDPM扩散模型
支持eps、x、v三种预测方式
"""

import math
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_beta_scheduler(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    """线性beta调度"""
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_scheduler(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """余弦beta调度"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def sigmoid_beta_scheduler(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    """Sigmoid beta调度"""
    betas = torch.linspace(-6, 6, timesteps)
    betas = torch.sigmoid(betas) * (beta_end - beta_start) + beta_start
    return betas


def get_beta_scheduler(schedule_type: str, timesteps: int, **kwargs) -> torch.Tensor:
    """获取beta调度"""
    if schedule_type == "linear":
        return linear_beta_scheduler(timesteps, **kwargs)
    elif schedule_type == "cosine":
        return cosine_beta_scheduler(timesteps)
    elif schedule_type == "sigmoid":
        return sigmoid_beta_scheduler(timesteps, **kwargs)
    else:
        raise ValueError(f"Unknown beta schedule: {schedule_type}")

def extract(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
    """从a中提取t对应的值，并reshape以便广播"""
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion(nn.Module):
    """
    高斯扩散模型，支持三种预测类型:
    - eps: 预测噪声
    - x: 预测原始数据 (x_0)
    - v: 预测速度 (v-prediction)
    
    forward:
        前向传播（训练时调用）
        
        Args:
            x_0: 原始数据，  shape: (batch_size, channels, seq_len)
            proto: 原型，   shape: (batch_size, channels, seq_len)
            cond: 条件，    shape: (batch_size, cond_dim)
            noise: 噪声，   shape: (batch_size, channels, seq_len)
        
        Returns:
            loss_dict: 损失字典，包含 'loss', 'cos', 'euclidean'
    """
    
    def __init__(
        self,
        denoiser: nn.Module,
        timesteps: int = 1000,
        beta_scheduler: str = "cosine",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        prediction_type: str = "eps",
    ):
        """
        Args:
            denoiser: 去噪网络
            timesteps: 扩散步数
            beta_scheduler: beta调度类型
            beta_start: 线性调度起始值
            beta_end: 线性调度结束值
            prediction_type: 预测类型 ("eps", "x", "v")
        """
        super().__init__()
        
        self.denoiser = denoiser
        self.timesteps = timesteps
        self.prediction_type = prediction_type

        # 计算扩散参数
        betas = get_beta_scheduler(
            beta_scheduler, 
            timesteps,
            beta_start=beta_start,
            beta_end=beta_end
        )
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # 注册缓冲区
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # 前向过程参数
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1.0 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1))
        
        # 后验分布参数 q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance', 
                           torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
                           betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                           (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))
    
    def q_sample(
        self, 
        x_0: torch.Tensor, 
        t: torch.Tensor, 
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向扩散过程：q(x_t | x_0)
        
        Args:
            x_0: 原始数据 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
            noise: 噪声 (batch_size, channels, seq_len)
        
        Returns:
            x_t: 扩散后的样本 (batch_size, channels, seq_len)
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    def predict_x0_from_eps(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        eps: torch.Tensor
    ) -> torch.Tensor:
        """
        从预测的噪声计算x_0
        
        Args:
            x_t: 扩散后的样本 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
            eps: 预测的噪声 (batch_size, channels, seq_len)
        
        Returns:
            x_0: 原始数据 (batch_size, channels, seq_len)
        """
        sqrt_recip_alphas_cumprod_t = extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        sqrt_recipm1_alphas_cumprod_t = extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        
        return sqrt_recip_alphas_cumprod_t * x_t - sqrt_recipm1_alphas_cumprod_t * eps
    
    def predict_x0_from_v(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        v: torch.Tensor
    ) -> torch.Tensor:
        """
        从预测的速度计算x_0
        
        Args:
            x_t: 扩散后的样本 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
            v: 预测的速度 (batch_size, channels, seq_len)
        
        Returns:
            x_0: 原始数据 (batch_size, channels, seq_len)
        """
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        
        return sqrt_alphas_cumprod_t * x_t - sqrt_one_minus_alphas_cumprod_t * v
    
    def predict_eps_from_x0(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        x_0: torch.Tensor
    ) -> torch.Tensor:
        """
        从x_0计算噪声
        
        Args:
            x_t: 扩散后的样本 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
            x_0: 原始数据 (batch_size, channels, seq_len)
        
        Returns:
            eps: 预测的噪声 (batch_size, channels, seq_len)
        """
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        
        return (x_t - sqrt_alphas_cumprod_t * x_0) / sqrt_one_minus_alphas_cumprod_t
    
    def get_v(
        self, 
        x_0: torch.Tensor, 
        noise: torch.Tensor, 
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        计算v-prediction的目标
        
        Args:
            x_0: 原始数据 (batch_size, channels, seq_len)
            noise: 噪声 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
        
        Returns:
            v: 预测的速度 (batch_size, channels, seq_len)
        """
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        
        return sqrt_alphas_cumprod_t * noise - sqrt_one_minus_alphas_cumprod_t * x_0
    
    def q_posterior_mean_variance(
        self, 
        x_0: torch.Tensor, 
        x_t: torch.Tensor, 
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算后验分布 q(x_{t-1} | x_t, x_0) 的均值和方差
        
        Args:
            x_0: 原始数据 (batch_size, channels, seq_len)
            x_t: 扩散后的样本 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
        
        Returns:
            posterior_mean: 后验分布的均值 (batch_size, channels, seq_len)
            posterior_variance: 后验分布的方差 (batch_size, channels, seq_len)
            posterior_log_variance: 后验分布的对数方差 (batch_size, channels, seq_len)
        """
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_0 +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance = extract(self.posterior_log_variance, t, x_t.shape)
        
        return posterior_mean, posterior_variance, posterior_log_variance
    
    def denoiser_predictions(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        proto: torch.Tensor,
        cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取模型预测
        
        Args:
            x_t: 扩散后的样本 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
            proto: 原型 (batch_size, channels, seq_len)
            cond: 条件 (batch_size, cond_dim)
        
        Returns:
            pred_noise: 预测的噪声 (batch_size, channels, seq_len)
            pred_x0: 预测的x_0 (batch_size, channels, seq_len)
        """
        model_output = self.denoiser(x_t, t, proto, cond)
        
        if self.prediction_type == "eps":
            pred_noise = model_output
            pred_x0 = self.predict_x0_from_eps(x_t, t, pred_noise)
        
        elif self.prediction_type == "v":
            v = model_output
            pred_x0 = self.predict_x0_from_v(x_t, t, v)
            pred_noise = self.predict_eps_from_x0(x_t, t, pred_x0)
        
        elif self.prediction_type == "x":
            pred_x0 = model_output
            pred_noise = self.predict_eps_from_x0(x_t, t, pred_x0)

        else:
            raise ValueError(f"Unknown prediction type: {self.prediction_type}")
        
        return pred_noise, pred_x0
    
    def p_mean_variance(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        proto: torch.Tensor,
        cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算反向过程 p(x_{t-1} | x_t) 的均值和方差
        
        Args:
            x_t: 扩散后的样本 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
            proto: 原型 (batch_size, channels, seq_len)
            cond: 条件 (batch_size, cond_dim)
        
        Returns:
            model_mean: 模型预测的均值 (batch_size, channels, seq_len)
            posterior_variance: 后验分布的方差 (batch_size, channels, seq_len)
            posterior_log_variance: 后验分布的对数方差 (batch_size, channels, seq_len)
            pred_x0: 预测的x_0 (batch_size, channels, seq_len)
        """
        pred_noise, pred_x0 = self.denoiser_predictions(x_t, t, proto, cond)
        
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior_mean_variance(
            x_0=pred_x0, x_t=x_t, t=t
        )
        
        return model_mean, posterior_variance, posterior_log_variance, pred_x0
    
    @torch.no_grad()
    def p_sample(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        proto: torch.Tensor,
        cond: torch.Tensor
    ) -> torch.Tensor:
        """
        单步采样
        
        Args:
            x_t: 扩散后的样本 (batch_size, channels, seq_len)
            t: 时间步 (batch_size,)
            proto: 原型 (batch_size, channels, seq_len)
            cond: 条件 (batch_size, cond_dim)
        
        Returns:
            pred_x_prev: 预测的上一个时间步的样本 (batch_size, channels, seq_len)
        """
        b = x_t.shape[0]
        
        model_mean, _, model_log_variance, _ = self.p_mean_variance(x_t=x_t, t=t, proto=proto, cond=cond)
        
        noise = torch.randn_like(x_t)
        
        # t=0时不加噪声
        nonzero_mask = (t != 0).float().view(b, *([1] * (len(x_t.shape) - 1)))
        
        pred_x_prev = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
        
        return pred_x_prev
    
    @torch.no_grad()
    def p_sample_loop(
        self, 
        shape: Tuple[int, ...],
        proto: torch.Tensor,
        cond: torch.Tensor,
        return_intermediates: bool = False
    ) -> torch.Tensor:
        """
        完整的采样循环
        
        Args:
            shape: 样本形状 (batch_size, channels, seq_len)
            proto: 原型 (batch_size, channels, seq_len)
            cond: 条件 (batch_size, cond_dim)
            return_intermediates: 是否返回中间结果
        
        Returns:
            x: 采样结果 (batch_size, channels, seq_len)
            intermediates: 中间结果列表 (仅当return_intermediates=True时返回)
        """
        device = self.betas.device
        b = shape[0]
        
        # 从纯噪声开始
        x = torch.randn(shape, device=device)
        
        intermediates = [x] if return_intermediates else None
        
        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((b,), t, device=device, dtype=torch.long)
            x = self.p_sample(x, t_batch, proto, cond)
            
            if return_intermediates:
                intermediates.append(x)
        
        if return_intermediates:
            return x, intermediates
        return x
    
    @torch.no_grad()
    def ddim_sample(
        self,
        shape: Tuple[int, ...],
        proto: torch.Tensor,
        cond: torch.Tensor,
        ddim_steps: int = 50,
        eta: float = 0.0,
        return_intermediates: bool = False
    ) -> torch.Tensor:
        """
        DDIM采样
        
        Args:
            shape: 样本形状 (batch_size, channels, seq_len)
            proto: 原型 (batch_size, channels, seq_len)
            cond: 条件 (batch_size, cond_dim)
            ddim_steps: DDIM步数 (int)
            eta: DDIM随机性参数 (float)
            return_intermediates: 是否返回中间结果 (bool)
        
        Returns:
            x: 采样结果 (batch_size, channels, seq_len)
            intermediates: 中间结果列表 (仅当return_intermediates=True时返回)
        """
        device = self.betas.device
        b = shape[0]
        
        # 计算采样时间步
        times = torch.linspace(-1, self.timesteps - 1, steps=ddim_steps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))
        
        # 从纯噪声开始
        x = torch.randn(shape, device=device)
        
        intermediates = [x] if return_intermediates else None
        
        for time, time_prev in time_pairs:
            t = torch.full((b,), time, device=device, dtype=torch.long)
            
            pred_noise, pred_x0 = self.denoiser_predictions(x, t, proto, cond)
            
            if time_prev < 0:
                x = pred_x0
                continue
            
            alpha = self.alphas_cumprod[time]
            alpha_prev = self.alphas_cumprod[time_prev]
            
            sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha) * (1 - alpha / alpha_prev))
            
            c = torch.sqrt(1 - alpha_prev - sigma ** 2)
            
            noise = torch.randn_like(x)
            
            x = torch.sqrt(alpha_prev) * pred_x0 + c * pred_noise + sigma * noise
            
            if return_intermediates:
                intermediates.append(x)
        
        if return_intermediates:
            return x, intermediates
        return x
    
    @torch.no_grad()
    def sample(
        self,
        proto: torch.Tensor,
        cond: torch.Tensor,
        use_ddim: bool = False,
        ddim_steps: int = 50,
        eta: float = 0.0
    ) -> torch.Tensor:
        """
        采样接口
        
        Args:
            batch_size: 批大小 (int)
            proto: 原型 (batch_size, channels, seq_len)
            cond: 条件，shape: [batch_size, cond_dim]
            seq_len: 序列长度 (int)
            channels: 通道数 (int)
            use_ddim: 是否使用DDIM采样 (bool)
            ddim_steps: DDIM步数 (int)
            eta: DDIM随机性参数 (float)
        
        Returns:
            x: 采样结果，shape: [batch_size, channels, seq_len]
        """
        shape = proto.shape
        
        if use_ddim:
            return self.ddim_sample(shape, proto, cond, ddim_steps, eta)
        else:
            return self.p_sample_loop(shape, proto, cond)
    
    def loss_fn(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        proto: torch.Tensor,
        cond: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        计算训练损失
        
        Args:
            x_0: 原始数据，shape: [batch_size, channels, seq_len]
            t: 时间步，shape: [batch_size]
            proto: 原型 (batch_size, channels, seq_len)
            cond: 条件，shape: [batch_size, cond_dim]
            noise: 噪声，shape: [batch_size, channels, seq_len]
        
        Returns:
            loss_dict: 损失字典，包含'loss', 'cos', 'euclidean'
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        # 前向扩散
        x_t = self.q_sample(x_0, t, noise)
        
        # 模型预测
        model_output = self.denoiser(x_t, t, proto, cond)
        
        # 计算目标
        if self.prediction_type == "eps":
            target = noise
        elif self.prediction_type == "x":
            target = x_0
        elif self.prediction_type == "v":
            target = self.get_v(x_0, noise, t)
        else:
            raise ValueError(f"Unknown prediction type: {self.prediction_type}")
        
        # 计算损失
        loss = F.mse_loss(model_output, target, reduction='none')
        
        loss = loss.mean()
        
        return {
            'loss': loss,
            'cos': F.cosine_similarity(
                model_output.reshape(model_output.shape[0], -1),
                target.reshape(target.shape[0], -1),
                dim=1
            ).mean().detach(),
            'euclidean': F.pairwise_distance(
                model_output.reshape(model_output.shape[0], -1),
                target.reshape(target.shape[0], -1),
                p=2  # p=2 表示 L2 范数，即欧氏距离
            ).mean().detach(),
            'pre': model_output,
            'tgt': target,
        }
    
    def forward(
        self,
        x_0: torch.Tensor,
        proto: torch.Tensor,
        cond: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播（训练时调用）
        
        Args:
            x_0: 原始数据，shape: [batch_size, channels, seq_len]
            proto: 原型 (batch_size, channels, seq_len)
            cond: 条件，shape: [batch_size, cond_dim]
            noise: 噪声，shape: [batch_size, channels, seq_len]
        
        Returns:
            loss_dict: 损失字典，包含'loss', 'cos', 'euclidean'
        """
        b = x_0.shape[0]
        device = x_0.device
        
        # 随机采样时间步
        t = torch.randint(0, self.timesteps, (b,), device=device, dtype=torch.long)
        
        return self.loss_fn(x_0, t, proto, cond, noise)
