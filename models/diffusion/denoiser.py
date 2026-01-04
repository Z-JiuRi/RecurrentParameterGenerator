import torch
import torch.nn as nn
import torch.nn.functional as F

from models.diffusion.dit import DiT
from models.diffusion.unet import UNet

def get_denoiser(cfg):
    model_type = cfg.model.diffusion.model_type.lower()
    
    if model_type == "unet":
        # UNet 模块
        return UNet(
            base_dim=cfg.model.rpg.hidden_dim,
            layer_channels=cfg.model.diffusion.unet.layer_channels,
            init_ch=cfg.model.rpg.hidden_dim,
            final_ch=cfg.model.rpg.hidden_dim,
            cond_dim=cfg.model.rpg.cond_dim,
            proto_dim=cfg.model.rpg.hidden_dim,
            num_res_blocks=cfg.model.diffusion.unet.num_res_blocks,
            attention_resolutions=cfg.model.diffusion.unet.attention_resolutions,
            dropout=cfg.model.diffusion.unet.dropout,
            use_linear_attention=cfg.model.diffusion.unet.use_linear_attention
        )
    elif model_type == "dit":
        # DiT (Transformer) 模块
        seq_len = (
            cfg.data.ori_shape['a1'][0] * cfg.data.ori_shape['a1'][1] // cfg.data.token_size +
            cfg.data.ori_shape['b1'][0] * cfg.data.ori_shape['b1'][1] // cfg.data.token_size +
            cfg.data.ori_shape['a2'][0] * cfg.data.ori_shape['a2'][1] // cfg.data.token_size +
            cfg.data.ori_shape['b2'][0] * cfg.data.ori_shape['b2'][1] // cfg.data.token_size
        )
        return DiT(
            input_dim=cfg.model.rpg.hidden_dim,
            hidden_dim=cfg.model.rpg.hidden_dim,
            depth=cfg.model.diffusion.transformer.depth,
            num_heads=cfg.model.diffusion.transformer.heads,
            dim_feedforward=cfg.model.diffusion.transformer.dim_feedforward,
            cond_dim=cfg.model.rpg.cond_dim,
            proto_dim=cfg.model.rpg.hidden_dim,
            dropout=cfg.model.diffusion.transformer.dropout,
            use_pos_emb=cfg.model.diffusion.transformer.use_pos_emb,
            max_seq_len=seq_len
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Must be 'unet' or 'transformer'")
