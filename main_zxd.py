# main.py
import argparse
from omegaconf import OmegaConf
import yaml
from core.trainer import Trainer
from core.inferencer import Inferencer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='配置文件路径')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'inference'])
    args = parser.parse_args()
    
    # 加载配置
    cfg = OmegaConf.load(args.config)
    
    if args.mode == 'train':
        trainer = Trainer(cfg)
        trainer.run()
    
    elif args.mode == 'inference':
        inferencer = Inferencer(cfg)
        inferencer.run()
    
    else:
        raise ValueError(f"未知模式: {args.mode}")


if __name__ == "__main__":
    main()