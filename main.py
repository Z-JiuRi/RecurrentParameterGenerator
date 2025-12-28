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
    parser.add_argument('--checkpoint', type=str, help='检查点路径（推理时使用）')
    parser.add_argument('--output_dir', type=str, default='outputs', help='输出目录（推理时使用）')
    parser.add_argument('--dataid', type=str, help='要生成的dataid（推理时使用）')
    args = parser.parse_args()
    
    # 加载配置
    cfg = OmegaConf.load(args.config)
    
    # 更新推理配置
    if args.mode == 'inference':
        cfg.inference = OmegaConf.create({
            'checkpoint_path': args.checkpoint,
            'output_dir': args.output_dir,
            'dataid': args.dataid
        })
    
    if args.mode == 'train':
        trainer = Trainer(cfg)
        trainer.run()
    
    elif args.mode == 'inference':
        inferencer = Inferencer(cfg)
        
        if args.dataid:
            # 生成特定dataid
            inferencer.generate_for_dataid(
                dataid=args.dataid,
                num_samples=1,
                use_ddim=True,
                ddim_steps=50
            )
        else:
            # 运行推理器（可根据需要修改）
            inferencer.run()
    
    else:
        raise ValueError(f"未知模式: {args.mode}")


if __name__ == "__main__":
    main()