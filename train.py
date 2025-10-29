"""
YOLO-World训练脚本
支持命令行参数和硬编码参数两种模式

参数说明：
    --mode: 运行模式 ('cmd' 使用命令行参数, 'hardcode' 使用硬编码参数)
    --model: 模型路径或名称
    --data: 数据集配置文件路径
    --epochs: 训练轮次
    --batch: 批量大小
    --imgsz: 图像尺寸
    --device: 设备（GPU编号或'cpu'）
    --workers: 数据加载线程数
    --optimizer: 优化器类型
    --amp: 是否使用自动混合精度训练
    --cache: 是否在内存中缓存数据集
    --project: 项目名称
    --name: 实验名称
"""

import warnings
warnings.filterwarnings('ignore')
import argparse
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLO-World模型训练')
    
    # 运行模式
    parser.add_argument('--mode', type=str, default='hardcode', 
                        choices=['cmd', 'hardcode'],
                        help='运行模式: cmd(命令行参数) 或 hardcode(硬编码参数)')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='yolov8x-worldv2.pt',
                        help='模型路径或名称')
    parser.add_argument('--data', type=str, default='data.yaml',
                        help='数据集配置文件路径')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=500,
                        help='训练轮次总数')
    parser.add_argument('--batch', type=int, default=16,
                        help='批量大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='训练图像尺寸')
    parser.add_argument('--device', type=str, default='0',
                        help='训练设备 (e.g., 0 or 0,1,2,3 or cpu)')
    parser.add_argument('--workers', type=int, default=8,
                        help='数据加载工作线程数')
    parser.add_argument('--optimizer', type=str, default='SGD',
                        help='优化器 (SGD, Adam, AdamW, auto)')
    parser.add_argument('--amp', action='store_true', default=True,
                        help='自动混合精度(AMP)训练')
    parser.add_argument('--cache', action='store_true', default=False,
                        help='在内存中缓存数据集图像')
    
    # 其他训练参数
    parser.add_argument('--lr0', type=float, default=0.01,
                        help='初始学习率')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='最终学习率 (lr0 * lrf)')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD动量/Adam beta1')
    parser.add_argument('--weight_decay', type=float, default=0.0005,
                        help='权重衰减')
    parser.add_argument('--warmup_epochs', type=float, default=3.0,
                        help='预热轮次')
    parser.add_argument('--patience', type=int, default=50,
                        help='早停patience')
    
    # 输出参数
    parser.add_argument('--project', type=str, default='runs/detect',
                        help='项目目录')
    parser.add_argument('--name', type=str, default='train',
                        help='实验名称')
    parser.add_argument('--exist_ok', action='store_true',
                        help='如果项目/名称存在则覆盖')
    parser.add_argument('--save_period', type=int, default=-1,
                        help='每N个epoch保存一次checkpoint (-1表示仅保存最后)')
    parser.add_argument('--plots', action='store_true', default=True,
                        help='保存训练图表')
    parser.add_argument('--val', action='store_true', default=True,
                        help='训练期间验证')
    
    # 恢复训练
    parser.add_argument('--resume', type=str, default='',
                        help='从checkpoint恢复训练')
    parser.add_argument('--seed', type=int, default=0,
                        help='随机种子')
    
    return parser.parse_args()


def train_with_hardcode():
    """使用硬编码参数进行训练"""
    print("="*80)
    print("使用硬编码参数模式".center(80))
    print("="*80)
    
    # 硬编码参数配置
    model_path = 'yolov8x-worldv2.pt'
    data_yaml = '/home/zhz/workspace/python/yolo-world/data/military/data.yaml'
    epochs = 500
    batch_size = 16
    img_size = 640
    workers = 8
    device = 0
    optimizer = 'SGD'
    amp = True
    cache = False
    
    print(f"\n模型: {model_path}")
    print(f"数据集: {data_yaml}")
    print(f"训练轮次: {epochs}")
    print(f"批量大小: {batch_size}")
    print(f"图像尺寸: {img_size}")
    print(f"设备: {device}")
    print(f"优化器: {optimizer}")
    print(f"AMP训练: {amp}")
    print(f"缓存数据: {cache}")
    print("-"*80 + "\n")
    
    # 加载模型
    model = YOLO(model_path)
    
    # 开始训练
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        workers=workers,
        device=device,
        optimizer=optimizer,
        amp=amp,
        cache=cache
    )
    
    return results


def train_with_cmd(args):
    """使用命令行参数进行训练"""
    print("="*80)
    print("使用命令行参数模式".center(80))
    print("="*80)
    
    print(f"\n模型: {args.model}")
    print(f"数据集: {args.data}")
    print(f"训练轮次: {args.epochs}")
    print(f"批量大小: {args.batch}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"设备: {args.device}")
    print(f"优化器: {args.optimizer}")
    print(f"AMP训练: {args.amp}")
    print(f"缓存数据: {args.cache}")
    print("-"*80 + "\n")
    
    # 加载模型
    model = YOLO(args.model)
    
    # 准备训练参数
    train_params = {
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'workers': args.workers,
        'device': args.device,
        'optimizer': args.optimizer,
        'amp': args.amp,
        'cache': args.cache,
        'lr0': args.lr0,
        'lrf': args.lrf,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'patience': args.patience,
        'project': args.project,
        'name': args.name,
        'exist_ok': args.exist_ok,
        'save_period': args.save_period,
        'plots': args.plots,
        'val': args.val,
        'seed': args.seed,
    }
    
    # 如果需要恢复训练
    if args.resume:
        train_params['resume'] = args.resume
    
    # 开始训练
    results = model.train(**train_params)
    
    return results


if __name__ == '__main__':
    # 解析命令行参数
    args = parse_args()
    
    try:
        # 根据模式选择运行方式
        if args.mode == 'hardcode':
            results = train_with_hardcode()
        elif args.mode == 'cmd':
            results = train_with_cmd(args)
        else:
            raise ValueError(f"不支持的模式: {args.mode}")
        
        print("\n" + "="*80)
        print("训练完成！".center(80))
        print("="*80)
        
    except Exception as e:
        print(f"\n训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()