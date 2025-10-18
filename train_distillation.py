"""
知识蒸馏训练脚本
用于训练YOLO-World学生模型，通过教师模型的知识蒸馏提升精度

使用方法（推荐使用官方预训练模型）：
    # 使用官方轻量级模型作为学生
    python train_distillation.py --teacher yolov8x-worldv2.pt --student yolov8s-worldv2.pt --data data.yaml --epochs 300
    
    # 或使用自定义YAML配置
    python train_distillation.py --teacher yolov8x-worldv2.pt --student yolov8n-worldv2-student.yaml --data data.yaml --epochs 300

参数说明：
    --teacher: 教师模型路径（.pt文件，如 yolov8x-worldv2.pt）
    --student: 学生模型（支持以下几种方式）：
               - 官方预训练模型：yolov8s-worldv2.pt（推荐）
               - 官方模型名称：yolov8s-worldv2
               - 自定义YAML配置：yolov8n-worldv2-student.yaml
    --data: 数据集配置文件
    --epochs: 训练轮次
    --batch: 批量大小
    --imgsz: 图像尺寸
    --device: 设备（GPU编号或'cpu'）
    --workers: 数据加载线程数
    --alpha_feature: 特征蒸馏损失权重
    --alpha_response: 响应蒸馏损失权重
    --alpha_relation: 关系蒸馏损失权重
    --alpha_hard: 原始损失权重
    --temperature: 蒸馏温度
    --project: 项目名称
    --name: 实验名称

推荐的教师-学生模型组合：
    - 教师: YOLOv8x-worldv2, 学生: YOLOv8s-worldv2 (推荐，8倍压缩)
    - 教师: YOLOv8x-worldv2, 学生: YOLOv8m-worldv2 (中等压缩)
    - 教师: YOLOv8l-worldv2, 学生: YOLOv8s-worldv2 (适度压缩)
"""

import warnings
warnings.filterwarnings('ignore')

import argparse
from pathlib import Path
import torch

from distillation_trainer import DistillationTrainer
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLO-World知识蒸馏训练')
    
    # 必需参数
    parser.add_argument('--teacher', type=str, required=True,
                        help='教师模型路径（.pt文件）')
    parser.add_argument('--student', type=str, default='yolov8m-worldv2.pt',
                        help='学生模型')
    parser.add_argument('--data', type=str, default='data.yaml',
                        help='数据集配置文件路径')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=300,
                        help='训练轮次')
    parser.add_argument('--batch', type=int, default=16,
                        help='批量大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='训练图像尺寸')
    parser.add_argument('--device', type=str, default='2',
                        help='训练设备 (e.g., 0 or 0,1,2,3 or cpu)')
    parser.add_argument('--workers', type=int, default=8,
                        help='数据加载工作线程数')
    parser.add_argument('--optimizer', type=str, default='SGD',
                        help='优化器 (SGD, Adam, AdamW)')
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
    parser.add_argument('--amp', action='store_true', default=True,
                        help='自动混合精度训练')
    parser.add_argument('--cache', action='store_true', default=True,
                        help='在内存中缓存图像')
    
    # 蒸馏参数
    parser.add_argument('--alpha_feature', type=float, default=2.0,
                        help='特征蒸馏损失权重')
    parser.add_argument('--alpha_response', type=float, default=1.0,
                        help='响应蒸馏损失权重')
    parser.add_argument('--alpha_relation', type=float, default=0.5,
                        help='关系蒸馏损失权重')
    parser.add_argument('--alpha_hard', type=float, default=0.5,
                        help='原始损失权重（硬标签）')
    parser.add_argument('--temperature', type=float, default=3.0,
                        help='蒸馏温度')
    parser.add_argument('--use_attention', action='store_true', default=True,
                        help='在特征蒸馏中使用注意力机制')
    parser.add_argument('--progressive_distill', action='store_true', default=True,
                        help='使用渐进式蒸馏（动态调整权重）')
    
    # 输出参数
    parser.add_argument('--project', type=str, default='runs/distillation',
                        help='项目目录')
    parser.add_argument('--name', type=str, default='exp',
                        help='实验名称')
    parser.add_argument('--exist_ok', action='store_true',
                        help='如果项目/名称存在则覆盖')
    parser.add_argument('--save_period', type=int, default=-1,
                        help='每N个epoch保存一次checkpoint (-1表示仅保存最后)')
    parser.add_argument('--plots', action='store_true', default=True,
                        help='保存训练图表')
    parser.add_argument('--val', action='store_true', default=True,
                        help='训练期间验证')
    
    # 其他参数
    parser.add_argument('--resume', type=str, default='',
                        help='从checkpoint恢复训练')
    parser.add_argument('--seed', type=int, default=0,
                        help='随机种子')
    parser.add_argument('--pretrained', type=str, default='',
                        help='预训练权重路径（用于学生模型）')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 验证教师模型路径
    teacher_path = Path(args.teacher)
    if not teacher_path.exists():
        raise FileNotFoundError(f"教师模型不存在: {teacher_path}")
    
    print("=" * 80)
    print("YOLO-World 知识蒸馏训练".center(80))
    print("=" * 80)
    print(f"\n{'配置信息':^80}")
    print("-" * 80)
    print(f"教师模型: {args.teacher}")
    print(f"学生模型: {args.student}")
    
    # 检测学生模型类型
    student_type = "未知"
    if args.student.endswith('.pt'):
        student_type = "预训练权重"
    elif args.student.endswith('.yaml'):
        student_type = "YAML配置文件"
    else:
        student_type = "官方模型名称"
    print(f"学生模型类型: {student_type}")
    print(f"数据集: {args.data}")
    print(f"训练轮次: {args.epochs}")
    print(f"批量大小: {args.batch}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"设备: {args.device}")
    print("-" * 80)
    print(f"\n{'蒸馏参数':^80}")
    print("-" * 80)
    print(f"特征蒸馏权重 (α_feature): {args.alpha_feature}")
    print(f"响应蒸馏权重 (α_response): {args.alpha_response}")
    print(f"关系蒸馏权重 (α_relation): {args.alpha_relation}")
    print(f"硬标签损失权重 (α_hard): {args.alpha_hard}")
    print(f"蒸馏温度: {args.temperature}")
    print(f"使用注意力: {args.use_attention}")
    print(f"渐进式蒸馏: {args.progressive_distill}")
    print("-" * 80)
    print()
    
    # 准备训练参数
    train_args = {
        # 基本参数
        'model': args.student,
        'data': str(Path(args.data).absolute()),
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': args.device,
        'workers': args.workers,
        'optimizer': args.optimizer,
        'lr0': args.lr0,
        'lrf': args.lrf,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'patience': args.patience,
        'amp': args.amp,
        'cache': args.cache,
        
        # 蒸馏参数
        'teacher_model': str(teacher_path),
        'alpha_feature': args.alpha_feature,
        'alpha_response': args.alpha_response,
        'alpha_relation': args.alpha_relation,
        'alpha_hard': args.alpha_hard,
        'distill_temperature': args.temperature,
        'use_attention': args.use_attention,
        'progressive_distill': args.progressive_distill,
        
        # 输出参数
        'project': args.project,
        'name': args.name,
        'exist_ok': args.exist_ok,
        'save_period': args.save_period,
        'plots': args.plots,
        'val': args.val,
        'seed': args.seed,
    }
    
    # 如果指定了预训练权重
    if args.pretrained:
        train_args['pretrained'] = args.pretrained
    
    # 如果需要恢复训练
    if args.resume:
        train_args['resume'] = args.resume
    
    # 开始训练
    try:
        # 使用自定义的蒸馏训练器
        trainer = DistillationTrainer(overrides=train_args)
        trainer.train()
        
        print("\n" + "=" * 80)
        print("训练完成！".center(80))
        print("=" * 80)
        print(f"\n最佳模型保存在: {trainer.best}")
        print(f"最后模型保存在: {trainer.last}")
        
        # 打印最终指标
        if trainer.metrics:
            print(f"\n{'最终验证指标':^80}")
            print("-" * 80)
            for key, value in trainer.metrics.items():
                if isinstance(value, (int, float)):
                    print(f"{key}: {value:.4f}")
            print("-" * 80)
        
        return trainer.best
        
    except Exception as e:
        print(f"\n训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    best_model = main()
    
    if best_model:
        print(f"\n训练成功完成！")
        print(f"最佳模型: {best_model}")
    else:
        print(f"\n训练失败！")

