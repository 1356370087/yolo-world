"""
知识蒸馏训练脚本
用于训练YOLO-World学生模型，通过教师模型的知识蒸馏提升精度
专门用于纯图片数据集的知识蒸馏

参数说明：
    --teacher: 教师模型路径
    --student: 学生模型
    --data: 数据集配置文件（YAML路径）
    --epochs: 训练轮次
    ... (其他标准训练参数)
"""

import warnings
warnings.filterwarnings('ignore')

import argparse
from pathlib import Path
import torch
import os
import yaml
from urllib.parse import urlparse
import requests
from distillation_trainer import DistillationTrainer
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLO-World知识蒸馏训练')

    # 必需参数
    parser.add_argument('--teacher', type=str, required=True,
                        help='教师模型路径（.pt文件）')
    parser.add_argument('--student', type=str, default='yolov8s-worldv2.pt',
                        help='学生模型')
    parser.add_argument('--data', type=str, default='/home/zhz/workspace/python/yolo-world/data/military/data.yaml',
                        help='数据集配置文件路径（YAML文件）')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=300, help='训练轮次')
    parser.add_argument('--batch', type=int, default=16, help='批量大小')
    parser.add_argument('--imgsz', type=int, default=640, help='训练图像尺寸')
    parser.add_argument('--device', type=str, default='3', help='训练设备')
    parser.add_argument('--workers', type=int, default=8, help='数据加载工作线程数')
    parser.add_argument('--optimizer', type=str, default='SGD', help='优化器')
    parser.add_argument('--lr0', type=float, default=0.01, help='初始学习率')
    parser.add_argument('--lrf', type=float, default=0.01, help='最终学习率')
    parser.add_argument('--momentum', type=float, default=0.937, help='动量')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='权重衰减')
    parser.add_argument('--warmup_epochs', type=float, default=3.0, help='预热轮次')
    parser.add_argument('--amp', action='store_true', default=True, help='自动混合精度训练')
    parser.add_argument('--cache', action='store_true', default=False, help='在内存中缓存图像')

    # 蒸馏参数
    parser.add_argument('--alpha_feature', type=float, default=2.0, help='特征蒸馏损失权重')
    parser.add_argument('--alpha_response', type=float, default=1.0, help='响应蒸馏损失权重')
    parser.add_argument('--alpha_relation', type=float, default=0.5, help='关系蒸馏损失权重')
    parser.add_argument('--alpha_hard', type=float, default=0.5, help='原始损失权重（硬标签）')
    parser.add_argument('--temperature', type=float, default=3.0, help='蒸馏温度')
    parser.add_argument('--use_attention', action='store_true', default=True, help='在特征蒸馏中使用注意力机制')
    parser.add_argument('--progressive_distill', action='store_true', default=True, help='使用渐进式蒸馏')

    # 输出参数
    parser.add_argument('--project', type=str, default='runs/distillation', help='项目目录')
    parser.add_argument('--name', type=str, default='', help='实验名称')
    parser.add_argument('--exist_ok', action='store_true', help='覆盖')
    parser.add_argument('--save_period', type=int, default=-1, help='保存周期')
    parser.add_argument('--plots', action='store_true', default=True, help='保存图表')
    parser.add_argument('--val', action='store_true', default=True, help='是否验证')

    # 其他
    parser.add_argument('--resume', type=str, default='', help='恢复训练')
    parser.add_argument('--pretrained', type=str, default='', help='预训练权重')

    return parser.parse_args()


def download_model_from_url(url: str, local_dir: str = "/workspace/yolo-world/weights") -> str:
    """从URL下载模型文件"""
    print(f"\n正在从URL下载教师模型: {url}")
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    parsed_url = urlparse(url)
    filename = os.path.basename(parsed_url.path) or "teacher_model.pt"
    local_path = os.path.join(local_dir, filename)
    try:
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        with open(local_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk: f.write(chunk)
        print(f"\n✓ 教师模型下载完成: {local_path}")
        return local_path
    except Exception as e:
        print(f"\n✗ 教师模型下载失败: {e}")
        raise


def prepare_teacher_model_path(model_path: str) -> str:
    """准备教师模型路径"""
    if model_path.startswith(('http://', 'https://')):
        return download_model_from_url(model_path)
    return model_path




def main():
    """主函数"""
    args = parse_args()

    # 准备教师模型路径
    teacher_path = prepare_teacher_model_path(args.teacher)
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f"教师模型不存在: {teacher_path}")

    print("=" * 80)
    print("YOLO-World 知识蒸馏训练 - 纯图片数据集".center(80))
    print("=" * 80)

    # 使用标准 Image 模式，直接使用 yaml 路径字符串
    print("使用标准 Image 模式 (YAML)")
    data_cfg = str(Path(args.data).absolute())

    # 准备训练参数
    train_args = {
        'model': args.student,
        'data': data_cfg,  # 传入字典或字符串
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
        'amp': args.amp,
        'cache': args.cache,

        # 蒸馏参数
        'teacher_model': teacher_path,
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
    }

    if args.pretrained:
        train_args['pretrained'] = args.pretrained
    if args.resume:
        train_args['resume'] = args.resume

    # 开始训练
    try:
        # 使用自定义的蒸馏训练器
        trainer = DistillationTrainer(overrides=train_args)
        trainer.train()
        print(f"\n训练完成! 最佳模型: {trainer.best}")
        return trainer.best

    except Exception as e:
        print(f"\n训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    main()