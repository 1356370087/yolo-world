"""
知识蒸馏训练脚本 - 图片-图片文本描述数据集专用版本
用于训练YOLO-World学生模型，通过教师模型的知识蒸馏提升精度
专门针对text_image数据集格式进行优化

参数说明：
    --teacher: 教师模型路径
    --student: 学生模型
    --data: 数据集配置文件（YAML路径，会自动查找同目录下的JSON文件）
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
from distillation_text.distillation_trainer_text import DistillationTrainerText
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLO-World知识蒸馏训练 - Text-Image数据集专用')

    # 必需参数
    parser.add_argument('--teacher', type=str, required=True,
                        help='教师模型路径（.pt文件）')
    parser.add_argument('--student', type=str, default='yolov8s-worldv2.pt',
                        help='学生模型')
    parser.add_argument('--data', type=str, required=True,
                        help='数据集配置文件路径（YAML文件，会自动查找同目录下的JSON文件）')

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
    # 【多物体场景优化】提高特征层对齐权重，帮助学生更好地区分不同物体的纹理特征
    parser.add_argument('--alpha_feature', type=float, default=4.0, help='特征蒸馏损失权重（多物体场景建议4.0）')
    # 【多物体场景优化】降低输出头权重，避免噪音干扰
    parser.add_argument('--alpha_response', type=float, default=1.0, help='响应蒸馏损失权重（多物体场景建议1.0）')
    parser.add_argument("--alpha_attention", type=float, default=1.0, help='注意力蒸馏权重')
    parser.add_argument('--alpha_relation', type=float, default=0.0, help='关系蒸馏权重（默认关闭）')
    parser.add_argument('--alpha_hard', type=float, default=1.0, help='原始损失权重')
    parser.add_argument('--temperature', type=float, default=4.0, help='蒸馏温度')
    parser.add_argument('--use_attention', action='store_true', default=True, help='在特征蒸馏中使用注意力机制')
    parser.add_argument('--progressive_distill', action='store_true', default=True, help='使用渐进式蒸馏')
    parser.add_argument('--teacher_conf_thres', type=float, default=0.25,
                        help='教师预测置信度阈值，过滤掉教师不确定的监督信号')
    
    # Text-Image专用参数
    # 【多物体场景优化】设为0，因为学生和教师用的都是同一个CLIP，没必要蒸馏文本嵌入
    parser.add_argument('--text_embedding_weight', type=float, default=0.0, help='文本嵌入蒸馏损失权重（多物体场景建议0.0）')
    parser.add_argument('--adaptive_weight_schedule', action='store_true', default=True, 
                        help='使用自适应权重调度（针对text_image数据集）')

    # 输出参数
    parser.add_argument('--project', type=str, default='runs/distillation_text', help='项目目录')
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


def build_text_image_data_config(yaml_path_str):
    """
    为 text_image 模式构建包含 grounding_data 的数据字典。
    逻辑：
    1. 读取 YAML 文件获取基础路径。
    2. 自动在 YAML 同级目录下寻找 .json 文件。
    3. 构造 WorldTrainerFromScratch 需要的字典结构。
    """
    yaml_path = Path(yaml_path_str).absolute()
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML文件未找到: {yaml_path}")

    data_root = yaml_path.parent

    # 1. 查找JSON文件 (用于 Grounding)
    # 假设 JSON 文件位于 YAML 同级目录或数据根目录
    json_files = list(data_root.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"在 {data_root} 中未找到JSON文件，text_image 模式需要 json 文件。")

    # 默认使用找到的第一个JSON文件
    json_file = json_files[0]
    print(f"自动检测到Grounding JSON文件: {json_file}")

    # 2. 读取yaml以获取 train 目录名称和类别信息
    with open(yaml_path, 'r', encoding='utf-8') as f:
        yaml_content = yaml.safe_load(f)

    train_dir_name = yaml_content.get('train', 'train')

    # 3. 构建训练图片路径
    # 尝试两种常见结构：/dataset/train/images 或 /dataset/train
    base_path = Path(yaml_content.get('path', str(data_root)))
    # 如果 path 是绝对路径，则忽略 data_root
    if not base_path.is_absolute():
        base_path = data_root / base_path

    train_path_candidate_1 = base_path / train_dir_name / 'images'
    train_path_candidate_2 = base_path / train_dir_name

    if train_path_candidate_1.exists():
        train_img_path = str(train_path_candidate_1)
    else:
        train_img_path = str(train_path_candidate_2)

    print(f"Grounding 图片路径设为: {train_img_path}")

    # 4. 构建数据字典 (参考 Ultralytics 官方示例结构)
    # WorldTrainerFromScratch 会识别这种嵌套结构
    data_config = dict(
        train=dict(
            yolo_data=[str(yaml_path)],
            grounding_data=[
                dict(
                    img_path=train_img_path,
                    json_file=str(json_file),
                ),
            ],
        ),
        val=dict(
            yolo_data=[str(yaml_path)]
        ),
    )

    # 传递 names 和 nc，防止 Trainer 找不到
    if 'names' in yaml_content:
        data_config['names'] = yaml_content['names']
    if 'nc' in yaml_content:
        data_config['nc'] = yaml_content['nc']

    return data_config


def main():
    """主函数"""
    args = parse_args()

    # 准备教师模型路径
    teacher_path = prepare_teacher_model_path(args.teacher)
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f"教师模型不存在: {teacher_path}")

    print("=" * 80)
    print("YOLO-World 知识蒸馏训练 - Text-Image数据集专用".center(80))
    print("=" * 80)

    # 构建 text_image 数据配置
    print("正在构建 Text-Image 混合数据配置...")
    try:
        # 构建字典格式的 data 配置
        data_cfg = build_text_image_data_config(args.data)
    except Exception as e:
        print(f"错误: 构建 text_image 数据配置失败: {e}")
        return None

    # 准备训练参数
    train_args = {
        'model': args.student,
        'data': data_cfg,  # 传入字典格式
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
        'alpha_attention': args.alpha_attention,
        'alpha_relation': args.alpha_relation,
        'alpha_hard': args.alpha_hard,
        'distill_temperature': args.temperature,
        'use_attention': args.use_attention,
        'progressive_distill': args.progressive_distill,
        'teacher_conf_thres': getattr(args, 'teacher_conf_thres', None),
        
        # Text-Image专用参数
        'text_embedding_weight': args.text_embedding_weight,
        'adaptive_weight_schedule': args.adaptive_weight_schedule,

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
        trainer = DistillationTrainerText(overrides=train_args)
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

