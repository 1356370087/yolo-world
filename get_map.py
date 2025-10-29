"""
YOLO-World模型精度评估脚本
支持命令行参数和硬编码参数两种模式

参数说明：
    --mode: 运行模式 ('cmd' 使用命令行参数, 'hardcode' 使用硬编码参数)
    --model: 模型路径
    --data: 数据集配置文件路径
    --batch: 批量大小
    --imgsz: 图像尺寸
    --device: 设备（GPU编号或'cpu'）
    --workers: 数据加载线程数
    --split: 数据集分割 (train, val, test)
    --save_json: 是否保存COCO格式的JSON结果
    --save_hybrid: 是否保存混合标签
    --conf: 置信度阈值
    --iou: NMS IoU阈值
"""

from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')
import argparse
from pathlib import Path


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLO-World模型精度评估')
    
    # 运行模式
    parser.add_argument('--mode', type=str, default='hardcode',
                        choices=['cmd', 'hardcode'],
                        help='运行模式: cmd(命令行参数) 或 hardcode(硬编码参数)')
    
    # 基本参数
    parser.add_argument('--model', type=str, 
                        default='runs/detect/train/weights/best.pt',
                        help='模型路径')
    parser.add_argument('--data', type=str, default='data.yaml',
                        help='数据集配置文件路径')
    parser.add_argument('--batch', type=int, default=16,
                        help='批量大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='图像尺寸')
    parser.add_argument('--device', type=str, default='0',
                        help='评估设备 (e.g., 0 or 0,1,2,3 or cpu)')
    parser.add_argument('--workers', type=int, default=8,
                        help='数据加载工作线程数')
    
    # 评估参数
    parser.add_argument('--split', type=str, default='val',
                        choices=['train', 'val', 'test'],
                        help='数据集分割')
    parser.add_argument('--save_json', action='store_true',
                        help='保存COCO格式的JSON结果文件')
    parser.add_argument('--save_hybrid', action='store_true',
                        help='保存混合标签 (labels + additional predictions)')
    parser.add_argument('--conf', type=float, default=0.001,
                        help='目标置信度阈值')
    parser.add_argument('--iou', type=float, default=0.6,
                        help='NMS IoU阈值')
    parser.add_argument('--max_det', type=int, default=300,
                        help='每张图像最大检测数')
    parser.add_argument('--half', action='store_true',
                        help='使用FP16半精度推理')
    
    # 输出参数
    parser.add_argument('--project', type=str, default='runs/detect/val',
                        help='项目目录')
    parser.add_argument('--name', type=str, default='exp',
                        help='实验名称')
    parser.add_argument('--exist_ok', action='store_true',
                        help='如果项目/名称存在则覆盖')
    parser.add_argument('--plots', action='store_true', default=True,
                        help='保存验证图表')
    parser.add_argument('--save_txt', action='store_true',
                        help='保存结果为.txt文件')
    parser.add_argument('--save_conf', action='store_true',
                        help='在保存的txt标签中包含置信度')
    
    return parser.parse_args()


def print_metrics(metrics):
    """打印评估指标"""
    # 输出精度总结
    print("\n" + "="*80)
    print("精度评估结果总结 (Validation Results Summary)")
    print("="*80)
    
    # 获取关键指标
    if hasattr(metrics, 'box'):
        box_metrics = metrics.box
        print(f"\n类别数量: {box_metrics.nc}")
        print(f"\n所有类别平均精度 (All Classes Average):")
        print(f"  mAP@0.5      = {box_metrics.map50:.4f}")
        print(f"  mAP@0.5:0.95 = {box_metrics.map:.4f}")
        print(f"  Precision    = {box_metrics.mp:.4f}")
        print(f"  Recall       = {box_metrics.mr:.4f}")
        
        # 按类别显示
        if hasattr(box_metrics, 'ap_class_index') and len(box_metrics.ap_class_index) > 0:
            print(f"\n各类别精度 (Per-Class Results):")
            print("-"*80)
            print(f"{'类别ID':<10} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12}")
            print("-"*80)
            
            for idx, class_id in enumerate(box_metrics.ap_class_index):
                map50 = box_metrics.ap50[idx] if hasattr(box_metrics, 'ap50') and idx < len(box_metrics.ap50) else 0
                map_val = box_metrics.ap[idx] if hasattr(box_metrics, 'ap') and idx < len(box_metrics.ap) else 0
                precision = box_metrics.p[idx] if hasattr(box_metrics, 'p') and idx < len(box_metrics.p) else 0
                recall = box_metrics.r[idx] if hasattr(box_metrics, 'r') and idx < len(box_metrics.r) else 0
                
                print(f"{int(class_id):<10} {map50:<12.4f} {map_val:<15.4f} {precision:<12.4f} {recall:<12.4f}")
    else:
        print("\n注意: 未能获取详细的精度指标")
    
    print("\n" + "="*80)
    print("精度评估完成!")
    print("="*80 + "\n")


def val_with_hardcode():
    """使用硬编码参数进行模型精度检测"""
    print("="*80)
    print("使用硬编码参数模式".center(80))
    print("="*80)
    print("开始模型精度评估 (Model Validation)")
    print("="*80)
    
    # 硬编码参数配置
    model_path = "/home/zhz/workspace/python/yolo-world/runs/detect/train/weights/best.pt"
    data_yaml = "/home/zhz/workspace/python/yolo-world/data/military/data.yaml"
    batch_size = 16
    img_size = 640
    device = 1
    workers = 8
    
    print(f"\n模型路径: {model_path}")
    print(f"数据配置: {data_yaml}")
    print(f"批量大小: {batch_size}")
    print(f"图像尺寸: {img_size}")
    print(f"设备编号: {device}")
    print(f"工作线程: {workers}")
    print("\n" + "-"*80)
    
    # 加载模型
    print("\n正在加载模型...")
    model = YOLO(model_path)
    print("模型加载完成!")
    
    # 进行验证
    print("\n开始验证集评估...\n")
    metrics = model.val(
        data=data_yaml, 
        batch=batch_size, 
        imgsz=img_size, 
        device=device, 
        workers=workers
    )
    
    # 打印指标
    print_metrics(metrics)
    
    return metrics


def val_with_cmd(args):
    """使用命令行参数进行模型精度检测"""
    print("="*80)
    print("使用命令行参数模式".center(80))
    print("="*80)
    print("开始模型精度评估 (Model Validation)")
    print("="*80)
    
    # 验证模型路径
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    print(f"\n模型路径: {args.model}")
    print(f"数据配置: {args.data}")
    print(f"批量大小: {args.batch}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"设备编号: {args.device}")
    print(f"工作线程: {args.workers}")
    print(f"数据分割: {args.split}")
    print(f"置信度阈值: {args.conf}")
    print(f"IoU阈值: {args.iou}")
    print("\n" + "-"*80)
    
    # 加载模型
    print("\n正在加载模型...")
    model = YOLO(args.model)
    print("模型加载完成!")
    
    # 准备验证参数
    val_params = {
        'data': args.data,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': args.device,
        'workers': args.workers,
        'split': args.split,
        'save_json': args.save_json,
        'save_hybrid': args.save_hybrid,
        'conf': args.conf,
        'iou': args.iou,
        'max_det': args.max_det,
        'half': args.half,
        'project': args.project,
        'name': args.name,
        'exist_ok': args.exist_ok,
        'plots': args.plots,
        'save_txt': args.save_txt,
        'save_conf': args.save_conf,
    }
    
    # 进行验证
    print("\n开始验证集评估...\n")
    metrics = model.val(**val_params)
    
    # 打印指标
    print_metrics(metrics)
    
    return metrics


if __name__ == "__main__":
    # 解析命令行参数
    args = parse_args()
    
    try:
        # 根据模式选择运行方式
        if args.mode == 'hardcode':
            metrics = val_with_hardcode()
        elif args.mode == 'cmd':
            metrics = val_with_cmd(args)
        else:
            raise ValueError(f"不支持的模式: {args.mode}")
            
    except Exception as e:
        print(f"\n评估过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

