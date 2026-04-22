"""
YOLO-World模型精度评估脚本
支持命令行参数和硬编码参数两种模式
支持从HTTP URL或MinIO下载模型权重

参数说明：
    --mode: 运行模式 ('cmd' 使用命令行参数, 'hardcode' 使用硬编码参数)
    --model: 模型路径（支持本地路径、HTTP URL、MinIO路径）
    --data: 数据集配置文件路径
    --batch: 批量大小
    --imgsz: 图像尺寸
    --device: 设备（GPU编号或'CPU'）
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
import os
import tempfile
import yaml
from pathlib import Path
from urllib.parse import urlparse
import requests
import json
import csv


def download_model_from_url(url: str, local_dir: str = "/workspace/yolo-world/weights") -> str:
    """
    从URL下载模型文件
    
    Args:
        url: 模型文件的URL
        local_dir: 本地保存目录
        
    Returns:
        下载后的本地文件路径
    """
    print(f"\n正在从URL下载模型: {url}")
    
    # 确保目标目录存在
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    
    # 从URL提取文件名
    parsed_url = urlparse(url)
    filename = os.path.basename(parsed_url.path)
    if not filename:
        filename = "model.pt"
    
    local_path = os.path.join(local_dir, filename)
    
    try:
        # 下载文件（支持大文件流式下载）
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(local_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r  下载进度: {percent:.1f}% ({downloaded}/{total_size} bytes)", end='')
        
        print(f"\n✓ 模型下载完成: {local_path}")
        return local_path
        
    except Exception as e:
        print(f"\n✗ 模型下载失败: {e}")
        raise


def download_model_from_minio(object_name: str, local_dir: str = "/workspace/yolo-world/weights") -> str:
    """
    从MinIO下载模型文件
    
    Args:
        object_name: MinIO中的对象路径
        local_dir: 本地保存目录
        
    Returns:
        下载后的本地文件路径
    """
    print(f"\n正在从MinIO下载模型: {object_name}")
    
    try:
        from minio_utils import MinIOManager
        
        # 初始化MinIO管理器
        manager = MinIOManager()
        
        # 确保目标目录存在
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        
        # 提取文件名
        filename = os.path.basename(object_name)
        local_path = os.path.join(local_dir, filename)
        
        # 下载模型
        if manager.download_file(object_name, local_path):
            print(f"✓ 模型下载完成: {local_path}")
            return local_path
        else:
            raise Exception(f"从MinIO下载模型失败: {object_name}")
            
    except Exception as e:
        print(f"\n✗ 从MinIO下载模型失败: {e}")
        raise


def prepare_model_path(model_path: str) -> str:
    """
    准备模型路径（如果是URL或MinIO路径，则下载）
    
    Args:
        model_path: 模型路径（可以是本地路径、HTTP URL或MinIO路径）
        
    Returns:
        本地模型文件路径
    """
    # 检查是否是HTTP/HTTPS URL
    if model_path.startswith('http://') or model_path.startswith('https://'):
        return download_model_from_url(model_path)
    
    # 检查是否是MinIO路径（通过环境变量判断）
    # 如果路径不存在且配置了MinIO，尝试从MinIO下载
    if not os.path.exists(model_path):
        # 检查是否配置了MinIO
        if os.getenv('MINIO_ENDPOINT') and os.getenv('MINIO_ACCESS_KEY'):
            print(f"本地模型文件不存在: {model_path}")
            print("检测到MinIO配置，尝试从MinIO下载...")
            
            # 假设model_path是MinIO中的对象名
            try:
                return download_model_from_minio(model_path)
            except Exception as e:
                print(f"从MinIO下载失败: {e}")
                print(f"将使用原始路径: {model_path}")
    
    # 本地路径或预训练模型名称（如 yolov8n.pt）
    return model_path


def load_class_names(data_yaml_path: str) -> dict:
    """
    从data.yaml文件中加载类别名称
    
    Args:
        data_yaml_path: data.yaml文件路径
        
    Returns:
        类别名称字典 {class_id: class_name}
    """
    try:
        if not os.path.exists(data_yaml_path):
            print(f"⚠ data.yaml文件不存在: {data_yaml_path}")
            return {}
        
        with open(data_yaml_path, 'r', encoding='utf-8') as f:
            data_config = yaml.safe_load(f)
        
        # 从data.yaml中提取类别名称
        # 通常有两种格式：
        # 1. names: ['class1', 'class2', ...] - 列表格式，索引即为类别ID
        # 2. names: {0: 'class1', 1: 'class2', ...} - 字典格式
        
        if 'names' not in data_config:
            print("⚠ data.yaml中未找到'names'字段")
            return {}
        
        names = data_config['names']
        
        # 如果是列表，转换为字典 {index: name}
        if isinstance(names, list):
            class_names = {i: name for i, name in enumerate(names)}
        # 如果已经是字典，确保键是整数
        elif isinstance(names, dict):
            class_names = {int(k): v for k, v in names.items()}
        else:
            print(f"⚠ data.yaml中的'names'格式不支持: {type(names)}")
            return {}
        
        print(f"✓ 成功加载 {len(class_names)} 个类别名称")
        return class_names
        
    except Exception as e:
        print(f"⚠ 加载类别名称失败: {e}")
        return {}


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


def save_metrics_output(metrics, class_names=None, save_dir=None):
    """
    将精度评估结果保存为CSV文件，并输出JSON摘要行供Java端解析
    
    Args:
        metrics: YOLO验证结果metrics对象
        class_names: 类别名称字典 {class_id: class_name}
        save_dir: CSV保存目录（默认为验证结果目录）
    """
    result_data = {
        "classCount": 0,
        "average": {
            "mapAt50": None,
            "mapAt50_95": None,
            "precision": None,
            "recall": None
        },
        "perClassResults": []
    }
    
    if not hasattr(metrics, 'box'):
        print("\n注意: 未能获取详细的精度指标")
        # 即使没有指标，也输出JSON标记行
        json_line = json.dumps(result_data, ensure_ascii=False)
        print(f"<<<GETMAP_RESULT>>>" + json_line + "<<<END>>>")
        return
    
    box_metrics = metrics.box
    
    # 填充平均指标
    result_data["classCount"] = int(box_metrics.nc)
    result_data["average"]["mapAt50"] = round(float(box_metrics.map50), 4)
    result_data["average"]["mapAt50_95"] = round(float(box_metrics.map), 4)
    result_data["average"]["precision"] = round(float(box_metrics.mp), 4)
    result_data["average"]["recall"] = round(float(box_metrics.mr), 4)
    
    # 填充各类别指标
    if hasattr(box_metrics, 'ap_class_index') and len(box_metrics.ap_class_index) > 0:
        for idx, class_id in enumerate(box_metrics.ap_class_index):
            map50 = float(box_metrics.ap50[idx]) if hasattr(box_metrics, 'ap50') and idx < len(box_metrics.ap50) else 0.0
            map_val = float(box_metrics.ap[idx]) if hasattr(box_metrics, 'ap') and idx < len(box_metrics.ap) else 0.0
            precision = float(box_metrics.p[idx]) if hasattr(box_metrics, 'p') and idx < len(box_metrics.p) else 0.0
            recall = float(box_metrics.r[idx]) if hasattr(box_metrics, 'r') and idx < len(box_metrics.r) else 0.0
            
            class_id_int = int(class_id)
            class_name = class_names.get(class_id_int, f"class_{class_id_int}") if class_names else f"class_{class_id_int}"
            
            result_data["perClassResults"].append({
                "classId": class_id_int,
                "className": class_name,
                "mapAt50": round(map50, 4),
                "mapAt50_95": round(map_val, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4)
            })
    
    # 保存CSV文件
    if save_dir is None:
        save_dir = os.path.join("runs", "detect", "val", "exp")
    csv_path = os.path.join(save_dir, "result.csv")
    try:
        os.makedirs(save_dir, exist_ok=True)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["classId", "className", "mapAt50", "mapAt50_95", "precision", "recall"])
            for cls in result_data["perClassResults"]:
                writer.writerow([cls["classId"], cls["className"], cls["mapAt50"], cls["mapAt50_95"], cls["precision"], cls["recall"]])
            writer.writerow(["", "all", result_data["average"]["mapAt50"], result_data["average"]["mapAt50_95"], result_data["average"]["precision"], result_data["average"]["recall"]])
        print(f"\n✓ CSV结果已保存: {csv_path}")
        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                csv_text = f.read().strip()
            if csv_text:
                print("<<<GETMAP_RESULT_CSV_START>>>")
                print(csv_text)
                print("<<<GETMAP_RESULT_CSV_END>>>")
        except Exception as read_err:
            print(f"\n⚠ CSV读取失败: {read_err}")
    except Exception as e:
        print(f"\n⚠ CSV保存失败: {e}")
    
    # 输出JSON摘要行（供Java端解析，使用明确标记便于提取）
    json_line = json.dumps(result_data, ensure_ascii=False)
    print(f"<<<GETMAP_RESULT>>>" + json_line + "<<<END>>>")


def print_metrics(metrics, class_names=None):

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
            print("-"*100)
            
            # 根据是否有类别名称调整表头
            if class_names:
                print(f"{'类别ID':<10} {'类别名称':<20} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12}")
            else:
                print(f"{'类别ID':<10} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12}")
            
            print("-"*100)
            
            for idx, class_id in enumerate(box_metrics.ap_class_index):
                map50 = box_metrics.ap50[idx] if hasattr(box_metrics, 'ap50') and idx < len(box_metrics.ap50) else 0
                map_val = box_metrics.ap[idx] if hasattr(box_metrics, 'ap') and idx < len(box_metrics.ap) else 0
                precision = box_metrics.p[idx] if hasattr(box_metrics, 'p') and idx < len(box_metrics.p) else 0
                recall = box_metrics.r[idx] if hasattr(box_metrics, 'r') and idx < len(box_metrics.r) else 0
                
                class_id_int = int(class_id)
                
                # 根据是否有类别名称调整输出格式
                if class_names and class_id_int in class_names:
                    class_name = class_names[class_id_int]
                    print(f"{class_id_int:<10} {class_name:<20} {map50:<12.4f} {map_val:<15.4f} {precision:<12.4f} {recall:<12.4f}")
                else:
                    if class_names:
                        # 有类别名称字典但找不到该ID的名称
                        print(f"{class_id_int:<10} {'Unknown':<20} {map50:<12.4f} {map_val:<15.4f} {precision:<12.4f} {recall:<12.4f}")
                    else:
                        # 没有类别名称字典
                        print(f"{class_id_int:<10} {map50:<12.4f} {map_val:<15.4f} {precision:<12.4f} {recall:<12.4f}")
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
    model_path = "/home/zhz/workspace/python/yolo-world/runs/my-light-text-merge_20251216_103840/distillation_text/train/weights/best.pt"
    data_yaml = "/home/zhz/workspace/python/yolo-world/data/my-light-text-merge/data.yaml"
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
    
    # 加载类别名称
    print("\n正在加载类别信息...")
    class_names = load_class_names(data_yaml)
    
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
    
    # 打印指标（包含类别名称）
    print_metrics(metrics, class_names)
    
    # 保存CSV和输出JSON摘要（供Java端解析）
    save_metrics_output(metrics, class_names)
    
    return metrics


def val_with_cmd(args):
    """使用命令行参数进行模型精度检测"""
    print("="*80)
    print("使用命令行参数模式".center(80))
    print("="*80)
    print("开始模型精度评估 (Model Validation)")
    print("="*80)
    
    # 准备模型路径（支持URL和MinIO下载）
    print(f"\n原始模型路径: {args.model}")
    model_path = prepare_model_path(args.model)
    
    # 验证模型路径
    if not os.path.exists(model_path):
        # 如果是预训练模型名称（如 yolov8n.pt），YOLO会自动下载
        if not model_path.endswith('.pt'):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    print(f"\n实际模型路径: {model_path}")
    print(f"数据配置: {args.data}")
    print(f"批量大小: {args.batch}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"设备编号: {args.device}")
    print(f"工作线程: {args.workers}")
    print(f"数据分割: {args.split}")
    print(f"置信度阈值: {args.conf}")
    print(f"IoU阈值: {args.iou}")
    print("\n" + "-"*80)
    
    # 加载类别名称
    print("\n正在加载类别信息...")
    class_names = load_class_names(args.data)
    
    # 加载模型
    print("\n正在加载模型...")
    model = YOLO(model_path)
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
    
    # 打印指标（包含类别名称）
    print_metrics(metrics, class_names)
    
    # 保存CSV和输出JSON摘要（供Java端解析）
    save_dir = os.path.join(args.project, args.name) if hasattr(args, 'project') else None
    save_metrics_output(metrics, class_names, save_dir=save_dir)
    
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

