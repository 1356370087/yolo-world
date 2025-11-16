"""
YOLO-World预测脚本
支持图片和视频预测，支持从MinIO下载输入文件并上传预测结果

参数说明：
    --mode: 运行模式 ('cmd' 使用命令行参数, 'hardcode' 使用硬编码参数)
    --type: 预测类型 ('image' 或 'video')
    --model: 模型路径
    --source: 输入文件路径（图片文件夹或视频文件）
    --output: 输出文件夹路径
    --imgsz: 推理图像尺寸
    --conf: 置信度阈值
    --iou: NMS IoU阈值
    --device: 设备（GPU编号或'cpu'）
    --save_txt: 是否保存txt格式的标签
    --save_conf: 是否在txt中保存置信度
    
    MinIO相关参数：
    --use_minio: 是否使用MinIO
    --minio_source: MinIO中的源文件路径（支持目录或单个文件）
    --minio_output_prefix: MinIO中上传结果的前缀路径
"""

import warnings
warnings.filterwarnings('ignore')
import argparse
import os
import sys
import time
import torch
import cv2
import zipfile
import tempfile
import shutil
import requests
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from ultralytics import YOLOWorld, YOLO
from typing import Optional
from urllib.parse import urlparse


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLO-World预测脚本 (图片/视频)')
    
    # 运行模式
    parser.add_argument('--mode', type=str, default='hardcode',
                        choices=['cmd', 'hardcode'],
                        help='运行模式: cmd(命令行参数) 或 hardcode(硬编码参数)')
    
    # 预测类型
    parser.add_argument('--type', type=str, default='image',
                        choices=['image', 'video'],
                        help='预测类型: image(图片) 或 video(视频)')
    
    # 基本参数
    parser.add_argument('--model', type=str, 
                        default='yolov8x-worldv2.pt',
                        help='模型路径')
    parser.add_argument('--source', type=str,
                        default='',
                        help='输入路径（图片文件夹或视频文件）')
    parser.add_argument('--output', type=str,
                        default='runs/predict',
                        help='输出文件夹路径')
    
    # 推理参数
    parser.add_argument('--imgsz', type=int, default=640,
                        help='推理图像尺寸')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.6,
                        help='NMS IoU阈值')
    parser.add_argument('--device', type=str, default='0',
                        help='设备 (e.g., 0 or 0,1,2,3 or cpu)')
    parser.add_argument('--half', action='store_true',
                        help='使用FP16半精度推理')
    parser.add_argument('--max_det', type=int, default=300,
                        help='每张图像最大检测数')
    
    # 输出参数
    parser.add_argument('--save_txt', action='store_true',
                        help='保存结果为txt文件')
    parser.add_argument('--save_conf', action='store_true',
                        help='在txt中保存置信度')
    parser.add_argument('--save_crop', action='store_true',
                        help='保存裁剪的预测框')
    
    # 视频特定参数
    parser.add_argument('--vid_stride', type=int, default=1,
                        help='视频帧跳帧数（1表示处理所有帧）')
    parser.add_argument('--show_fps', action='store_true', default=True,
                        help='在视频上显示FPS')
    
    # MinIO参数
    parser.add_argument('--use_minio', action='store_true',
                        help='是否使用MinIO（已弃用，会自动检测MinIO环境变量）')
    parser.add_argument('--minio_source', type=str, default='',
                        help='MinIO中的源文件路径（指定此参数会自动启用MinIO）')
    parser.add_argument('--minio_output_prefix', type=str, default='',
                        help='MinIO中上传结果的前缀路径')
    parser.add_argument('--local_cache_dir', type=str, default='/workspace/yolo-world/cache',
                        help='MinIO文件的本地缓存目录')
    
    return parser.parse_args()


def is_minio_enabled() -> bool:
    """
    检查MinIO是否可用
    
    Returns:
        如果MinIO环境变量已配置则返回True
    """
    return all([
        os.getenv('MINIO_ENDPOINT'),
        os.getenv('MINIO_ACCESS_KEY'),
        os.getenv('MINIO_SECRET_KEY'),
        os.getenv('MINIO_BUCKET')
    ])


def download_from_url(url: str, local_cache_dir: str) -> str:
    """
    从HTTP URL下载文件
    
    Args:
        url: 文件URL
        local_cache_dir: 本地缓存目录
        
    Returns:
        本地文件路径
    """
    print(f"\n正在从URL下载: {url}")
    
    Path(local_cache_dir).mkdir(parents=True, exist_ok=True)
    
    # 提取文件名
    parsed_url = urlparse(url)
    filename = os.path.basename(parsed_url.path)
    if not filename:
        filename = "download.zip"
    
    local_path = os.path.join(local_cache_dir, filename)
    
    try:
        # 下载文件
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
        
        print(f"\n✓ 文件下载完成: {local_path}")
        return local_path
        
    except Exception as e:
        print(f"\n✗ URL下载失败: {e}")
        raise


def prepare_model_path(model_path: str, local_cache_dir: str) -> str:
    """
    准备模型路径，支持HTTP URL和本地路径
    
    Args:
        model_path: 模型路径（可以是HTTP URL或本地路径）
        local_cache_dir: 本地缓存目录
        
    Returns:
        本地模型文件路径
    """
    # 检查是否是HTTP URL
    if model_path.startswith('http://') or model_path.startswith('https://'):
        print(f"\n检测到HTTP URL模型: {model_path}")
        
        # 下载模型文件
        local_model = download_from_url(model_path, local_cache_dir)
        print(f"✓ 模型下载完成: {local_model}")
        return local_model
    else:
        # 本地路径
        if not os.path.exists(model_path):
            raise ValueError(f"模型文件不存在: {model_path}")
        print(f"✓ 使用本地模型: {model_path}")
        return model_path


def extract_zip_file(zip_path: str, extract_dir: str) -> str:
    """
    解压zip文件并返回包含图片的目录
    
    Args:
        zip_path: zip文件路径
        extract_dir: 解压目录
        
    Returns:
        包含图片的目录路径
    """
    print(f"\n正在解压: {zip_path}")
    
    try:
        # 创建临时解压目录
        temp_extract_dir = tempfile.mkdtemp()
        
        # 解压文件
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            file_list = zip_ref.namelist()
            print(f"压缩包包含 {len(file_list)} 个文件/目录")
            zip_ref.extractall(temp_extract_dir)
        
        print(f"✓ 解压完成")
        
        # 查找包含图片的目录
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')
        image_dir = None
        
        # 首先查找是否有直接的图片文件
        for root, dirs, files in os.walk(temp_extract_dir):
            image_files = [f for f in files if f.lower().endswith(image_extensions)]
            if image_files:
                image_dir = root
                break
        
        if not image_dir:
            raise Exception(f"压缩包中未找到图片文件")
        
        print(f"✓ 找到图片目录: {image_dir}")
        
        # 将图片复制到最终目录
        final_dir = os.path.join(extract_dir, "images")
        Path(final_dir).mkdir(parents=True, exist_ok=True)
        
        image_count = 0
        for file in os.listdir(image_dir):
            if file.lower().endswith(image_extensions):
                src = os.path.join(image_dir, file)
                dst = os.path.join(final_dir, file)
                shutil.copy2(src, dst)
                image_count += 1
        
        print(f"✓ 复制 {image_count} 个图片文件到: {final_dir}")
        
        # 清理临时解压目录
        shutil.rmtree(temp_extract_dir)
        print(f"✓ 已清理临时文件")
        
        return final_dir
        
    except Exception as e:
        print(f"\n✗ 解压失败: {e}")
        raise


def download_from_minio(minio_path: str, local_cache_dir: str, predict_type: str) -> str:
    """
    从MinIO或HTTP URL下载文件
    
    支持以下格式：
    1. HTTP/HTTPS URL: http://host:port/bucket/path/file.zip
    2. MinIO对象路径: path/to/file.zip
    
    Args:
        minio_path: MinIO路径或HTTP URL
        local_cache_dir: 本地缓存目录
        predict_type: 预测类型 ('image' 或 'video')
        
    Returns:
        本地文件路径
    """
    print("="*80)
    print("下载输入文件".center(80))
    print("="*80)
    
    try:
        # 检查是否是HTTP URL
        if minio_path.startswith('http://') or minio_path.startswith('https://'):
            print(f"\n检测到HTTP URL: {minio_path}")
            
            # 下载文件
            local_file = download_from_url(minio_path, local_cache_dir)
            
            # 如果是zip文件，解压
            if local_file.lower().endswith('.zip'):
                print(f"\n检测到zip压缩包，开始解压...")
                return extract_zip_file(local_file, local_cache_dir)
            else:
                # 单个文件
                if predict_type == 'video':
                    print(f"✓ 视频文件下载完成: {local_file}")
                    return local_file
                else:
                    # 图片文件
                    final_dir = os.path.join(local_cache_dir, "images")
                    Path(final_dir).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local_file, final_dir)
                    return final_dir
        
        else:
            # MinIO对象路径
            print(f"\n检测到MinIO路径: {minio_path}")
            from minio_utils import MinIOManager
            
            # 初始化MinIO管理器
            manager = MinIOManager()
            
            # 创建本地缓存目录
            Path(local_cache_dir).mkdir(parents=True, exist_ok=True)
            
            if predict_type == 'video':
                # 视频文件：直接下载单个文件
                filename = os.path.basename(minio_path)
                local_path = os.path.join(local_cache_dir, filename)
                
                print(f"\n下载视频文件: {minio_path}")
                if manager.download_file(minio_path, local_path):
                    print(f"✓ 视频下载完成: {local_path}")
                    return local_path
                else:
                    raise Exception(f"视频下载失败: {minio_path}")
                    
            else:  # image
                # 图片：可能是目录或单个文件
                local_dir = os.path.join(local_cache_dir, "images")
                Path(local_dir).mkdir(parents=True, exist_ok=True)
                
                print(f"\n下载图片目录: {minio_path}")
                
                # 列出MinIO中的所有文件
                objects = manager.client.list_objects(manager.bucket, prefix=minio_path, recursive=True)
                
                downloaded = 0
                for obj in objects:
                    # 跳过目录对象
                    if obj.object_name.endswith('/'):
                        continue
                    
                    # 检查是否是图片文件
                    if obj.object_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')):
                        filename = os.path.basename(obj.object_name)
                        local_path = os.path.join(local_dir, filename)
                        
                        if manager.download_file(obj.object_name, local_path):
                            downloaded += 1
                
                if downloaded == 0:
                    raise Exception(f"未找到图片文件: {minio_path}")
                
                print(f"✓ 图片下载完成: 共 {downloaded} 个文件")
                print(f"本地目录: {local_dir}")
                return local_dir
            
    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        import traceback
        traceback.print_exc()
        raise


def upload_to_minio(local_dir: str, minio_prefix: str) -> bool:
    """
    上传预测结果到MinIO
    
    Args:
        local_dir: 本地结果目录
        minio_prefix: MinIO中的目标前缀
        
    Returns:
        是否上传成功
    """
    print("\n" + "="*80)
    print("上传预测结果到MinIO".center(80))
    print("="*80)
    
    try:
        from minio_utils import MinIOManager
        
        # 初始化MinIO管理器
        manager = MinIOManager()
        
        # 如果没有指定prefix，使用时间戳
        if not minio_prefix:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            minio_prefix = f"predict_results/{timestamp}"
        
        # 上传整个目录（不打印详细日志）
        uploaded = manager.upload_directory(local_dir, minio_prefix, verbose=False)
        
        print("\n" + "="*80)
        print(f"预测结果上传完成！共上传 {uploaded} 个文件".center(80))
        print(f"MinIO路径: {manager.bucket}/{minio_prefix}".center(80))
        print("="*80)
        return uploaded > 0
        
    except Exception as e:
        print(f"\n✗ MinIO上传失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def predict_images(model, input_folder: str, output_folder: str, args) -> dict:
    """
    对图片进行预测
    
    Args:
        model: YOLO模型
        input_folder: 输入文件夹
        output_folder: 输出文件夹
        args: 命令行参数
        
    Returns:
        包含统计信息的字典
    """
    print("\n" + "="*80)
    print("开始图片预测".center(80))
    print("="*80)
    
    # 创建输出文件夹
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # 记录开始时间
    start_time = time.time()
    
    # 获取所有图片文件
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')
    image_files = [f for f in os.listdir(input_folder) 
                   if f.lower().endswith(image_extensions)]
    
    if len(image_files) == 0:
        print(f"⚠ 警告: 在 {input_folder} 中未找到图片文件")
        return {'processed': 0, 'total_time': 0, 'fps': 0}
    
    print(f"\n找到 {len(image_files)} 个图片文件")
    print(f"输入文件夹: {input_folder}")
    print(f"输出文件夹: {output_folder}")
    print(f"推理尺寸: {args.imgsz}")
    print(f"置信度阈值: {args.conf}")
    print(f"IoU阈值: {args.iou}")
    
    # 使用tqdm显示进度条
    processed_count = 0
    for image_name in tqdm(image_files, desc="处理图片", unit="张"):
        image_path = os.path.join(input_folder, image_name)
        
        # 执行预测
        results = model.predict(
            image_path,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            half=args.half,
            max_det=args.max_det,
            save_txt=args.save_txt,
            save_conf=args.save_conf,
            save_crop=args.save_crop,
            verbose=False
        )
        
        # 保存预测结果
        output_path = os.path.join(output_folder, image_name)
        results[0].save(output_path)
        
        processed_count += 1
    
    # 记录结束时间
    end_time = time.time()
    
    # 计算统计信息
    total_time = end_time - start_time
    fps = processed_count / total_time if total_time > 0 else 0
    
    # 保存统计日志
    log_file = os.path.join(output_folder, "predict_stats.txt")
    log_content = f"图片预测统计 (Image Prediction Statistics)\n"
    log_content += f"="*50 + "\n"
    log_content += f"处理图片数量: {processed_count}\n"
    log_content += f"总耗时: {total_time:.2f} 秒\n"
    log_content += f"FPS (每秒处理帧数): {fps:.2f}\n"
    log_content += f"平均每张耗时: {total_time/processed_count:.3f} 秒\n"
    
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(log_content)
    
    # 打印统计信息
    print("\n" + "="*80)
    print("图片预测完成".center(80))
    print("="*80)
    print(log_content)
    
    return {
        'processed': processed_count,
        'total_time': total_time,
        'fps': fps
    }


def predict_video(model, video_path: str, output_folder: str, args) -> dict:
    """
    对视频进行预测（带跟踪）
    
    Args:
        model: YOLO模型
        video_path: 视频文件路径
        output_folder: 输出文件夹
        args: 命令行参数
        
    Returns:
        包含统计信息的字典
    """
    print("\n" + "="*80)
    print("开始视频预测".center(80))
    print("="*80)
    
    # 创建输出文件夹
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # CUDA优化设置
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        device = 'cuda'
        use_half = args.half if hasattr(args, 'half') else True
    else:
        device = 'cpu'
        use_half = False
    
    # 模型优化
    try:
        model.fuse()
        model.to(device)
    except:
        pass
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("✗ 无法打开视频文件")
        return {'processed': 0, 'total_time': 0, 'fps': 0}
    
    # 设置视频读取优化
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    cv2.setNumThreads(1)
    
    # 获取视频信息
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\n视频信息:")
    print(f"  输入文件: {video_path}")
    print(f"  分辨率: {width}x{height}")
    print(f"  帧率: {fps:.2f} FPS")
    print(f"  总帧数: {total_frames}")
    print(f"  推理尺寸: {args.imgsz}")
    print(f"  置信度阈值: {args.conf}")
    print(f"  IoU阈值: {args.iou}")
    
    # 生成输出路径
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_basename = os.path.basename(video_path)
    video_name = os.path.splitext(video_basename)[0]
    output_path = os.path.join(output_folder, f"{video_name}_tracked_{timestamp}.mp4")
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 进度条
    pbar = tqdm(total=total_frames, desc="处理视频", unit="帧")
    frame_times = []
    start_total = time.time()
    
    # 预热（提高首帧推理速度）
    ret, warm_frame = cap.read()
    if ret:
        with torch.inference_mode():
            try:
                _ = model.track(
                    warm_frame,
                    imgsz=args.imgsz,
                    device=device,
                    half=use_half,
                    verbose=False,
                    show=False
                )
            except:
                # 如果track失败，尝试predict
                _ = model.predict(
                    warm_frame,
                    imgsz=args.imgsz,
                    device=device,
                    half=use_half,
                    verbose=False
                )
    
    # 重置到开头
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # 主处理循环
    with torch.inference_mode():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            t0 = time.time()
            
            # 执行跟踪（或预测）
            try:
                results = model.track(
                    frame,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    device=device,
                    half=use_half,
                    max_det=args.max_det,
                    vid_stride=args.vid_stride,
                    verbose=False,
                    show=False,
                    persist=True  # 保持跟踪器状态
                )
            except:
                # 如果track失败，使用predict
                results = model.predict(
                    frame,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    device=device,
                    half=use_half,
                    max_det=args.max_det,
                    verbose=False
                )
            
            # 在原图上绘制结果
            annotated_frame = results[0].plot(img=frame)
            
            # 添加FPS信息
            if args.show_fps:
                dt = time.time() - t0
                frame_times.append(dt)
                inst_fps = 1.0 / dt if dt > 0 else 0.0
                cv2.putText(
                    annotated_frame,
                    f"FPS: {inst_fps:.1f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )
            
            # 写入输出视频
            out.write(annotated_frame)
            pbar.update(1)
    
    # 计算统计信息
    total_time = time.time() - start_total
    avg_model_fps = len(frame_times) / sum(frame_times) if frame_times else 0
    avg_overall_fps = total_frames / total_time if total_time > 0 else 0
    
    # 释放资源
    pbar.close()
    cap.release()
    out.release()
    
    # 保存统计日志
    log_file = os.path.join(output_folder, "predict_stats.txt")
    log_content = f"视频预测统计 (Video Prediction Statistics)\n"
    log_content += f"="*50 + "\n"
    log_content += f"输入视频: {video_path}\n"
    log_content += f"输出视频: {output_path}\n"
    log_content += f"总帧数: {total_frames}\n"
    log_content += f"总耗时: {total_time:.2f} 秒\n"
    log_content += f"平均模型推理 FPS: {avg_model_fps:.2f}\n"
    log_content += f"实际处理 FPS: {avg_overall_fps:.2f}\n"
    
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(log_content)
    
    # 打印统计信息
    print("\n" + "="*80)
    print("视频预测完成".center(80))
    print("="*80)
    print(log_content)
    print(f"\n✓ 输出视频: {os.path.abspath(output_path)}")
    
    return {
        'processed': total_frames,
        'total_time': total_time,
        'fps': avg_overall_fps,
        'model_fps': avg_model_fps,
        'output_path': output_path
    }


def predict_with_hardcode():
    """使用硬编码参数进行预测"""
    print("="*80)
    print("使用硬编码参数模式".center(80))
    print("="*80)
    
    # 硬编码参数配置
    predict_type = 'image'  # 'image' 或 'video'
    model_path = 'yolov8x-worldv2.pt'
    
    if predict_type == 'image':
        source = '/workspace/yolo-world/test_images'
        output = '/workspace/yolo-world/runs/predict/images'
    else:  # video
        source = '/workspace/yolo-world/test_video.mp4'
        output = '/workspace/yolo-world/runs/predict/video'
    
    imgsz = 640
    conf = 0.25
    iou = 0.6
    device = '0'
    
    print(f"\n预测类型: {predict_type}")
    print(f"模型路径: {model_path}")
    print(f"输入路径: {source}")
    print(f"输出路径: {output}")
    print(f"推理尺寸: {imgsz}")
    print(f"置信度: {conf}")
    print(f"IoU阈值: {iou}")
    print(f"设备: {device}")
    print("-"*80)
    
    # 加载模型
    print("\n正在加载模型...")
    model = YOLOWorld(model_path)
    print("✓ 模型加载完成")
    
    # 创建参数对象
    class Args:
        pass
    args = Args()
    args.imgsz = imgsz
    args.conf = conf
    args.iou = iou
    args.device = device
    args.half = True
    args.max_det = 300
    args.save_txt = False
    args.save_conf = False
    args.save_crop = False
    args.vid_stride = 1
    args.show_fps = True
    
    # 执行预测
    if predict_type == 'image':
        stats = predict_images(model, source, output, args)
    else:  # video
        stats = predict_video(model, source, output, args)
    
    return stats


def predict_with_cmd(args):
    """使用命令行参数进行预测"""
    print("="*80)
    print("使用命令行参数模式".center(80))
    print("="*80)
    
    # 自动检测MinIO模式：
    # 1. 如果指定了 --minio_source，自动使用MinIO（无论环境变量是否设置）
    # 2. 如果没有 --minio_source 但有 --source，使用本地路径
    # 3. 如果都没有，报错
    
    use_minio = False
    
    if args.minio_source:
        # 指定了 minio_source，自动启用MinIO模式
        if not is_minio_enabled():
            raise ValueError(
                "指定了 --minio_source 但未配置MinIO环境变量。\n"
                "请设置: MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_BUCKET"
            )
        use_minio = True
        print("\n✓ 检测到 --minio_source 参数，自动启用MinIO模式")
        # 从MinIO下载
        source = download_from_minio(args.minio_source, args.local_cache_dir, args.type)
    elif args.source:
        # 使用本地路径
        source = args.source
        if not os.path.exists(source):
            raise ValueError(f"本地输入路径不存在: {source}")
        print(f"\n✓ 使用本地输入路径: {source}")
    else:
        # 两个都没指定
        raise ValueError(
            "必须指定输入源！\n"
            "  - 使用MinIO: 指定 --minio_source <MinIO路径>\n"
            "  - 使用本地: 指定 --source <本地路径>"
        )
    
    # 准备模型路径（支持HTTP URL）
    print("\n" + "="*80)
    print("准备模型文件".center(80))
    print("="*80)
    model_path = prepare_model_path(args.model, args.local_cache_dir)
    
    # 准备输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = os.path.join(args.output, f"{args.type}_{timestamp}")
    
    print(f"\n预测类型: {args.type}")
    print(f"模型路径: {model_path}")
    print(f"输入路径: {source}")
    print(f"输出路径: {output}")
    print(f"推理尺寸: {args.imgsz}")
    print(f"置信度: {args.conf}")
    print(f"IoU阈值: {args.iou}")
    print(f"设备: {args.device}")
    print("-"*80)
    
    # 加载模型
    print("\n正在加载模型...")
    try:
        model = YOLOWorld(model_path)
    except Exception as e:
        print(f"YOLOWorld加载失败: {e}，尝试使用YOLO加载...")
        try:
            model = YOLO(model_path)
        except Exception as e2:
            print(f"YOLO加载也失败: {e2}")
            raise ValueError(f"无法加载模型 {model_path}: {e2}")
    print("✓ 模型加载完成")
    
    # 执行预测
    if args.type == 'image':
        stats = predict_images(model, source, output, args)
    else:  # video
        stats = predict_video(model, source, output, args)
    
    # 处理MinIO上传
    # 如果使用了MinIO下载（use_minio=True）或者指定了minio_output_prefix，则上传结果
    if use_minio or args.minio_output_prefix:
        if is_minio_enabled():
            upload_to_minio(output, args.minio_output_prefix)
        else:
            print("\n⚠ 警告: 指定了MinIO上传但未配置环境变量，跳过上传")
    
    return stats


def main():
    # 解析命令行参数
    args = parse_args()
    
    try:
        # 根据模式选择运行方式
        if args.mode == 'hardcode':
            stats = predict_with_hardcode()
        elif args.mode == 'cmd':
            stats = predict_with_cmd(args)
        else:
            raise ValueError(f"不支持的模式: {args.mode}")
        
        print("\n" + "="*80)
        print("预测任务完成！".center(80))
        print("="*80)
        
    except Exception as e:
        print(f"\n✗ 预测过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
