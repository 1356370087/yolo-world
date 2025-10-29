from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
from ultralytics import YOLO
import numpy as np
from pathlib import Path
import pickle
from tqdm import tqdm

# 加载 CLIP 模型用于图像相似度匹配
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32",
                                       trust_remote_code=True,
                                       use_safetensors=True
                                       ).to("cuda")

clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


def extract_clip_embedding(image_path: str) -> np.ndarray:
    """使用 CLIP 提取图像的特征向量"""
    image = Image.open(image_path).convert("RGB")
    inputs = clip_processor(images=image, return_tensors="pt").to("cuda")

    with torch.no_grad():
        image_features = clip_model.get_image_features(**inputs)
        # 归一化特征向量
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    return image_features.cpu().numpy().flatten()


def build_class_embeddings(dataset_path: str, class_names: dict, embedding_cache_path: str = "class_embeddings.pkl"):
    """
    为每个类别构建参考 embedding（使用训练集图像的平均值）
    
    Args:
        dataset_path: 数据集根目录
        class_names: 类别名称字典 {0: 'class1', 1: 'class2', ...}
        embedding_cache_path: 缓存文件路径
    
    Returns:
        class_embeddings: {class_name: embedding_vector}
    """
    cache_file = Path(embedding_cache_path)

    # 如果缓存存在，直接加载
    if cache_file.exists():
        print(f"📦 从缓存加载类别 embeddings: {cache_file}")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    print("🔨 构建类别 embeddings...")
    class_embeddings = {}
    dataset_path = Path(dataset_path)

    # 遍历每个类别
    for class_id, class_name in class_names.items():
        embeddings_list = []

        # 查找该类别的所有图像（从训练集）
        train_dir = dataset_path / "train"
        if train_dir.exists():
            # 假设图像文件名包含类别名称，例如 mine_001.jpg, submarine_002.jpg
            image_files = list(train_dir.glob(f"{class_name.replace(' ', '_')}*.jpg"))
            image_files += list(train_dir.glob(f"{class_name.replace(' ', '_')}*.png"))

            # 如果没有找到，尝试其他命名方式
            if len(image_files) == 0:
                image_files = list(train_dir.glob(f"*{class_name.replace(' ', '_')}*.jpg"))
                image_files += list(train_dir.glob(f"*{class_name.replace(' ', '_')}*.png"))

            print(f"  类别 '{class_name}': 找到 {len(image_files)} 张图像")

            # 提取每张图像的 embedding
            for img_path in tqdm(image_files[:50], desc=f"  处理 {class_name}"):  # 限制每类最多50张
                try:
                    emb = extract_clip_embedding(str(img_path))
                    embeddings_list.append(emb)
                except Exception as e:
                    print(f"    ⚠️ 处理 {img_path} 时出错: {e}")

        # 计算该类别的平均 embedding
        if embeddings_list:
            class_embeddings[class_name] = np.mean(embeddings_list, axis=0)
        else:
            print(f"  ⚠️ 类别 '{class_name}' 没有找到图像，使用文本 embedding 替代")
            # 使用 CLIP 的文本编码器作为后备方案
            text_inputs = clip_processor(text=f"a photo of {class_name}", return_tensors="pt").to("cuda")
            with torch.no_grad():
                text_features = clip_model.get_text_features(**text_inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            class_embeddings[class_name] = text_features.cpu().numpy().flatten()

    # 保存缓存
    with open(cache_file, 'wb') as f:
        pickle.dump(class_embeddings, f)
    print(f"💾 类别 embeddings 已保存到: {cache_file}")

    return class_embeddings


def match_class_by_similarity(image_path: str, class_embeddings: dict, top_k: int = 3) -> list:
    """
    通过 embedding 相似度匹配图像最可能的类别
    
    Args:
        image_path: 待检测图像路径
        class_embeddings: 类别 embedding 字典
        top_k: 返回前 k 个最相似的类别
    
    Returns:
        匹配结果列表 [(class_name, similarity_score), ...]
    """
    # 提取待检测图像的 embedding
    image_emb = extract_clip_embedding(image_path)

    # 计算与每个类别的余弦相似度
    similarities = {}
    for class_name, class_emb in class_embeddings.items():
        # 余弦相似度 = 点积（因为已归一化）
        similarity = np.dot(image_emb, class_emb)
        similarities[class_name] = float(similarity)

    # 按相似度排序
    sorted_classes = sorted(similarities.items(), key=lambda x: x[1], reverse=True)

    return sorted_classes[:top_k]


yolo_model = YOLO('/home/zhz/workspace/python/yolo-world/runs/detect/train/weights/best.pt')
DATASET_PATH = "/home/zhz/workspace/python/yolo-world/data/military"
CLASS_NAMES = {
    0: 'auv-rov',
    1: 'mine',
    2: 'pipelines',
    3: 'submarine',
    4: 'submarine cable'
}


def describe_and_detect(image_path: str, class_embeddings: dict, conf_threshold: float = 0.15):
    """
    使用 CLIP embedding 相似度匹配 + YOLO-World 检测单张图片

    Args:
        image_path: 图像路径
        class_embeddings: 类别 embedding 字典
        conf_threshold: YOLO 检测置信度阈值
    """
    # Step 1: 通过 CLIP embedding 匹配最相似的类别
    print(f"🔍 匹配最相似的类别...")
    matched_classes = match_class_by_similarity(image_path, class_embeddings, top_k=5)

    print(f"\n📊 相似度匹配结果（Top 5）:")
    for i, (class_name, score) in enumerate(matched_classes, 1):
        print(f"  {i}. {class_name}: {score:.4f}")

    # 选择相似度最高的类别
    best_class, best_score = matched_classes[0]
    print(f"\n✅ 识别为类别: {best_class} (相似度: {best_score:.4f})")

    # Step 2: 只检测识别出的单个类别
    detect_classes = [best_class]
    print(f"🎯 检测类别: {detect_classes}")
    yolo_model.set_classes(detect_classes)
    print(f"✅ 类别映射: {yolo_model.names}\n")

    results = yolo_model.predict(
        source=image_path,
        conf=conf_threshold,
        iou=0.5,
        save=True
    )

    return results, best_class


def batch_detect_by_class(input_image: str, class_embeddings: dict, dataset_path: str,
                          conf_threshold: float = 0.15, split: str = 'val'):
    """
    批量检测：根据输入图片自动识别类别，然后检测 val 中的所有图片
    YOLO-World 会自动判断每张图片是否包含该类别的目标

    Args:
        input_image: 输入的参考图像
        class_embeddings: 类别 embedding 字典
        dataset_path: 数据集根目录
        conf_threshold: YOLO 检测置信度阈值
        split: 数据集分割（train/val/test）

    Returns:
        检测结果列表
    """
    print("=" * 70)
    print("🎯 步骤 1: 识别输入图像的类别")
    print("=" * 70)

    # 1. 识别输入图像的类别
    matched_classes = match_class_by_similarity(input_image, class_embeddings, top_k=5)

    print(f"\n📊 相似度匹配结果:")
    for i, (class_name, score) in enumerate(matched_classes, 1):
        print(f"  {i}. {class_name}: {score:.4f}")

    # 选择最相似的类别作为主要检测目标
    best_class, best_score = matched_classes[0]
    print(f"\n✅ 识别为类别: {best_class} (相似度: {best_score:.4f})")

    # 2. 获取 val 目录中的所有图像
    print(f"\n{'=' * 70}")
    print(f"🔍 步骤 2: 扫描 {split} 集中的所有图像")
    print("=" * 70)

    dataset_path = Path(dataset_path)
    split_dir = dataset_path / split

    if not split_dir.exists():
        print(f"⚠️ 目录不存在: {split_dir}")
        return [], [], best_class

    # 获取所有图像文件（支持 jpg, png, jpeg）
    all_images = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        all_images.extend(list(split_dir.glob(ext)))

    all_images = sorted(list(set(all_images)))  # 去重并排序

    if not all_images:
        print(f"⚠️ {split_dir} 中未找到图像文件")
        return [], [], best_class

    print(f"✅ 找到 {len(all_images)} 张图像")
    print(f"📁 图像列表（前 10 张）:")
    for i, img_path in enumerate(all_images[:10], 1):
        print(f"  {i}. {img_path.name}")
    if len(all_images) > 10:
        print(f"  ... 还有 {len(all_images) - 10} 张图像")

    # 3. 设置检测类别并批量检测
    print(f"\n{'=' * 70}")
    print(f"🚀 步骤 3: 批量检测 {len(all_images)} 张图像")
    print("=" * 70)

    # 只检测识别出的单个类别
    detect_classes = [best_class]
    
    print(f"🎯 检测类别: {best_class}")
    print(f"💡 说明: 只检测 '{best_class}' 类别，忽略其他类别")
    
    yolo_model.set_classes(detect_classes)
    print(f"✅ 类别映射: {yolo_model.names}")
    print(f"✅ 类别数量: {len(yolo_model.names)}\n")

    # 批量预测
    all_results = []
    detection_summary = []
    no_detection_count = 0

    for img_path in tqdm(all_images, desc="检测进度"):
        try:
            results = yolo_model.predict(
                source=str(img_path),
                conf=conf_threshold,
                iou=0.5,
                save=True,
                verbose=False  # 减少输出
            )
            all_results.append(results)

            # 统计检测结果
            num_detections = len(results[0].boxes)
            if num_detections > 0:
                detected_classes = [results[0].names[int(cls)] for cls in results[0].boxes.cls.tolist()]
                detection_summary.append({
                    'image': img_path.name,
                    'count': num_detections,
                    'classes': detected_classes,
                    'confidences': [float(conf) for conf in results[0].boxes.conf.tolist()]
                })
            else:
                no_detection_count += 1

        except Exception as e:
            print(f"\n⚠️ 处理 {img_path.name} 时出错: {e}")

    # 4. 显示统计结果
    print(f"\n{'=' * 70}")
    print("📊 批量检测结果统计")
    print("=" * 70)
    print(f"总图像数: {len(all_images)}")
    print(f"检测到 '{best_class}' 目标的图像数: {len(detection_summary)}")
    print(f"未检测到目标的图像数: {no_detection_count}")
    
    if len(detection_summary) > 0:
        detection_rate = len(detection_summary) / len(all_images) * 100
        print(f"检测率: {detection_rate:.1f}%")

    if detection_summary:
        total_objects = sum(item['count'] for item in detection_summary)
        avg_conf = sum(sum(item['confidences']) for item in detection_summary) / total_objects
        print(f"检测到 '{best_class}' 目标总数: {total_objects}")
        print(f"平均置信度: {avg_conf:.3f}")
        
        print(f"\n📋 检测到 '{best_class}' 的图像详情:")
        for i, item in enumerate(detection_summary[:30], 1):  # 显示前30个
            avg_img_conf = sum(item['confidences']) / len(item['confidences'])
            print(f"  {i}. {item['image']}: {item['count']} 个 {best_class}, 平均置信度: {avg_img_conf:.3f}")
        
        if len(detection_summary) > 30:
            print(f"  ... 还有 {len(detection_summary) - 30} 张图像检测到 '{best_class}'")

    if all_results:
        print(f"\n💾 所有检测结果已保存到: {all_results[0][0].save_dir}")
        print(f"📌 提示: 只有检测到目标的图像才会保存带框的结果图")

    return all_results, detection_summary, best_class


if __name__ == "__main__":

    # ========== 配置区域 ==========
    # 测试图像路径
    image_path = "/home/zhz/workspace/python/yolo-world/data/military/train/submarine_cable_1911.jpg"

    # 模式选择：
    # - 'single': 单张图片检测
    # - 'batch': 批量检测（根据输入图片自动识别类别，检测 val 中所有该类别图片）
    MODE = 'batch'  # 修改这里选择模式

    # 检测参数
    CONF_THRESHOLD = 0.15  # 置信度阈值
    # ==============================

    print("=" * 70)
    print("🚀 基于 CLIP Embedding 相似度匹配的 YOLO-World 检测系统")
    print("=" * 70)
    print()

    # Step 1: 构建或加载类别 embeddings
    print("📊 准备类别参考 embeddings")
    print("-" * 70)
    class_embeddings = build_class_embeddings(
        dataset_path=DATASET_PATH,
        class_names=CLASS_NAMES,
        embedding_cache_path="class_embeddings.pkl"
    )
    print(f"✅ 已准备 {len(class_embeddings)} 个类别的 embeddings")
    print()

    # Step 2: 根据模式执行不同的检测
    if MODE == 'single':
        # ========== 单张图片检测模式 ==========
        print("=" * 70)
        print("📸 模式: 单张图片检测")
        print("=" * 70)
        print()

        print("📊 图像相似度匹配与目标检测")
        print("-" * 70)
        results, detected_class = describe_and_detect(
            image_path=image_path,
            class_embeddings=class_embeddings,
            conf_threshold=CONF_THRESHOLD
        )

        # 显示结果
        print()
        print("=" * 70)
        print("📊 检测结果汇总")
        print("=" * 70)
        print(f"检测类别: {detected_class}")
        print(f"检测到的 '{detected_class}' 对象数: {len(results[0].boxes)}")

        if len(results[0].boxes) > 0:
            print(f"\n检测到的 '{detected_class}' 详情:")
            for i, conf in enumerate(results[0].boxes.conf, 1):
                print(f"  {i}. 类别: {detected_class}, 置信度: {conf:.4f}")
        else:
            print(f"\n⚠️ 未检测到 '{detected_class}' 对象")
            print("💡 建议:")
            print("  - 降低 conf_threshold 参数（当前: {:.2f}）".format(CONF_THRESHOLD))
            print("  - 检查输入图片是否真的包含该类别目标")
            print("  - 检查图像质量和类别 embeddings 的准确性")

        print(f"\n💾 检测结果已保存到: {results[0].save_dir}")

    elif MODE == 'batch':
        # ========== 批量检测模式 ==========
        print("=" * 70)
        print("📦 模式: 批量检测（自动识别类别并检测所有该类图片）")
        print("=" * 70)
        print()

        all_results, detection_summary, best_class = batch_detect_by_class(
            input_image=image_path,
            class_embeddings=class_embeddings,
            dataset_path=DATASET_PATH,
            conf_threshold=CONF_THRESHOLD,
            split='val'  # 可以改为 'train' 或 'test'
        )

        # 保存检测统计到文件
        if detection_summary:
            summary_file = Path("detection_summary.txt")
            total_objects = sum(item['count'] for item in detection_summary)
            avg_conf = sum(sum(item['confidences']) for item in detection_summary) / total_objects if total_objects > 0 else 0
            
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write("批量检测结果统计\n")
                f.write("=" * 70 + "\n")
                f.write(f"输入参考图片: {Path(image_path).name}\n")
                f.write(f"识别的检测类别: {best_class}\n")
                f.write(f"总图像数: {len(all_results)}\n")
                f.write(f"检测到 '{best_class}' 的图像数: {len(detection_summary)}\n")
                f.write(f"检测到 '{best_class}' 目标总数: {total_objects}\n")
                f.write(f"平均置信度: {avg_conf:.3f}\n")
                
                f.write(f"\n详细结果 (检测到 '{best_class}' 的图像):\n")
                f.write("-" * 70 + "\n")
                for item in detection_summary:
                    avg_img_conf = sum(item['confidences']) / len(item['confidences'])
                    f.write(f"{item['image']}: {item['count']} 个 {best_class}, 平均置信度: {avg_img_conf:.3f}\n")
            print(f"\n📄 检测统计已保存到: {summary_file}")

    else:
        print(f"❌ 未知模式: {MODE}")
        print("请将 MODE 设置为 'single' 或 'batch'")

    print()
    print("=" * 70)
    print("✅ 程序执行完成！")
    print("=" * 70)

    # 注意：在无图形界面的服务器上，不调用 show()
    # results[0].show()
