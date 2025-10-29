"""
预先构建类别 embeddings 的独立脚本

用法:
    python build_class_embeddings.py

说明:
    这个脚本会遍历训练集中的图像，为每个类别构建平均 CLIP embedding。
    构建完成后会保存到 class_embeddings.pkl，供 demo.py 使用。
"""

from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import numpy as np
from pathlib import Path
import pickle
from tqdm import tqdm
import argparse

# 加载 CLIP 模型
print("📦 加载 CLIP 模型...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print("✅ CLIP 模型加载完成")


def extract_clip_embedding(image_path: str) -> np.ndarray:
    """使用 CLIP 提取图像的特征向量"""
    image = Image.open(image_path).convert("RGB")
    inputs = clip_processor(images=image, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        image_features = clip_model.get_image_features(**inputs)
        # 归一化特征向量
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    
    return image_features.cpu().numpy().flatten()


def build_class_embeddings(dataset_path: str, class_names: dict, 
                          embedding_cache_path: str = "class_embeddings.pkl",
                          max_images_per_class: int = 100):
    """
    为每个类别构建参考 embedding（使用训练集图像的平均值）
    
    Args:
        dataset_path: 数据集根目录
        class_names: 类别名称字典 {0: 'class1', 1: 'class2', ...}
        embedding_cache_path: 缓存文件路径
        max_images_per_class: 每个类别最多使用多少张图像
    """
    print("\n🔨 构建类别 embeddings...")
    print(f"数据集路径: {dataset_path}")
    print(f"类别数量: {len(class_names)}")
    print(f"每类最多图像数: {max_images_per_class}")
    print()
    
    class_embeddings = {}
    dataset_path = Path(dataset_path)
    
    # 遍历每个类别
    for class_id, class_name in class_names.items():
        print(f"\n{'='*60}")
        print(f"处理类别 {class_id}: {class_name}")
        print(f"{'='*60}")
        
        embeddings_list = []
        
        # 查找该类别的所有图像（从训练集和验证集）
        for split in ['train', 'val']:
            split_dir = dataset_path / split
            if not split_dir.exists():
                continue
            
            # 多种文件名模式
            patterns = [
                f"{class_name.replace(' ', '_')}*.jpg",
                f"{class_name.replace(' ', '_')}*.png",
                f"*{class_name.replace(' ', '_')}*.jpg",
                f"*{class_name.replace(' ', '_')}*.png",
                f"{class_name.replace('-', '_')}*.jpg",
                f"{class_name.replace('-', '_')}*.png",
            ]
            
            image_files = []
            for pattern in patterns:
                image_files.extend(list(split_dir.glob(pattern)))
            
            # 去重
            image_files = list(set(image_files))
            
            if image_files:
                print(f"  在 {split} 中找到 {len(image_files)} 张图像")
                
                # 限制数量
                selected_files = image_files[:max_images_per_class]
                
                # 提取每张图像的 embedding
                for img_path in tqdm(selected_files, desc=f"  提取 {split} embeddings"):
                    try:
                        emb = extract_clip_embedding(str(img_path))
                        embeddings_list.append(emb)
                    except Exception as e:
                        print(f"    ⚠️ 处理 {img_path.name} 时出错: {e}")
        
        # 计算该类别的平均 embedding
        if embeddings_list:
            class_embeddings[class_name] = np.mean(embeddings_list, axis=0)
            print(f"  ✅ 使用 {len(embeddings_list)} 张图像构建了 {class_name} 的 embedding")
        else:
            print(f"  ⚠️ 未找到图像，使用文本 embedding 作为后备")
            # 使用 CLIP 的文本编码器作为后备方案
            text_inputs = clip_processor(text=f"a photo of {class_name}", return_tensors="pt").to("cuda")
            with torch.no_grad():
                text_features = clip_model.get_text_features(**text_inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            class_embeddings[class_name] = text_features.cpu().numpy().flatten()
            print(f"  ✅ 使用文本 embedding 代替")
    
    # 保存缓存
    print(f"\n{'='*60}")
    with open(embedding_cache_path, 'wb') as f:
        pickle.dump(class_embeddings, f)
    print(f"💾 类别 embeddings 已保存到: {embedding_cache_path}")
    print(f"✅ 完成！共构建 {len(class_embeddings)} 个类别的 embeddings")
    
    return class_embeddings


def main():
    parser = argparse.ArgumentParser(description="构建 YOLO-World 类别 embeddings")
    parser.add_argument("--dataset", type=str, 
                       default="/home/zhz/workspace/python/yolo-world/data/military",
                       help="数据集根目录")
    parser.add_argument("--output", type=str, default="class_embeddings.pkl",
                       help="输出的 embedding 文件路径")
    parser.add_argument("--max-images", type=int, default=100,
                       help="每个类别最多使用多少张图像")
    
    args = parser.parse_args()
    
    # 军事水下目标类别
    CLASS_NAMES = {
        0: 'auv-rov',
        1: 'mine',
        2: 'pipelines',
        3: 'submarine',
        4: 'submarine cable'
    }
    
    class_embeddings = build_class_embeddings(
        dataset_path=args.dataset,
        class_names=CLASS_NAMES,
        embedding_cache_path=args.output,
        max_images_per_class=args.max_images
    )
    
    # 打印统计信息
    print(f"\n{'='*60}")
    print("📊 Embedding 统计信息:")
    print(f"{'='*60}")
    for class_name, emb in class_embeddings.items():
        print(f"  {class_name}: shape={emb.shape}, norm={np.linalg.norm(emb):.4f}")


if __name__ == "__main__":
    main()

