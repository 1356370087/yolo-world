# YOLO-World 预测脚本使用说明

`predict.py` 是一个统一的预测脚本，支持图片和视频预测，并集成了 MinIO 对象存储功能。

## 功能特点

- ✅ **统一接口**：一个脚本同时支持图片和视频预测
- ✅ **MinIO 集成**：支持从 MinIO 下载输入文件，并上传预测结果
- ✅ **命令行参数**：灵活的命令行参数配置
- ✅ **性能优化**：支持 GPU 加速、半精度推理、视频跟踪
- ✅ **进度显示**：使用 tqdm 显示处理进度
- ✅ **统计信息**：自动生成性能统计报告

## 快速开始

### 1. 基本用法

#### 图片预测（本地文件）
```bash
python predict.py \
    --mode cmd \
    --type image \
    --model yolov8x-worldv2.pt \
    --source /path/to/images \
    --output runs/predict/images \
    --conf 0.25 \
    --device 0
```

#### 视频预测（本地文件）
```bash
python predict.py \
    --mode cmd \
    --type video \
    --model yolov8x-worldv2.pt \
    --source /path/to/video.mp4 \
    --output runs/predict/video \
    --conf 0.25 \
    --device 0
```

### 2. 使用 MinIO 或 HTTP URL

**注意**：指定 `--minio_source` 参数会自动启用 MinIO 模式，无需 `--use_minio` 标志。

#### 图片预测（从 MinIO 对象路径）
```bash
python predict.py \
    --mode cmd \
    --type image \
    --model yolov8x-worldv2.pt \
    --minio_source predict_input/images \
    --minio_output_prefix predict_results/images_20241110 \
    --conf 0.25 \
    --device 0
```

#### 图片预测（从 HTTP URL 的 zip 文件）
```bash
python predict.py \
    --mode cmd \
    --type image \
    --model yolov8x-worldv2.pt \
    --minio_source http://172.22.121.109:9000/underwater/file/2025/11/14/1763105768406_val.zip \
    --minio_output_prefix predict_results/images_20241110 \
    --conf 0.25 \
    --device 0
```

**说明**：
- 自动检测 HTTP URL 并下载文件
- 如果是 `.zip` 文件，自动解压并提取图片
- 临时文件会自动清理

#### 视频预测（从 MinIO）
```bash
python predict.py \
    --mode cmd \
    --type video \
    --model yolov8x-worldv2.pt \
    --minio_source predict_input/test_video.mp4 \
    --minio_output_prefix predict_results/video_20241110 \
    --conf 0.25 \
    --device 0
```

## 参数说明

### 基本参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--mode` | str | hardcode | 运行模式: cmd(命令行参数) 或 hardcode(硬编码参数) |
| `--type` | str | image | 预测类型: image(图片) 或 video(视频) |
| `--model` | str | - | 模型文件路径（支持本地路径或HTTP URL） |
| `--source` | str | - | 输入文件路径（图片文件夹或视频文件） |
| `--output` | str | runs/predict | 输出文件夹路径 |

### 推理参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--imgsz` | int | 640 | 推理图像尺寸 |
| `--conf` | float | 0.25 | 置信度阈值 |
| `--iou` | float | 0.6 | NMS IoU 阈值 |
| `--device` | str | 0 | 设备 (GPU 编号或 'cpu') |
| `--half` | flag | False | 使用 FP16 半精度推理 |
| `--max_det` | int | 300 | 每张图像最大检测数 |

### 输出参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--save_txt` | flag | False | 保存结果为 txt 文件 |
| `--save_conf` | flag | False | 在 txt 中保存置信度 |
| `--save_crop` | flag | False | 保存裁剪的预测框 |

### 视频特定参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--vid_stride` | int | 1 | 视频帧跳帧数（1 表示处理所有帧） |
| `--show_fps` | flag | True | 在视频上显示 FPS |

### MinIO 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use_minio` | flag | False | **已弃用** - 会自动检测 MinIO 环境变量 |
| `--minio_source` | str | - | MinIO 中的源文件路径（指定此参数会自动启用 MinIO） |
| `--minio_output_prefix` | str | - | MinIO 中上传结果的前缀路径（可选，默认自动生成） |
| `--local_cache_dir` | str | /workspace/yolo-world/cache | MinIO 文件的本地缓存目录 |

**重要说明**：
- 当指定 `--minio_source` 时，会自动检测并启用 MinIO 模式
- 不再需要显式使用 `--use_minio` 标志
- MinIO 环境变量（MINIO_ENDPOINT、MINIO_ACCESS_KEY 等）必须正确配置

## 支持的输入格式

### 模型文件
- **本地路径**：`/path/to/model.pt`
- **HTTP URL**：`http://host:port/path/to/model.pt`（自动下载到本地缓存）

### 输入数据
- **本地目录**：`/path/to/images/`（图片预测）
- **本地文件**：`/path/to/video.mp4`（视频预测）
- **MinIO 路径**：`datasets/images/`（需要配置 MinIO 环境变量）
- **HTTP URL（zip）**：`http://host:port/path/to/images.zip`（自动下载和解压）

## 详细使用示例

### 示例 1：本地图片预测（完整参数）

```bash
python predict.py \
    --mode cmd \
    --type image \
    --model /path/to/best.pt \
    --source /data/test_images \
    --output /results/images \
    --imgsz 640 \
    --conf 0.3 \
    --iou 0.5 \
    --device 0 \
    --half \
    --max_det 300 \
    --save_txt \
    --save_conf
```

### 示例 2：本地视频预测（性能优化）

```bash
python predict.py \
    --mode cmd \
    --type video \
    --model /path/to/best.pt \
    --source /data/test_video.mp4 \
    --output /results/video \
    --imgsz 512 \
    --conf 0.25 \
    --iou 0.6 \
    --device 0 \
    --half \
    --vid_stride 2 \
    --show_fps
```

### 示例 3：MinIO 图片预测（完整流程）

```bash
# 设置 MinIO 环境变量
export MINIO_ENDPOINT="minio.example.com:9000"
export MINIO_ACCESS_KEY="your_access_key"
export MINIO_SECRET_KEY="your_secret_key"
export MINIO_BUCKET="yolo-world"

# 执行预测（指定 --minio_source 会自动启用 MinIO）
python predict.py \
    --mode cmd \
    --type image \
    --model /path/to/best.pt \
    --minio_source datasets/test_images \
    --minio_output_prefix results/predict_20241110 \
    --local_cache_dir /tmp/cache \
    --conf 0.25 \
    --device 0
```

### 示例 4：MinIO 视频预测

```bash
# MinIO 环境变量已设置
python predict.py \
    --mode cmd \
    --type video \
    --model /path/to/best.pt \
    --minio_source videos/test_video.mp4 \
    --minio_output_prefix results/video_predict_20241110 \
    --imgsz 640 \
    --conf 0.25 \
    --half \
    --device 0
```

### 示例 5：HTTP URL 模型和数据（完整流程）

```bash
# 使用HTTP URL下载模型和数据（自动下载和解压）
python predict.py \
    --mode cmd \
    --type image \
    --model http://172.22.121.109:9000/underwater/training_results/20251109_000933/detect/train/weights/best.pt \
    --minio_source http://172.22.121.109:9000/underwater/file/2025/11/14/1763105768406_val.zip \
    --minio_output_prefix results/predict_20241114 \
    --conf 0.25 \
    --device 0
```

**说明**：
- 模型文件会自动从 HTTP URL 下载到本地缓存
- zip 文件会自动下载、解压和清理临时文件
- 所有操作都是自动进行的，无需手动干预

## Docker 容器中使用

### 1. 准备 MinIO 环境变量

在 `docker run` 或 `docker-compose.yml` 中设置：

```yaml
environment:
  - MINIO_ENDPOINT=minio.example.com:9000
  - MINIO_ACCESS_KEY=your_access_key
  - MINIO_SECRET_KEY=your_secret_key
  - MINIO_BUCKET=yolo-world
  - MINIO_SECURE=false
```

### 2. 运行预测

```bash
# 进入容器
docker exec -it yolo-world-container bash

# 图片预测（--minio_source 自动启用 MinIO）
python predict.py \
    --mode cmd \
    --type image \
    --model /workspace/yolo-world/weights/best.pt \
    --minio_source datasets/test_images \
    --minio_output_prefix results/predict_$(date +%Y%m%d_%H%M%S) \
    --conf 0.25 \
    --device 0

# 视频预测
python predict.py \
    --mode cmd \
    --type video \
    --model /workspace/yolo-world/weights/best.pt \
    --minio_source videos/test_video.mp4 \
    --minio_output_prefix results/video_predict_$(date +%Y%m%d_%H%M%S) \
    --conf 0.25 \
    --device 0
```

## 输出说明

### 图片预测输出

```
output_folder/
├── image1.jpg          # 标注后的图片
├── image2.jpg
├── ...
└── predict_stats.txt   # 统计信息
```

**predict_stats.txt 示例：**
```
图片预测统计 (Image Prediction Statistics)
==================================================
处理图片数量: 100
总耗时: 15.32 秒
FPS (每秒处理帧数): 6.53
平均每张耗时: 0.153 秒
```

### 视频预测输出

```
output_folder/
├── video_name_tracked_20241110_143022.mp4  # 标注后的视频
└── predict_stats.txt                        # 统计信息
```

**predict_stats.txt 示例：**
```
视频预测统计 (Video Prediction Statistics)
==================================================
输入视频: /path/to/input.mp4
输出视频: /path/to/output/video_tracked.mp4
总帧数: 1500
总耗时: 75.45 秒
平均模型推理 FPS: 25.32
实际处理 FPS: 19.88
```

## MinIO 数据结构建议

### 推荐的 MinIO 目录结构

```
yolo-world/                        # bucket 名称
├── datasets/                      # 数据集
│   ├── test_images/              # 测试图片目录
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── videos/                   # 测试视频目录
│       └── test_video.mp4
├── models/                        # 模型文件
│   └── best.pt
└── results/                       # 预测结果
    ├── predict_20241110_140000/  # 图片预测结果
    │   ├── img1.jpg
    │   └── predict_stats.txt
    └── video_predict_20241110/   # 视频预测结果
        ├── video_tracked.mp4
        └── predict_stats.txt
```

## 性能优化建议

### 1. GPU 加速
```bash
--device 0 --half
```
使用 GPU 0 并启用半精度推理（FP16），可提升 2-3 倍速度。

### 2. 视频跳帧处理
```bash
--vid_stride 2
```
每隔 1 帧处理一次，可提升处理速度（适用于实时性要求不高的场景）。

### 3. 调整推理尺寸
```bash
--imgsz 512
```
使用较小的推理尺寸（如 512）可提升速度，但可能影响精度。

### 4. 批量处理优化
对于图片预测，将大量图片放在同一目录下，脚本会自动批量处理。

## 故障排除

### 问题 1：MinIO 连接失败

**错误信息：**
```
✗ 无法连接到MinIO服务器
```

**解决方法：**
1. 检查环境变量是否正确设置：
   ```bash
   echo $MINIO_ENDPOINT
   echo $MINIO_ACCESS_KEY
   ```
2. 测试 MinIO 连接：
   ```bash
   python minio_utils.py test-connection
   ```

### 问题 2：找不到输入文件

**错误信息：**
```
⚠ 警告: 在 xxx 中未找到图片文件
```

**解决方法：**
1. 检查 `--source` 路径是否正确
2. 对于图片，确保目录包含支持的格式：`.png, .jpg, .jpeg, .bmp, .tiff, .webp`
3. 对于视频，确保文件存在且格式正确

### 问题 3：GPU 内存不足

**错误信息：**
```
CUDA out of memory
```

**解决方法：**
1. 减小 `--imgsz` 参数（如 640 → 512）
2. 减小 `--batch` 参数（如果适用）
3. 使用 CPU：`--device cpu`

### 问题 4：视频编码问题

**错误信息：**
```
✗ 无法打开视频文件
```

**解决方法：**
1. 检查视频文件是否损坏
2. 尝试使用 ffmpeg 重新编码：
   ```bash
   ffmpeg -i input.mp4 -c:v libx264 -c:a aac output.mp4
   ```

## 与其他脚本的对比

| 功能 | image_predict.py | video_predict.py | predict.py (新) |
|------|-----------------|------------------|-----------------|
| 图片预测 | ✅ | ❌ | ✅ |
| 视频预测 | ❌ | ✅ | ✅ |
| 命令行参数 | ❌ | ❌ | ✅ |
| MinIO 支持 | ❌ | ❌ | ✅ |
| 进度显示 | ✅ | ✅ | ✅ |
| 性能统计 | ✅ | ✅ | ✅ |
| 视频跟踪 | ❌ | ✅ | ✅ |

## 注意事项

1. **模型兼容性**：支持 YOLOWorld 和标准 YOLO 模型
2. **路径格式**：Windows 和 Linux 路径格式都支持
3. **权限问题**：确保有输出目录的写入权限
4. **MinIO 配置**：使用 MinIO 时必须正确配置所有环境变量
5. **视频格式**：推荐使用 mp4 格式，编码为 H.264

## 更新日志

### v1.0.0 (2024-11-10)
- ✅ 合并图片和视频预测功能
- ✅ 添加完整的命令行参数支持
- ✅ 集成 MinIO 下载和上传功能
- ✅ 优化性能和用户体验
- ✅ 添加详细的统计信息输出

## 联系与支持

如有问题或建议，请提交 Issue 或联系开发团队。
