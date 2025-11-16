# YOLO-World 模型精度评估 - MinIO 集成使用指南

## 概述

更新后的 YOLO-World Docker 镜像现在支持完全的 MinIO 集成模式进行模型精度评估（validate）。模型权重和数据集都可以从 MinIO 或 HTTP URL 自动下载，无需手动目录映射。

## 主要改进

### 1. 自动模型下载

`get_map.py` 现在支持以下三种模型路径格式：

- **HTTP/HTTPS URL**: 从 Web 服务器下载模型
- **MinIO 对象路径**: 从 MinIO 对象存储下载模型  
- **本地文件路径**: 使用容器内或映射的本地文件

### 2. 数据集自动下载

与训练模式一样，验证模式也支持从 MinIO 自动下载数据集（支持 .zip 压缩包和目录格式）。

### 3. 无需目录映射

使用 MinIO 模式时，不再需要使用 `-v` 参数映射本地目录。

## 使用方法

### 方式一：MinIO 模式（推荐）

#### 完整示例

```bash
docker run --rm --gpus all --ipc=host \
  -e MINIO_ENDPOINT=172.22.121.109:9000 \
  -e MINIO_ACCESS_KEY=minio \
  -e MINIO_SECRET_KEY=minio123456 \
  -e MINIO_BUCKET=underwater \
  -e MINIO_DATASET_PREFIX=file/2025/11/04/1762228632577_military.zip \
  yolo-world:latest \
  --script validate \
  --model http://172.22.121.109:9000/underwater/training_results/20251105_005403/detect/train/weights/best.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --batch 16 \
  --device 0
```

#### 参数说明

##### 环境变量（-e 参数）

| 环境变量 | 必需 | 说明 | 示例 |
|---------|------|------|------|
| MINIO_ENDPOINT | 是 | MinIO 服务器地址和端口 | 172.22.121.109:9000 |
| MINIO_ACCESS_KEY | 是 | MinIO 访问密钥 | minio |
| MINIO_SECRET_KEY | 是 | MinIO 密钥 | minio123456 |
| MINIO_BUCKET | 是 | MinIO 桶名称 | underwater |
| MINIO_DATASET_PREFIX | 是 | 数据集在 MinIO 中的路径 | file/2025/11/04/xxx.zip |
| MINIO_SECURE | 否 | 是否使用 HTTPS | true/false (默认 false) |

##### 脚本参数（--script validate 之后）

| 参数 | 必需 | 说明 | 示例 |
|------|------|------|------|
| --model | 是 | 模型路径（支持 HTTP URL、MinIO 路径、本地路径） | http://xxx/best.pt |
| --data | 是 | 数据集配置文件路径（容器内路径） | /workspace/yolo-world/data/data.yaml |
| --batch | 否 | 批量大小 | 16 (默认) |
| --device | 否 | GPU 设备编号 | 0 (默认) |
| --imgsz | 否 | 图像尺寸 | 640 (默认) |
| --workers | 否 | 数据加载线程数 | 8 (默认) |
| --conf | 否 | 置信度阈值 | 0.001 (默认) |
| --iou | 否 | NMS IoU 阈值 | 0.6 (默认) |

### 方式二：传统目录映射模式

如果不想使用 MinIO，仍然可以使用传统的目录映射方式：

```bash
docker run --gpus all --ipc=host \
  -v /path/to/your/data:/workspace/yolo-world/data \
  -v /path/to/your/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script validate \
  --model /workspace/yolo-world/runs/detect/train/weights/best.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --batch 16 \
  --device 0
```

## 执行流程

### MinIO 模式执行流程

1. **启动容器**：Docker 启动容器并传入 MinIO 环境变量
2. **下载数据集**：entrypoint.sh 检测到 MinIO 配置，自动从 MinIO 下载数据集到 `/workspace/yolo-world/data`
3. **下载模型**：get_map.py 检测到模型路径是 HTTP URL，自动下载到 `/workspace/yolo-world/weights`
4. **加载模型**：使用下载的模型文件初始化 YOLO 模型
5. **执行验证**：在验证集上评估模型性能
6. **输出结果**：在控制台打印精度指标（mAP、Precision、Recall 等）

## 模型路径格式支持

### 1. HTTP/HTTPS URL（推荐用于 MinIO）

```bash
--model http://172.22.121.109:9000/underwater/training_results/.../best.pt
```

**特点**：
- 直接从 MinIO 的 HTTP 接口下载
- 支持断点续传和进度显示
- 自动保存到 `/workspace/yolo-world/weights` 目录

### 2. MinIO 对象路径

```bash
--model training_results/20251105_005403/detect/train/weights/best.pt
```

**特点**：
- 使用 MinIO 客户端 API 下载
- 需要配置 MinIO 环境变量
- 如果本地不存在且检测到 MinIO 配置，会自动尝试下载

### 3. 本地文件路径

```bash
--model /workspace/yolo-world/weights/best.pt
```

**特点**：
- 直接使用容器内的文件
- 需要提前通过 `-v` 映射或其他方式放入容器

### 4. 预训练模型名称

```bash
--model yolov8n.pt
```

**特点**：
- YOLO 会自动从官方源下载
- 适用于使用官方预训练模型进行验证

## 高级用法

### 1. 指定多个 GPU

```bash
docker run --rm --gpus '"device=0,1"' --ipc=host \
  -e MINIO_ENDPOINT=... \
  ... \
  --script validate \
  --model http://... \
  --device 0,1
```

### 2. 保存验证结果

```bash
--script validate \
  --model http://... \
  --save_json \
  --save_txt \
  --plots
```

### 3. 调整验证参数

```bash
--script validate \
  --model http://... \
  --conf 0.25 \
  --iou 0.7 \
  --max_det 500 \
  --half  # 使用 FP16 半精度
```

## 构建镜像

使用更新后的 Dockerfile 构建镜像：

```bash
docker build -t yolo-world:latest .
```

## 验证输出示例

```
================================================================================
                          使用命令行参数模式
================================================================================
                      开始模型精度评估 (Model Validation)
================================================================================

原始模型路径: http://172.22.121.109:9000/underwater/training_results/.../best.pt

正在从URL下载模型: http://172.22.121.109:9000/underwater/...
  下载进度: 100.0% (524288000/524288000 bytes)
✓ 模型下载完成: /workspace/yolo-world/weights/best.pt

实际模型路径: /workspace/yolo-world/weights/best.pt
数据配置: /workspace/yolo-world/data/data.yaml
批量大小: 16
...

正在加载模型...
模型加载完成!

开始验证集评估...

================================================================================
                       精度评估结果总结 (Validation Results Summary)
================================================================================

类别数量: 5

所有类别平均精度 (All Classes Average):
  mAP@0.5      = 0.8523
  mAP@0.5:0.95 = 0.6234
  Precision    = 0.7854
  Recall       = 0.8123

各类别精度 (Per-Class Results):
--------------------------------------------------------------------------------
类别ID     mAP@0.5      mAP@0.5:0.95    Precision    Recall      
--------------------------------------------------------------------------------
0          0.8234       0.6123          0.7654       0.8012      
1          0.8756       0.6445          0.8123       0.8234      
...

================================================================================
                              精度评估完成!
================================================================================
```

## 常见问题

### Q1: 命令中 `-e` 参数位置错误

**错误示例**：
```bash
docker run yolo-world:latest --script validate -e MINIO_ENDPOINT=...
```

**正确示例**：
```bash
docker run -e MINIO_ENDPOINT=... yolo-world:latest --script validate
```

**说明**：环境变量 `-e` 必须在镜像名称之前。

### Q2: 模型下载失败

**检查项**：
1. 确认 URL 可访问（可在浏览器中测试）
2. 检查 MinIO 权限设置
3. 确认网络连接正常
4. 查看容器日志了解详细错误

### Q3: 数据集下载失败

**检查项**：
1. 确认 MINIO_DATASET_PREFIX 路径正确
2. 检查 MinIO 凭证是否有效
3. 确认桶（bucket）存在且有访问权限
4. 验证数据集格式（.zip 压缩包或目录）

### Q4: GPU 不可用

**解决方法**：
```bash
# 检查 NVIDIA Docker 支持
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# 如果失败，安装 nvidia-container-toolkit
```

## 技术实现细节

### 代码修改清单

1. **get_map.py**：
   - 新增 `download_model_from_url()` 函数 - 从 HTTP URL 下载模型
   - 新增 `download_model_from_minio()` 函数 - 从 MinIO 下载模型
   - 新增 `prepare_model_path()` 函数 - 智能处理模型路径
   - 修改 `val_with_cmd()` 函数 - 在加载模型前调用 `prepare_model_path()`

2. **Dockerfile**：
   - 创建 `/workspace/yolo-world/weights` 目录
   - 添加 MinIO 模式验证的使用示例

3. **entrypoint.sh**：
   - validate 分支已支持 MinIO 数据集下载
   - 添加 MinIO 模式验证的帮助文档

### 依赖包

- `requests`: HTTP 下载支持（已在 Dockerfile 中安装）
- `minio`: MinIO 客户端（已在 Dockerfile 中安装）
- `urllib3`: HTTP 连接管理（已在 Dockerfile 中安装）

## 与训练模式的一致性

验证模式现在与训练模式保持一致：

| 特性 | 训练模式 (train) | 验证模式 (validate) |
|------|-----------------|---------------------|
| MinIO 数据集下载 | ✅ 支持 | ✅ 支持 |
| MinIO 模型下载 | ✅ 支持 | ✅ 支持 |
| HTTP URL 下载 | ✅ 支持 | ✅ 支持 |
| 无需目录映射 | ✅ 支持 | ✅ 支持 |
| 结果上传 MinIO | ✅ 支持 | ⚠️ 暂不支持* |

*注：验证模式主要是评估精度，通常不需要上传结果。如有需要可手动添加。

## 总结

更新后的镜像使模型精度评估变得更加便捷：

✅ **无需手动准备**: 数据集和模型都自动从 MinIO 下载  
✅ **命令简洁**: 不需要复杂的 `-v` 目录映射  
✅ **灵活部署**: 支持多种模型路径格式  
✅ **与训练一致**: 训练和验证使用相同的工作流程  

这使得在容器化环境中进行模型评估更加高效和自动化！

