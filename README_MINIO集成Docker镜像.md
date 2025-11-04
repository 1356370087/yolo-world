# YOLO-World Docker + MinIO 集成指南

## 📋 目录
- [概述](#概述)
- [MinIO准备工作](#minio准备工作)
- [数据集准备](#数据集准备)
- [使用方法](#使用方法)
- [环境变量说明](#环境变量说明)
- [完整示例](#完整示例)
- [故障排查](#故障排查)

---

## 概述

集成MinIO后，YOLO-World Docker容器可以：
1. **自动下载**：容器启动时从MinIO下载数据集
2. **自动上传**：训练完成后自动上传结果到MinIO
3. **无需映射**：不再需要 `-v` 参数映射本地目录

### 工作流程

```
容器启动
    ↓
从MinIO下载数据集（data.yaml + train/val/test）
    ↓
执行训练
    ↓
训练完成后上传结果到MinIO
    ↓
容器退出
```

---

## MinIO准备工作

### 1. 安装MinIO（如果还没有）

#### 使用Docker快速部署MinIO

```bash
# 创建数据目录
mkdir -p ~/minio/data

# 启动MinIO服务器
docker run -d \
  --name minio \
  -p 9000:9000 \
  -p 9001:9001 \
  -e MINIO_ROOT_USER=admin \
  -e MINIO_ROOT_PASSWORD=admin123456 \
  -v ~/minio/data:/data \
  minio/minio server /data --console-address ":9001"
```

访问MinIO控制台：`http://localhost:9001`  
用户名：`admin`  
密码：`admin123456`

### 2. 创建存储桶

在MinIO控制台中创建一个桶，例如 `yolo-datasets`

### 3. 创建访问密钥

在MinIO控制台中创建访问密钥：
- Access Keys → Create New Access Key
- 记录下 `Access Key` 和 `Secret Key`

---

## 数据集准备

### MinIO中的数据集格式

支持两种格式：**压缩包模式**（推荐）和**目录模式**

#### 格式1：压缩包模式（推荐）⭐

直接上传.zip压缩包，容器会自动下载并解压：

```
yolo-datasets/                          # MinIO桶名
└── datasets/                           # 数据集根目录
    ├── military.zip                    # 项目1：军事目标检测（压缩包）
    ├── civilian.zip                    # 项目2：民用目标检测（压缩包）
    └── vehicle.zip                     # 项目3：车辆检测（压缩包）
```

**压缩包内部结构**（以military.zip为例）：
```
military.zip
├── data.yaml                           # 数据集配置文件
├── train/                              # 训练集
│   ├── images/
│   │   ├── img001.jpg
│   │   └── ...
│   └── labels/
│       ├── img001.txt
│       └── ...
├── val/                                # 验证集
│   ├── images/
│   └── labels/
└── test/                               # 测试集（可选）
    ├── images/
    └── labels/
```

**优点**：
- ✅ 上传方便（单个文件）
- ✅ 下载更快（单次下载）
- ✅ 节省存储空间（压缩）
- ✅ 便于版本管理

#### 格式2：目录模式

传统的目录结构上传方式：

```
yolo-datasets/                          # MinIO桶名
└── datasets/                           # 数据集根目录
    ├── military/                       # 项目1：军事目标检测
    │   ├── data.yaml                   # 数据集配置文件
    │   ├── train/                      # 训练集
    │   │   ├── images/
    │   │   │   ├── img001.jpg
    │   │   │   └── ...
    │   │   └── labels/
    │   │       ├── img001.txt
    │   │       └── ...
    │   ├── val/                        # 验证集
    │   │   ├── images/
    │   │   └── labels/
    │   └── test/                       # 测试集（可选）
    │       ├── images/
    │       └── labels/
    │
    └── civilian/                       # 项目2：民用目标检测
        ├── data.yaml
        ├── train/
        ├── val/
        └── test/
```

**优点**：
- ✅ 可以单独更新某个文件
- ✅ 适合增量更新

### data.yaml配置

上传到MinIO的 `data.yaml` 示例：

```yaml
# path字段会被自动修改，可以填任意值或留空
path: /workspace/yolo-world/data

# 训练、验证、测试集的相对路径
train: train
val: val
test: test

# 类别定义
names:
  0: tank
  1: aircraft
  2: ship
  3: vehicle
```

**重要说明**：
- `path` 字段在容器启动时会被自动修改为 `/workspace/yolo-world/data`
- `train`、`val`、`test` 是相对路径，相对于 `path`

### 上传数据集到MinIO

#### 方法1：使用MinIO控制台上传压缩包（推荐）⭐

**步骤1：准备压缩包**

在本地创建数据集压缩包：

```bash
# 假设你的数据集目录结构如下：
# my_dataset/
# ├── data.yaml
# ├── train/
# ├── val/
# └── test/

# 压缩数据集
cd /path/to/your/datasets
zip -r military.zip my_dataset/

# 或者在Windows PowerShell中
Compress-Archive -Path my_dataset\* -DestinationPath military.zip
```

**步骤2：上传到MinIO**

1. 访问MinIO控制台：`http://your-minio-server:9001`
2. 进入 `yolo-datasets` 桶
3. 创建目录：`datasets`（如果不存在）
4. 上传 `military.zip` 到 `datasets/` 目录
5. 最终路径：`yolo-datasets/datasets/military.zip`

**使用时的环境变量**：
```bash
MINIO_DATASET_PREFIX=datasets/military.zip  # 注意是.zip文件路径
```

---

#### 方法2：使用mc命令行工具上传压缩包

```bash
# 安装mc
wget https://dl.min.io/client/mc/release/linux-amd64/mc
chmod +x mc
sudo mv mc /usr/local/bin/

# 配置mc
mc alias set myminio http://your-minio-server:9000 your_access_key your_secret_key

# 压缩并上传数据集（Linux）
zip -r military.zip my_dataset/
mc cp military.zip myminio/yolo-datasets/datasets/military.zip

# 验证上传
mc ls myminio/yolo-datasets/datasets/
```

---

#### 方法3：使用Python脚本上传压缩包

```python
from minio import Minio
import zipfile
import os

# 初始化MinIO客户端
client = Minio(
    "your-minio-server:9000",
    access_key="your_access_key",
    secret_key="your_secret_key",
    secure=False
)

# 压缩数据集
def create_dataset_zip(dataset_dir, output_zip):
    """将数据集目录压缩成zip文件"""
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(dataset_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, dataset_dir)
                zipf.write(file_path, arcname)
                print(f"压缩: {arcname}")
    print(f"✓ 压缩完成: {output_zip}")

# 上传到MinIO
def upload_to_minio(local_file, bucket, object_name):
    """上传文件到MinIO"""
    client.fput_object(bucket, object_name, local_file)
    print(f"✓ 上传完成: {object_name}")

# 完整流程
dataset_dir = "./my_dataset"  # 你的数据集目录
zip_file = "military.zip"     # 临时zip文件
bucket = "yolo-datasets"
object_name = "datasets/military.zip"

# 1. 压缩
create_dataset_zip(dataset_dir, zip_file)

# 2. 上传
upload_to_minio(zip_file, bucket, object_name)

# 3. 清理临时文件（可选）
os.remove(zip_file)
print("✓ 已清理临时文件")
```

---

#### 方法4：使用MinIO控制台上传目录（传统方式）

适合目录模式，不推荐大数据集：

1. 访问MinIO控制台：`http://your-minio-server:9001`
2. 进入 `yolo-datasets` 桶
3. 创建目录：`datasets/military`
4. 上传 `data.yaml` 文件
5. 逐个上传 `train/`、`val/`、`test/` 目录

**使用时的环境变量**：
```bash
MINIO_DATASET_PREFIX=datasets/military  # 注意是目录路径，不带.zip
```

---

#### 方法5：使用Python脚本上传目录

```python
from minio import Minio
from pathlib import Path

client = Minio(
    "your-minio-server:9000",
    access_key="your_access_key",
    secret_key="your_secret_key",
    secure=False
)

# 递归上传目录
def upload_directory(local_dir, bucket, prefix):
    for file_path in Path(local_dir).rglob('*'):
        if file_path.is_file():
            relative_path = file_path.relative_to(local_dir)
            object_name = f"{prefix}/{relative_path}".replace('\\', '/')
            client.fput_object(bucket, object_name, str(file_path))
            print(f"上传: {object_name}")

# 上传数据集
upload_directory("./my_dataset", "yolo-datasets", "datasets/military")
```

---

### 两种模式的对比

| 特性 | 压缩包模式 | 目录模式 |
|------|-----------|---------|
| 上传速度 | ⚡ 快（单文件） | 🐢 慢（多文件） |
| 下载速度 | ⚡ 快（单次下载） | 🐢 慢（多次下载） |
| 存储空间 | 💾 小（压缩） | 💾 大（原始） |
| 更新便利性 | ⚠️ 需重新上传整个zip | ✅ 可单独更新文件 |
| 推荐场景 | 完整数据集交付 | 频繁增量更新 |

**推荐使用压缩包模式**，除非你需要频繁更新数据集中的个别文件。

---

## 使用方法

### 基本用法

```bash
docker run --gpus all --ipc=host \
  -e MINIO_ENDPOINT=minio.example.com:9000 \
  -e MINIO_ACCESS_KEY=your_access_key \
  -e MINIO_SECRET_KEY=your_secret_key \
  -e MINIO_BUCKET=yolo-datasets \
  -e MINIO_DATASET_PREFIX=datasets/military \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300 \
  --batch 16 \
  --device 0
```

### 对比：本地映射 vs MinIO模式

#### 传统本地映射模式
```bash
# 优点：不需要上传下载，速度快
# 缺点：需要本地有数据，不便于分布式训练

docker run --gpus all --ipc=host \
  -v /local/data:/workspace/yolo-world/data \        # 需要映射
  -v /local/runs:/workspace/yolo-world/runs \        # 需要映射
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300
```

#### MinIO模式
```bash
# 优点：数据集中管理，便于分布式训练，结果自动保存
# 缺点：首次下载需要时间

docker run --gpus all --ipc=host \
  -e MINIO_ENDPOINT=minio.example.com:9000 \         # MinIO配置
  -e MINIO_ACCESS_KEY=your_access_key \              # MinIO配置
  -e MINIO_SECRET_KEY=your_secret_key \              # MinIO配置
  -e MINIO_BUCKET=yolo-datasets \                    # MinIO配置
  -e MINIO_DATASET_PREFIX=datasets/military \        # 数据集路径
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \      # 固定路径
  --epochs 300
```

---

## 环境变量说明

### 必需的环境变量

| 变量名 | 说明 | 示例 |
|--------|------|------|
| `MINIO_ENDPOINT` | MinIO服务器地址（不含http://） | `minio.example.com:9000` |
| `MINIO_ACCESS_KEY` | MinIO访问密钥 | `your_access_key` |
| `MINIO_SECRET_KEY` | MinIO密钥 | `your_secret_key` |
| `MINIO_BUCKET` | MinIO桶名称 | `yolo-datasets` |
| `MINIO_DATASET_PREFIX` | 数据集在MinIO中的前缀路径 | `datasets/military` |

### 可选的环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `MINIO_SECURE` | 是否使用HTTPS | `false` |
| `MINIO_RESULTS_PREFIX` | 训练结果在MinIO中的保存路径 | `training_results/时间戳` |
| `MINIO_ENABLED` | 强制启用/禁用MinIO | 自动检测 |

### 使用环境变量的方式

#### 方式1：命令行传递（推荐）

```bash
docker run --gpus all \
  -e MINIO_ENDPOINT=... \
  -e MINIO_ACCESS_KEY=... \
  -e MINIO_SECRET_KEY=... \
  yolo-world:latest --script train ...
```

#### 方式2：使用环境变量文件

```bash
# 创建env文件
cat > minio.env << EOF
MINIO_ENDPOINT=minio.example.com:9000
MINIO_ACCESS_KEY=your_access_key
MINIO_SECRET_KEY=your_secret_key
MINIO_BUCKET=yolo-datasets
MINIO_DATASET_PREFIX=datasets/military
MINIO_RESULTS_PREFIX=results/military/exp1
EOF

# 使用env文件启动
docker run --gpus all --env-file minio.env \
  yolo-world:latest --script train ...
```

#### 方式3：在Docker Compose中使用

```yaml
version: '3.8'
services:
  yolo-world:
    image: yolo-world:latest
    environment:
      - MINIO_ENDPOINT=minio.example.com:9000
      - MINIO_ACCESS_KEY=your_access_key
      - MINIO_SECRET_KEY=your_secret_key
      - MINIO_BUCKET=yolo-datasets
      - MINIO_DATASET_PREFIX=datasets/military
    command: >
      --script train
      --model yolov8x-worldv2.pt
      --data /workspace/yolo-world/data/data.yaml
      --epochs 300
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

---

## 完整示例

### 场景1：单GPU训练（压缩包模式）⭐

```bash
docker run --gpus all --ipc=host \
  -e MINIO_ENDPOINT=192.168.1.100:9000 \
  -e MINIO_ACCESS_KEY=minioadmin \
  -e MINIO_SECRET_KEY=minioadmin \
  -e MINIO_BUCKET=yolo-datasets \
  -e MINIO_DATASET_PREFIX=datasets/military.zip \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300 \
  --batch 16 \
  --device 0
```

**注意**：`MINIO_DATASET_PREFIX` 以 `.zip` 结尾时自动识别为压缩包模式

### 场景1b：单GPU训练（目录模式）

```bash
docker run --gpus all --ipc=host \
  -e MINIO_ENDPOINT=192.168.1.100:9000 \
  -e MINIO_ACCESS_KEY=minioadmin \
  -e MINIO_SECRET_KEY=minioadmin \
  -e MINIO_BUCKET=yolo-datasets \
  -e MINIO_DATASET_PREFIX=datasets/military \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300 \
  --batch 16 \
  --device 0
```

**注意**：`MINIO_DATASET_PREFIX` 不以 `.zip` 结尾时使用目录模式

### 场景2：多GPU训练 + 自定义结果路径（压缩包）

```bash
docker run --gpus '"device=0,1,2,3"' --ipc=host \
  -e MINIO_ENDPOINT=192.168.1.100:9000 \
  -e MINIO_ACCESS_KEY=minioadmin \
  -e MINIO_SECRET_KEY=minioadmin \
  -e MINIO_BUCKET=yolo-datasets \
  -e MINIO_DATASET_PREFIX=datasets/military.zip \
  -e MINIO_RESULTS_PREFIX=results/military/yolov8x_exp1 \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300 \
  --batch 64 \
  --device 0,1,2,3
```

### 场景3：后台运行 + 查看日志（压缩包）

```bash
# 启动后台训练
docker run -d --gpus all --ipc=host \
  --name yolo-train-military \
  -e MINIO_ENDPOINT=192.168.1.100:9000 \
  -e MINIO_ACCESS_KEY=minioadmin \
  -e MINIO_SECRET_KEY=minioadmin \
  -e MINIO_BUCKET=yolo-datasets \
  -e MINIO_DATASET_PREFIX=datasets/military.zip \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300

# 查看实时日志
docker logs -f yolo-train-military

# 停止训练
docker stop yolo-train-military

# 删除容器
docker rm yolo-train-military
```

### 场景4：使用HTTPS连接MinIO（压缩包）

```bash
docker run --gpus all --ipc=host \
  -e MINIO_ENDPOINT=minio.example.com:9000 \
  -e MINIO_ACCESS_KEY=your_access_key \
  -e MINIO_SECRET_KEY=your_secret_key \
  -e MINIO_BUCKET=yolo-datasets \
  -e MINIO_DATASET_PREFIX=datasets/military.zip \
  -e MINIO_SECURE=true \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300
```

### 场景5：知识蒸馏训练（压缩包）

```bash
docker run --gpus all --ipc=host \
  -e MINIO_ENDPOINT=192.168.1.100:9000 \
  -e MINIO_ACCESS_KEY=minioadmin \
  -e MINIO_SECRET_KEY=minioadmin \
  -e MINIO_BUCKET=yolo-datasets \
  -e MINIO_DATASET_PREFIX=datasets/military.zip \
  yolo-world:latest \
  --script distill \
  --teacher yolov8x-worldv2.pt \
  --student yolov8s-worldv2 \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300
```

### 场景6：测试MinIO连接

```bash
docker run --rm \
  -e MINIO_ENDPOINT=192.168.1.100:9000 \
  -e MINIO_ACCESS_KEY=minioadmin \
  -e MINIO_SECRET_KEY=minioadmin \
  -e MINIO_BUCKET=yolo-datasets \
  yolo-world:latest \
  --script test-minio
```

### 场景7：混合模式（MinIO + 本地映射）

```bash
# 禁用MinIO，使用本地映射
docker run --gpus all --ipc=host \
  -v /local/data:/workspace/yolo-world/data \
  -v /local/runs:/workspace/yolo-world/runs \
  -e MINIO_ENABLED=false \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300
```

---

## 故障排查

### 问题1：无法连接到MinIO服务器

**症状**：
```
错误: 无法连接到MinIO服务器: ...
```

**解决方案**：
1. 检查MinIO服务器是否运行：
   ```bash
   curl http://your-minio-server:9000/minio/health/live
   ```

2. 检查网络连接：
   ```bash
   ping your-minio-server
   telnet your-minio-server 9000
   ```

3. 检查防火墙设置

4. 如果MinIO和Docker在同一台机器上，使用宿主机IP而不是localhost

### 问题2：data.yaml下载失败

**症状**：
```
✗ 下载失败 datasets/military/data.yaml: ...
```

**解决方案**：
1. 检查 `MINIO_DATASET_PREFIX` 是否正确
2. 在MinIO控制台中确认文件存在
3. 检查MinIO权限设置

### 问题3：数据集下载很慢

**症状**：
下载速度很慢，长时间无响应

**解决方案**：
1. 检查网络带宽
2. 考虑将MinIO部署在靠近训练服务器的位置
3. 使用本地MinIO服务器
4. 对于大数据集，考虑使用混合模式（首次本地准备，后续使用MinIO）

### 问题4：训练结果上传失败

**症状**：
```
✗ 训练结果上传失败: ...
```

**解决方案**：
1. 检查MinIO存储空间是否充足
2. 检查写入权限
3. 查看详细错误信息

### 问题5：训练失败但仍然尝试上传

**说明**：
只有训练成功完成（退出码为0）时才会上传结果

**检查训练退出码**：
```bash
docker logs your-container-name
# 查看最后的退出状态
```

### 问题6：MinIO环境变量未生效

**解决方案**：
确保环境变量语法正确：
```bash
# 正确
-e MINIO_ENDPOINT=minio.example.com:9000

# 错误（缺少-e）
MINIO_ENDPOINT=minio.example.com:9000
```

使用 `docker inspect` 检查环境变量：
```bash
docker inspect your-container-name | grep -A 10 Env
```

---

## 高级用法

### 1. 使用docker-compose管理多个训练任务

创建 `docker-compose.yml`：

```yaml
version: '3.8'

services:
  train-military:
    image: yolo-world:latest
    environment:
      MINIO_ENDPOINT: 192.168.1.100:9000
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
      MINIO_BUCKET: yolo-datasets
      MINIO_DATASET_PREFIX: datasets/military
      MINIO_RESULTS_PREFIX: results/military/exp1
    command: >
      --script train
      --model yolov8x-worldv2.pt
      --data /workspace/yolo-world/data/data.yaml
      --epochs 300
      --device 0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ['0']
              capabilities: [gpu]
  
  train-civilian:
    image: yolo-world:latest
    environment:
      MINIO_ENDPOINT: 192.168.1.100:9000
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
      MINIO_BUCKET: yolo-datasets
      MINIO_DATASET_PREFIX: datasets/civilian
      MINIO_RESULTS_PREFIX: results/civilian/exp1
    command: >
      --script train
      --model yolov8x-worldv2.pt
      --data /workspace/yolo-world/data/data.yaml
      --epochs 300
      --device 0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ['1']
              capabilities: [gpu]
```

启动：
```bash
docker-compose up -d
```

### 2. 批量训练脚本

创建 `batch_train.sh`：

```bash
#!/bin/bash

DATASETS=("military" "civilian" "vehicle")
MODELS=("yolov8s-worldv2.pt" "yolov8m-worldv2.pt" "yolov8x-worldv2.pt")

for dataset in "${DATASETS[@]}"; do
    for model in "${MODELS[@]}"; do
        echo "训练: $dataset with $model"
        
        docker run --gpus all --ipc=host \
          -e MINIO_ENDPOINT=192.168.1.100:9000 \
          -e MINIO_ACCESS_KEY=minioadmin \
          -e MINIO_SECRET_KEY=minioadmin \
          -e MINIO_BUCKET=yolo-datasets \
          -e MINIO_DATASET_PREFIX=datasets/$dataset \
          -e MINIO_RESULTS_PREFIX=results/$dataset/$model \
          yolo-world:latest \
          --script train \
          --model $model \
          --data /workspace/yolo-world/data/data.yaml \
          --epochs 100
    done
done
```

---

## 总结

### MinIO模式的优势

✅ **集中管理**：数据集统一存储在MinIO服务器  
✅ **便于分享**：团队成员可以轻松访问相同的数据集  
✅ **分布式友好**：多台训练机器可以从同一个MinIO获取数据  
✅ **自动化**：无需手动复制数据集和收集结果  
✅ **版本控制**：可以在MinIO中管理不同版本的数据集  

### 何时使用MinIO模式

- 📊 多人协作训练
- 🌐 分布式训练环境
- 💾 数据集需要集中管理
- 🔄 需要频繁切换不同数据集

### 何时使用本地映射模式

- 🚀 追求极致训练速度（避免下载时间）
- 💻 单机训练
- 📁 数据集已在本地
- 🔒 数据安全要求高（不能上传到服务器）

---

## 相关资源

- [MinIO官方文档](https://min.io/docs/minio/linux/index.html)
- [YOLO-World官方文档](https://docs.ultralytics.com)
- [Docker文档](https://docs.docker.com)

---

**祝训练顺利！** 🚀

如有问题，请参考 [README_Docker镜像运行.md](README_Docker镜像运行.md) 获取更多Docker使用信息。

