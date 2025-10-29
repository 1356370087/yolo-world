# YOLO-World Docker 使用指南

## 📌 重要概念：路径映射

### 容器内路径 vs 宿主机路径

Docker容器有自己独立的文件系统，需要通过 `-v` 参数将宿主机目录映射到容器内：

```bash
-v <宿主机路径>:<容器内路径>
```

**您的项目配置：**
- **宿主机路径**：`/home/zhz/workspace/python/yolo-world`（您服务器上的实际位置）
- **容器内路径**：`/workspace/yolo-world`（容器内固定的路径）

### 示例说明

```bash
docker run --gpus all \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  yolo-world:latest --script train --data /workspace/yolo-world/data/data.yaml
```

**解释：**
1. `-v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data`
   - 将宿主机的 `/home/zhz/workspace/python/yolo-world/data` 映射到容器的 `/workspace/yolo-world/data`
   
2. `--data /workspace/yolo-world/data/data.yaml`
   - 这是**容器内**的路径，程序在容器内运行时使用这个路径
   - 实际读取的是宿主机的 `/home/zhz/workspace/python/yolo-world/data/data.yaml` 文件

## 🚀 快速开始

### 1. 查看帮助

```bash
docker run --rm yolo-world:latest
```

### 2. 运行训练

```bash
docker run --gpus all --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300 \
  --batch 16 \
  --device 0
```

## 📝 完整使用示例

### 模型训练

```bash
docker run --gpus all --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300 \
  --batch 16 \
  --imgsz 640 \
  --device 0 \
  --workers 8 \
  --optimizer SGD
```

### 知识蒸馏

```bash
docker run --gpus all --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script distill \
  --teacher /workspace/yolo-world/runs/detect/train2/weights/best.pt \
  --student yolov8s-worldv2 \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300 \
  --batch 16 \
  --device 0 \
  --cache false \
  --pretrained /workspace/yolo-world/yolov8s-worldv2.pt
```

### 模型评估

```bash
docker run --gpus all --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script validate \
  --model /workspace/yolo-world/runs/detect/train/weights/best.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --batch 16 \
  --device 0
```

### 交互式模式

进入容器内部进行调试或手动操作：

```bash
docker run -it --gpus all --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script bash
```

进入后可以手动执行：
```bash
# 在容器内
python train.py --mode cmd --model yolov8x-worldv2.pt --data data.yaml
python get_map.py --mode cmd --model runs/detect/train/weights/best.pt
```

## 🔧 高级用法

### 后台运行训练

```bash
# 启动后台训练
docker run -d --gpus all --ipc=host \
  --name yolo-world-training \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300

# 查看实时日志
docker logs -f yolo-world-training

# 停止训练
docker stop yolo-world-training

# 删除容器
docker rm yolo-world-training
```

### 多GPU训练

```bash
docker run --gpus '"device=0,1,2,3"' --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --device 0,1,2,3 \
  --batch 64
```

### CPU模式

如果没有GPU或想用CPU测试：

```bash
docker run --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --device cpu \
  --batch 8 \
  --epochs 10
```

## 📂 目录结构

确保您的项目结构如下：

```
/home/zhz/workspace/python/yolo-world/
├── Dockerfile
├── entrypoint.sh
├── train.py
├── train_distillation.py
├── get_map.py
├── predict.py (可选)
├── demo.py (可选)
├── data/
│   ├── data.yaml
│   ├── train/
│   ├── val/
│   └── test/
├── weights/
│   └── teacher.pt (用于知识蒸馏)
└── runs/
    └── (训练输出将保存在这里)
```

## ⚙️ 环境要求

### 必需
- Docker >= 19.03
- NVIDIA Container Toolkit (用于GPU)
- NVIDIA GPU 驱动 >= 450.80.02

### 安装 NVIDIA Container Toolkit

```bash
# 添加仓库
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# 安装
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 配置Docker
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 测试
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

## 🛠️ 常见问题

### 1. GPU不可用

**症状**：`torch.cuda.is_available()` 返回 False

**解决**：
- 确认已安装 nvidia-container-toolkit
- 使用 `--gpus all` 参数启动容器
- 检查：`docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi`

### 2. 数据找不到

**症状**：FileNotFoundError: data.yaml not found

**解决**：
- 检查 volume 挂载是否正确
- 确认宿主机路径存在：`ls /home/zhz/workspace/python/yolo-world/data`
- 使用容器内路径：`/workspace/yolo-world/data/data.yaml`（不是宿主机路径）

### 3. 权限问题

**症状**：容器创建的文件在宿主机上无法删除，或出现 Permission denied

**原因**：容器内用户的UID/GID与宿主机不匹配

**最佳解决方案**：重新构建镜像，匹配宿主机用户
```bash
# 查看zhz用户的UID和GID
id zhz

# 使用匹配的UID/GID重新构建镜像
docker build --build-arg USER_ID=$(id -u zhz) --build-arg GROUP_ID=$(id -g zhz) -t yolo-world:latest .
```

**临时解决方案**：修改文件权限（不推荐）
```bash
# 将容器创建的文件所有权改回zhz用户
sudo chown -R zhz:zhz /home/zhz/workspace/python/yolo-world/runs
sudo chown -R zhz:zhz /home/zhz/workspace/python/yolo-world/data

# 或者修改为所有人可读写（安全风险）
sudo chmod -R 777 /home/zhz/workspace/python/yolo-world/runs
```

### 4. 查看容器日志

```bash
# 列出所有容器
docker ps -a

# 查看日志
docker logs <container_name>

# 实时查看日志
docker logs -f <container_name>
```

## 📊 参数说明

### train 脚本参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --model | 模型名称或路径 | yolov8x-worldv2.pt |
| --data | 数据集配置文件 | data.yaml |
| --epochs | 训练轮次 | 500 |
| --batch | 批量大小 | 16 |
| --imgsz | 图像尺寸 | 640 |
| --device | 设备(0,1,2,3 或 cpu) | 0 |
| --workers | 数据加载线程数 | 8 |
| --optimizer | 优化器(SGD/Adam/AdamW) | SGD |

### distill 脚本参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --teacher | 教师模型路径 | **必需** |
| --student | 学生模型 | yolov8s-worldv2 |
| --alpha_feature | 特征蒸馏权重 | 2.0 |
| --alpha_response | 响应蒸馏权重 | 1.0 |
| --temperature | 蒸馏温度 | 3.0 |

### validate 脚本参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --model | 模型路径 | **必需** |
| --data | 数据集配置文件 | data.yaml |
| --batch | 批量大小 | 16 |
| --device | 设备 | 0 |
| --conf | 置信度阈值 | 0.001 |
| --iou | NMS IoU阈值 | 0.6 |

## 💡 最佳实践

1. **使用 `--ipc=host`**：提升多进程性能
2. **合理设置 batch size**：根据GPU显存调整
3. **数据存储在SSD**：加快数据读取速度
4. **后台运行长时间训练**：使用 `-d` 参数
5. **定期查看日志**：`docker logs -f <container>`

---

**祝训练顺利！** 🚀

如有问题，请参考 [DOCKER_GPU_SETUP.md](DOCKER_GPU_SETUP.md) 获取更多GPU配置信息。

