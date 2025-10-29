# YOLO-World Docker 快速参考

## 🔑 关键理解

### 路径映射关系

```
宿主机路径                                    容器内路径
/home/zhz/workspace/python/yolo-world/data  →  /workspace/yolo-world/data
/home/zhz/workspace/python/yolo-world/runs  →  /workspace/yolo-world/runs
```

**重要**：在Docker命令中使用**容器内路径**（右侧），Docker会自动映射到宿主机路径（左侧）。

## ⚡ 快速命令

### 构建镜像
```bash
cd /home/zhz/workspace/python/yolo-world

# 默认构建
docker build -t yolo-world:latest .

```

### 查看帮助
```bash
docker run --rm yolo-world:latest
```

### 训练模型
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

### 知识蒸馏
```bash
docker run --gpus all --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script distill \
  --teacher /workspace/yolo-world/weights/teacher.pt \
  --student yolov8s-worldv2 \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300
```

### 模型评估
```bash
docker run --gpus all --ipc=host \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script validate \
  --model /workspace/yolo-world/runs/detect/train/weights/best.pt \
  --data /workspace/yolo-world/data/data.yaml
```

### 后台训练
```bash
# 启动
docker run -d --gpus all --ipc=host \
  --name yolo-training \
  -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
  -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
  yolo-world:latest \
  --script train \
  --model yolov8x-worldv2.pt \
  --data /workspace/yolo-world/data/data.yaml \
  --epochs 300

# 查看日志
docker logs -f yolo-training

# 停止
docker stop yolo-training && docker rm yolo-training
```

## 🎯 命令格式

```bash
docker run [Docker选项] yolo-world:latest --script <脚本> [脚本参数]
```

### Docker选项
- `--gpus all` - 使用所有GPU
- `--gpus '"device=0,1"'` - 使用指定GPU
- `--ipc=host` - 共享内存（推荐）
- `-v 宿主机路径:容器路径` - 目录挂载
- `-d` - 后台运行
- `-it` - 交互式运行
- `--name 名称` - 容器名称

### 可用脚本
- `train` - 模型训练
- `distill` - 知识蒸馏
- `validate` - 模型评估  
- `bash` - 交互模式
- `help` - 帮助信息

## 📋 常用参数

### 训练参数
```
--model yolov8x-worldv2.pt
--data /workspace/yolo-world/data/data.yaml
--epochs 300
--batch 16
--imgsz 640
--device 0
--workers 8
--optimizer SGD
--lr0 0.01
```

### 蒸馏参数
```
--teacher /workspace/yolo-world/weights/teacher.pt
--student yolov8s-worldv2
--data /workspace/yolo-world/data/data.yaml
--epochs 300
--alpha_feature 2.0
--alpha_response 1.0
--temperature 3.0
```

### 评估参数
```
--model /workspace/yolo-world/runs/detect/train/weights/best.pt
--data /workspace/yolo-world/data/data.yaml
--batch 16
--device 0
--conf 0.001
--iou 0.6
```

## 🔍 故障排查

### GPU不可用
```bash
# 检查
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# 如果失败，安装nvidia-container-toolkit
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 数据找不到
```bash
# 检查宿主机路径
ls /home/zhz/workspace/python/yolo-world/data

# 检查data.yaml
cat /home/zhz/workspace/python/yolo-world/data/data.yaml

# 确保使用容器内路径
--data /workspace/yolo-world/data/data.yaml  # 正确 ✓
--data /home/zhz/workspace/python/yolo-world/data/data.yaml  # 错误 ✗
```

## 📚 更多信息

- **详细使用指南**：[DOCKER_USAGE.md](README_Docker镜像运行.md)
- **GPU配置详解**：[DOCKER_GPU_SETUP.md](DOCKER_GPU_SETUP.md)
- **完整文档**：[DOCKER_README.md](DOCKER_README.md)

