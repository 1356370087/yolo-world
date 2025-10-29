# YOLO-World Docker镜像
# 将完整项目打包，提供统一入口点执行训练、知识蒸馏和精度评估

# 使用PyTorch CUDA基础镜像（devel版本包含完整的CUDA工具链）
FROM pytorch/pytorch:2.5.0-cuda12.1-cudnn9-devel

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    MKL_THREADING_LAYER=GNU \
    OMP_NUM_THREADS=1 \
    DEBIAN_FRONTEND=noninteractive \
    YOLO_WORLD_HOME=/workspace/yolo-world \
    # CUDA/cuDNN 相关环境变量
    TORCH_CUDNN_V8_API_ENABLED=1 \
    CUDNN_FRONTEND_ATTN_DP_WORKSPACE_LIMIT=0 \
    # 禁用某些可能不兼容的 cuDNN 优化
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 设置工作目录
WORKDIR /workspace/yolo-world

# 安装系统依赖
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    git \
    zip \
    unzip \
    wget \
    curl \
    htop \
    vim \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ca-certificates && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# 复制项目文件到容器中
COPY . /workspace/yolo-world

# 安装Python依赖
# 注意: requirements.txt中的某些包可能需要根据实际情况调整
RUN pip install --upgrade pip && \
    pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install ultralytics && \
    # 安装项目基础依赖 \
    pip install \
    albumentations \
    opencv-python-headless \
    numpy \
    Pillow \
    PyYAML \
    scipy \
    matplotlib \
    scikit-learn \
    Requests \
    psutil \
    pytest && \
    # 清理缓存 \
    rm -rf ~/.cache/pip

# 创建数据和输出目录, 用于volume挂载
RUN mkdir -p /workspace/yolo-world/data \
    /workspace/yolo-world/runs

# 设置脚本执行权限
RUN chmod +x /workspace/yolo-world/*.py && \
    chmod +x /workspace/yolo-world/entrypoint.sh

# 暴露端口（如需要Web界面或API）
EXPOSE 8080

# 设置入口点 - 统一的命令行接口
ENTRYPOINT ["/workspace/yolo-world/entrypoint.sh"]

# 默认显示帮助信息
CMD ["--script", "help"]

# ===========================================================================================
# 使用示例 (Usage Examples)
# ===========================================================================================
# 注意：镜像使用统一的入口点，通过 --script 参数选择执行的任务
# 
# 基本语法：
# docker run [docker-options] yolo-world:latest --script <SCRIPT> [script-options]
# 
# 可用的脚本：
#   train      - 模型训练
#   distill    - 知识蒸馏训练
#   validate   - 模型精度评估
#   bash       - 进入交互式bash
#   help       - 显示帮助信息
# ===========================================================================================

# 1. 构建镜像 (Build Image)
# 
# 方式1：使用默认用户 (UID=1000, GID=1000)
# docker build -t yolo-world:latest .
#
# 方式2：指定与宿主机zhz用户匹配的UID和GID（推荐）
# 首先查看zhz用户的UID和GID：id zhz
# 然后使用对应的值构建：
# docker build --build-arg USER_ID=$(id -u zhz) --build-arg GROUP_ID=$(id -g zhz) -t yolo-world:latest .

# 2. 查看帮助信息 (Show Help)
# docker run --rm yolo-world:latest

# 3. 模型训练 (Model Training)
# 宿主机路径 -> 容器内路径的映射
# docker run --gpus all --ipc=host \
#   -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
#   -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
#   yolo-world:latest \
#   --script train \
#   --model yolov8x-worldv2.pt \
#   --data /workspace/yolo-world/data/data.yaml \
#   --epochs 300 \
#   --batch 16 \
#   --imgsz 640 \
#   --device 0

# 4. 知识蒸馏训练 (Knowledge Distillation Training)
# docker run --gpus all --ipc=host \
#   -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
#   -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
#   -v /home/zhz/workspace/python/yolo-world/weights:/workspace/yolo-world/weights \
#   yolo-world:latest \
#   --script distill \
#   --teacher /workspace/yolo-world/weights/teacher.pt \
#   --student yolov8s-worldv2 \
#   --data /workspace/yolo-world/data/data.yaml \
#   --epochs 300 \
#   --batch 16 \
#   --device 0

# 5. 模型精度评估 (Model Validation)
# docker run --gpus all --ipc=host \
#   -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
#   -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
#   yolo-world:latest \
#   --script validate \
#   --model /workspace/yolo-world/runs/detect/train/weights/best.pt \
#   --data /workspace/yolo-world/data/data.yaml \
#   --batch 16 \
#   --device 0

# 6. 交互式模式 (Interactive Mode)
# docker run -it --gpus all --ipc=host \
#   -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
#   -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
#   yolo-world:latest \
#   --script bash

# 7. 指定多个GPU训练 (Multi-GPU Training)
# docker run --gpus '"device=0,1,2,3"' --ipc=host \
#   -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
#   -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
#   yolo-world:latest \
#   --script train \
#   --model yolov8x-worldv2.pt \
#   --data /workspace/yolo-world/data/data.yaml \
#   --device 0,1,2,3 \
#   --batch 64

# 8. CPU模式运行 (CPU Mode)
# docker run --ipc=host \
#   -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
#   -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
#   yolo-world:latest \
#   --script train \
#   --model yolov8x-worldv2.pt \
#   --data /workspace/yolo-world/data/data.yaml \
#   --device cpu \
#   --batch 8

# 9. 后台运行训练 (Background Training)
# docker run -d --gpus all --ipc=host \
#   --name yolo-world-training \
#   -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \
#   -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \
#   yolo-world:latest \
#   --script train \
#   --model yolov8x-worldv2.pt \
#   --data /workspace/yolo-world/data/data.yaml \
#   --epochs 300

# 10. 查看后台运行日志 (View Logs)
# docker logs -f yolo-world-training

# 11. 停止并删除容器 (Stop and Remove Container)
# docker stop yolo-world-training && docker rm yolo-world-training

# ===========================================================================================

