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
    pytest \
    # MinIO客户端支持 \
    minio \
    urllib3 && \
    # 清理缓存 \
    rm -rf ~/.cache/pip

# 创建数据、输出和权重目录, 用于volume挂载
RUN mkdir -p  \
    /workspace/yolo-world/data \
    /workspace/yolo-world/runs \
    /workspace/yolo-world/weights

# 设置脚本执行权限
RUN chmod +x /workspace/yolo-world/*.py && \
    chmod +x /workspace/yolo-world/entrypoint.sh

# 暴露端口（如需要Web界面或API）
EXPOSE 8080

# 设置入口点 - 统一的命令行接口
ENTRYPOINT ["/workspace/yolo-world/entrypoint.sh"]

# 默认显示帮助信息
CMD ["--script", "help"]

