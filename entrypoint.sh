#!/bin/bash

# YOLO-World Docker 入口脚本
# 统一的命令行接口，用于运行训练、蒸馏、评估等任务

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 打印带颜色的消息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

# 显示帮助信息
show_help() {
    cat << EOF
====================================================================
YOLO-World Docker 镜像 - 统一命令行接口（支持MinIO）
====================================================================

用法: docker run [docker-options] yolo-world:latest --script <SCRIPT> [options]

可用脚本:
    train          模型训练
    distill        知识蒸馏训练（纯图片数据集）
    distill-text   知识蒸馏训练（图片-图片文本描述数据集）
    validate       模型精度评估
    predict        模型推理
    demo           运行演示
    bash           进入bash交互模式
    help           显示此帮助信息

====================================================================
MinIO模式使用说明:
====================================================================

启用MinIO后，数据集将从MinIO服务器自动下载，训练结果自动上传。

必需的环境变量:
    MINIO_ENDPOINT      MinIO服务器地址（例如: minio.example.com:9000）
    MINIO_ACCESS_KEY    MinIO访问密钥
    MINIO_SECRET_KEY    MinIO密钥
    MINIO_BUCKET        MinIO桶名称
    MINIO_DATASET_PREFIX MinIO中数据集的前缀路径（例如: datasets/my-project）

可选的环境变量:
    MINIO_SECURE        是否使用HTTPS（true/false，默认false）
    MINIO_RESULTS_PREFIX MinIO中结果的前缀路径（默认自动生成）
    MINIO_ENABLED       是否启用MinIO（true/false，默认检测环境变量）

====================================================================
使用示例:
====================================================================

1. 本地目录映射模式（传统方式）
   docker run --gpus all --ipc=host \\
     -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \\
     -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \\
     yolo-world:latest \\
     --script train \\
     --model yolov8x-worldv2.pt \\
     --data /workspace/yolo-world/data/data.yaml \\
     --epochs 300 \\
     --batch 16 \\
     --device 0

2. MinIO模式 - 训练（推荐）
   docker run --gpus all --ipc=host \\
     -e MINIO_ENDPOINT=minio.example.com:9000 \\
     -e MINIO_ACCESS_KEY=your_access_key \\
     -e MINIO_SECRET_KEY=your_secret_key \\
     -e MINIO_BUCKET=yolo-datasets \\
     -e MINIO_DATASET_PREFIX=datasets/military \\
     yolo-world:latest \\
     --script train \\
     --model yolov8x-worldv2.pt \\
     --data /workspace/yolo-world/data/data.yaml \\
     --epochs 300 \\
     --batch 16 \\
     --device 0

3. MinIO模式 + 自定义结果前缀
   docker run --gpus all --ipc=host \\
     -e MINIO_ENDPOINT=minio.example.com:9000 \\
     -e MINIO_ACCESS_KEY=your_access_key \\
     -e MINIO_SECRET_KEY=your_secret_key \\
     -e MINIO_BUCKET=yolo-datasets \\
     -e MINIO_DATASET_PREFIX=datasets/military \\
     -e MINIO_RESULTS_PREFIX=results/military/exp1 \\
     yolo-world:latest \\
     --script train \\
     --model yolov8x-worldv2.pt \\
     --data /workspace/yolo-world/data/data.yaml \\
     --epochs 300

3a. MinIO模式 - 知识蒸馏（纯图片数据集）
   docker run -it --rm --gpus all --ipc=host \\
     -e MINIO_ENDPOINT=172.22.121.109:9000 \\
     -e MINIO_ACCESS_KEY=minio \\
     -e MINIO_SECRET_KEY=minio123456 \\
     -e MINIO_BUCKET=underwater \\
     -e MINIO_DATASET_PREFIX=file/2025/11/07/1762510311050_jg-light.zip \\
     yolo-world:latest \\
     --script distill \\
     --teacher http://172.22.121.109:9000/underwater/training_results/20251109_000933/detect/train/weights/best.pt \\
     --student yolov8s-worldv2 \\
     --data /workspace/yolo-world/data/data.yaml \\
     --epochs 300 \\
     --device 1

3b. MinIO模式 - 知识蒸馏（图片-图片文本描述数据集）
   docker run -it --rm --gpus all --ipc=host \\
     -e MINIO_ENDPOINT=172.22.121.109:9000 \\
     -e MINIO_ACCESS_KEY=minio \\
     -e MINIO_SECRET_KEY=minio123456 \\
     -e MINIO_BUCKET=underwater \\
     -e MINIO_DATASET_PREFIX=file/2025/11/07/1762510311050_jg-light.zip \\
     yolo-world:latest \\
     --script distill-text \\
     --teacher http://172.22.121.109:9000/underwater/training_results/20251109_000933/detect/train/weights/best.pt \\
     --student yolov8s-worldv2 \\
     --data /workspace/yolo-world/data/data.yaml \\
     --epochs 300 \\
     --device 1

4. MinIO模式 - 精度评估（模型和数据集都从MinIO/URL获取）
   docker run --rm --gpus all --ipc=host \\
     -e MINIO_ENDPOINT=172.22.121.109:9000 \\
     -e MINIO_ACCESS_KEY=minio \\
     -e MINIO_SECRET_KEY=minio123456 \\
     -e MINIO_BUCKET=underwater \\
     -e MINIO_DATASET_PREFIX=datasets/military.zip \\
     yolo-world:latest \\
     --script validate \\
     --model http://172.22.121.109:9000/underwater/training_results/20251105_005403/detect/train/weights/best.pt \\
     --data /workspace/yolo-world/data/data.yaml \\
     --batch 16 \\
     --device 0

5. MinIO模式 - 图片预测（从MinIO下载图片并上传结果）
   docker run --rm --gpus all --ipc=host \\
     -e MINIO_ENDPOINT=172.22.121.109:9000 \\
     -e MINIO_ACCESS_KEY=minio \\
     -e MINIO_SECRET_KEY=minio123456 \\
     -e MINIO_BUCKET=underwater \\
     yolo-world:latest \\
     --script predict \\
     --type image \\
     --model /workspace/yolo-world/weights/best.pt \\
     --minio_source predict_input/test_images \\
     --minio_output_prefix results/predict_20241110 \\
     --conf 0.25 \\
     --device 0

5a. HTTP URL模式 - 图片预测（从HTTP URL下载zip压缩包并解压）
   docker run --rm --gpus all --ipc=host \\
     -e MINIO_ENDPOINT=172.22.121.109:9000 \\
     -e MINIO_ACCESS_KEY=minio \\
     -e MINIO_SECRET_KEY=minio123456 \\
     -e MINIO_BUCKET=underwater \\
     yolo-world:latest \\
     --script predict \\
     --type image \\
     --model http://172.22.121.109:9000/underwater/training_results/20251109_000933/detect/train/weights/best.pt \\
     --minio_source http://172.22.121.109:9000/underwater/file/2025/11/14/1763105768406_val.zip \\
     --minio_output_prefix results/predict_20241114 \\
     --conf 0.25 \\
     --device 0

6. MinIO模式 - 视频预测（从MinIO下载视频并上传结果）
   docker run --rm --gpus all --ipc=host \\
     -e MINIO_ENDPOINT=172.22.121.109:9000 \\
     -e MINIO_ACCESS_KEY=minio \\
     -e MINIO_SECRET_KEY=minio123456 \\
     -e MINIO_BUCKET=underwater \\
     yolo-world:latest \\
     --script predict \\
     --type video \\
     --model /workspace/yolo-world/weights/best.pt \\
     --minio_source videos/test_video.mp4 \\
     --minio_output_prefix results/video_predict_20241110 \\
     --conf 0.25 \\
     --half \\
     --device 0

7. 本地目录映射 - 图片预测
   docker run --rm --gpus all --ipc=host \\
     -v /path/to/images:/workspace/yolo-world/test_images \\
     -v /path/to/results:/workspace/yolo-world/runs/predict \\
     yolo-world:latest \\
     --script predict \\
     --type image \\
     --model /workspace/yolo-world/weights/best.pt \\
     --source /workspace/yolo-world/test_images \\
     --output /workspace/yolo-world/runs/predict \\
     --conf 0.25 \\
     --device 0

8. 测试MinIO连接
   docker run --rm \\
     -e MINIO_ENDPOINT=minio.example.com:9000 \\
     -e MINIO_ACCESS_KEY=your_access_key \\
     -e MINIO_SECRET_KEY=your_secret_key \\
     -e MINIO_BUCKET=yolo-datasets \\
     yolo-world:latest \\
     --script test-minio

9. 交互模式
   docker run -it --gpus all yolo-world:latest --script bash

====================================================================

EOF
}

# 检查MinIO是否启用
is_minio_enabled() {
    # 如果明确设置了MINIO_ENABLED=false，则不启用
    if [ "${MINIO_ENABLED}" = "false" ]; then
        return 1
    fi
    
    # 如果设置了必需的MinIO环境变量，则启用
    if [ -n "${MINIO_ENDPOINT}" ] && [ -n "${MINIO_ACCESS_KEY}" ] && \
       [ -n "${MINIO_SECRET_KEY}" ] && [ -n "${MINIO_BUCKET}" ]; then
        return 0
    fi
    
    return 1
}

# 从MinIO下载数据集
download_dataset_from_minio() {
    print_info "检测到MinIO配置，开始从MinIO下载数据集..."
    
    if [ -z "${MINIO_DATASET_PREFIX}" ]; then
        print_error "未设置MINIO_DATASET_PREFIX环境变量"
        return 1
    fi
    
    python minio_utils.py download-dataset \
        --dataset-prefix "${MINIO_DATASET_PREFIX}" \
        --local-data-dir /workspace/yolo-world/data
    
    return $?
}

# 上传训练结果到MinIO
upload_results_to_minio() {
    print_info "开始上传训练结果到MinIO..."
    
    # 检查runs目录是否存在
    if [ ! -d "/workspace/yolo-world/runs" ]; then
        print_error "runs目录不存在，跳过上传"
        return 1
    fi
    
    # 构建上传命令
    upload_cmd="python minio_utils.py upload-results --local-runs-dir /workspace/yolo-world/runs"
    
    # 如果设置了自定义结果前缀，则使用
    if [ -n "${MINIO_RESULTS_PREFIX}" ]; then
        upload_cmd="${upload_cmd} --results-prefix ${MINIO_RESULTS_PREFIX}"
    fi
    
    eval $upload_cmd
    return $?
}

# 主函数
main() {
    # 如果没有参数或参数为help，显示帮助
    if [ $# -eq 0 ] || [ "$1" = "help" ] || [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
        show_help
        exit 0
    fi

    # 解析--script参数
    if [ "$1" != "--script" ]; then
        print_error "第一个参数必须是 --script"
        echo ""
        show_help
        exit 1
    fi

    shift  # 移除--script
    SCRIPT="$1"
    shift  # 移除脚本名称

    print_info "======================================================================"
    print_info "YOLO-World Docker 镜像"
    print_info "工作目录: $(pwd)"
    print_info "执行脚本: $SCRIPT"
    print_info "======================================================================"
    echo ""

    case "$SCRIPT" in
        train)
            print_info "启动模型训练..."
            
            # MinIO数据下载（如果启用）
            if is_minio_enabled; then
                print_info "MinIO模式已启用"
                if ! download_dataset_from_minio; then
                    print_error "MinIO数据下载失败"
                    exit 1
                fi
            else
                print_info "使用本地目录映射模式"
            fi
            
            print_info "命令: python train.py --mode cmd $@"
            echo ""
            
            # 执行训练（不使用exec，这样训练完成后可以继续执行后续命令）
            python train.py --mode cmd "$@"
            TRAIN_EXIT_CODE=$?
            
            # 训练完成后上传结果（如果启用MinIO）
            if is_minio_enabled && [ $TRAIN_EXIT_CODE -eq 0 ]; then
                upload_results_to_minio
            fi
            
            exit $TRAIN_EXIT_CODE
            ;;
        
        distill|distillation)
            print_info "启动知识蒸馏训练（纯图片数据集）..."
            
            # MinIO数据下载（如果启用）
            if is_minio_enabled; then
                print_info "MinIO模式已启用"
                if ! download_dataset_from_minio; then
                    print_error "MinIO数据下载失败"
                    exit 1
                fi
            else
                print_info "使用本地目录映射模式"
            fi
            
            print_info "命令: python train_distillation.py $@"
            echo ""
            
            # 执行蒸馏训练
            python train_distillation.py "$@"
            TRAIN_EXIT_CODE=$?
            
            # 训练完成后上传结果（如果启用MinIO）
            if is_minio_enabled && [ $TRAIN_EXIT_CODE -eq 0 ]; then
                upload_results_to_minio
            fi
            
            exit $TRAIN_EXIT_CODE
            ;;
        
        distill-text)
            print_info "启动知识蒸馏训练（图片-图片文本描述数据集）..."
            
            # MinIO数据下载（如果启用）
            if is_minio_enabled; then
                print_info "MinIO模式已启用"
                if ! download_dataset_from_minio; then
                    print_error "MinIO数据下载失败"
                    exit 1
                fi
            else
                print_info "使用本地目录映射模式"
            fi
            
            print_info "命令: python train_distillation_text.py $@"
            echo ""
            
            # 执行蒸馏训练（text-image专用版本）
            python train_distillation_text.py "$@"
            TRAIN_EXIT_CODE=$?
            
            # 训练完成后上传结果（如果启用MinIO）
            if is_minio_enabled && [ $TRAIN_EXIT_CODE -eq 0 ]; then
                upload_results_to_minio
            fi
            
            exit $TRAIN_EXIT_CODE
            ;;
        
        validate|val|eval)
            print_info "启动模型精度评估..."
            
            # MinIO数据下载（如果启用）
            if is_minio_enabled; then
                print_info "MinIO模式已启用"
                if ! download_dataset_from_minio; then
                    print_error "MinIO数据下载失败"
                    exit 1
                fi
            else
                print_info "使用本地目录映射模式"
            fi
            
            print_info "命令: python get_map.py --mode cmd $@"
            echo ""
            exec python get_map.py --mode cmd "$@"
            ;;
        
        predict|infer)
            print_info "启动模型推理..."
            
            # MinIO数据下载（如果启用且需要）
            # 注意：predict支持通过--use_minio和--minio_source直接控制
            # 这里不自动下载数据集，而是让predict.py自己处理
            
            if is_minio_enabled; then
                print_info "MinIO模式已启用，predict.py将自动处理文件下载"
            else
                print_info "使用本地目录映射模式"
            fi
            
            print_info "命令: python predict.py --mode cmd $@"
            echo ""
            
            # 执行推理（不使用exec，这样推理完成后可以继续执行后续命令）
            python predict.py --mode cmd "$@"
            PREDICT_EXIT_CODE=$?
            
            exit $PREDICT_EXIT_CODE
            ;;
        
        test-minio)
            print_info "测试MinIO连接..."
            python minio_utils.py test-connection
            exit $?
            ;;
        
        bash|shell|sh)
            print_info "进入bash交互模式..."
            exec /bin/bash
            ;;
        
        demo)
            print_info "运行演示..."
            if [ -f "demo.py" ]; then
                print_info "命令: python demo.py $@"
                echo ""
                exec python demo.py "$@"
            else
                print_error "demo.py 文件不存在"
                exit 1
            fi
            ;;
        
        *)
            print_error "未知的脚本: $SCRIPT"
            echo ""
            print_info "可用的脚本: train, distill, distill-text, validate, predict, demo, bash, test-minio, help"
            echo ""
            show_help
            exit 1
            ;;
    esac
}

# 执行主函数
main "$@"

