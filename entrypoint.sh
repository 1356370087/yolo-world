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
YOLO-World Docker 镜像 - 统一命令行接口
====================================================================

用法: docker run [docker-options] yolo-world:latest --script <SCRIPT> [options]

可用脚本:
    train          模型训练
    distill        知识蒸馏训练
    validate       模型精度评估
    predict        模型推理
    demo           运行演示
    bash           进入bash交互模式
    help           显示此帮助信息

====================================================================
使用示例:
====================================================================

1. 模型训练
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

2. 知识蒸馏
   docker run --gpus all --ipc=host \\
     -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \\
     -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \\
     -v /home/zhz/workspace/python/yolo-world/weights:/workspace/yolo-world/weights \\
     yolo-world:latest \\
     --script distill \\
     --teacher /workspace/yolo-world/weights/teacher.pt \\
     --student yolov8s-worldv2 \\
     --data /workspace/yolo-world/data/data.yaml \\
     --epochs 300

3. 模型评估
   docker run --gpus all --ipc=host \\
     -v /home/zhz/workspace/python/yolo-world/data:/workspace/yolo-world/data \\
     -v /home/zhz/workspace/python/yolo-world/runs:/workspace/yolo-world/runs \\
     yolo-world:latest \\
     --script validate \\
     --model /workspace/yolo-world/runs/detect/train/weights/best.pt \\
     --data /workspace/yolo-world/data/data.yaml

4. 交互模式
   docker run -it --gpus all yolo-world:latest --script bash

====================================================================

EOF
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
            print_info "命令: python train.py --mode cmd $@"
            echo ""
            exec python train.py --mode cmd "$@"
            ;;
        
        distill|distillation)
            print_info "启动知识蒸馏训练..."
            print_info "命令: python train_distillation.py $@"
            echo ""
            exec python train_distillation.py "$@"
            ;;
        
        validate|val|eval)
            print_info "启动模型精度评估..."
            print_info "命令: python get_map.py --mode cmd $@"
            echo ""
            exec python get_map.py --mode cmd "$@"
            ;;
        
        predict|infer)
            print_info "启动模型推理..."
            if [ -f "predict.py" ]; then
                print_info "命令: python predict.py $@"
                echo ""
                exec python predict.py "$@"
            else
                print_error "predict.py 文件不存在"
                exit 1
            fi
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
            print_info "可用的脚本: train, distill, validate, predict, demo, bash, help"
            echo ""
            show_help
            exit 1
            ;;
    esac
}

# 执行主函数
main "$@"

