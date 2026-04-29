#!/bin/bash

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/$(basename "${BASH_SOURCE[0]}")"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}")"

show_help() {
    cat << EOF
使用方法: $SCRIPT_NAME [选项]

选项说明:
    -p, --python <path>     指定要执行的Python脚本路径（必需）
    -a, --args "<args>"     传递给Python脚本的参数（用引号包裹）
    -e, --env-file <file>   加载环境变量文件（.env格式）
    -l, --log-level <level> 设置日志级别（DEBUG/INFO/WARNING/ERROR），默认: INFO
    -c, --config <path>     指定配置文件路径
    -d, --data-dir <path>   指定数据目录，默认: ./data
    -m, --model-dir <path>  指定模型目录，默认: ./models
    --debug                 启用调试模式（等同于 --log-level DEBUG）
    -h, --help              显示此帮助信息

示例:
    $SCRIPT_NAME -p train.py
    $SCRIPT_NAME -p train.py -a "--epochs 100 --batch-size 32"
    $SCRIPT_NAME -p train.py -e .env -l DEBUG -c config.yaml
    $SCRIPT_NAME -p infer.py --debug
EOF
    exit 0
}

# ------------------- 解析命令行参数 -------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        -p|--python)
            PYTHON_SCRIPT="$2"
            shift 2
            ;;
        -a|--args)
            PYTHON_ARGS="$2"
            shift 2
            ;;
        -e|--env-file)
            ENV_FILE="$2"
            shift 2
            ;;
        -l|--log-level)
            LOG_LEVEL="$2"
            shift 2
            ;;
        -c|--config)
            CONFIG_PATH="$2"
            shift 2
            ;;
        -d|--data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        -m|--model-dir)
            MODEL_DIR="$2"
            shift 2
            ;;
        --debug)
            DEBUG_MODE="true"
            LOG_LEVEL="DEBUG"
            shift
            ;;
        -h|--help)
            show_help
            ;;
        *)
            echo "错误: 未知选项 $1"
            show_help
            ;;
    esac
done


# ------------------- 设置环境变量 -------------------
export MEGATRON_PATH=
