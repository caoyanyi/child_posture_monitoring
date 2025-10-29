#!/bin/bash

# 设置环境变量来抑制TensorFlow和MediaPipe的警告信息
export TF_CPP_MIN_LOG_LEVEL=3
export GLOG_minloglevel=3
export TF_CPP_MIN_VLOG_LEVEL=0
export PYTHONUNBUFFERED=1

# 检查虚拟环境是否存在
if [ ! -d "menv" ]; then
    echo "错误：未找到虚拟环境目录 'menv'"
    echo "请先运行安装脚本：./install.sh"
    exit 1
fi

# 激活虚拟环境
echo "激活虚拟环境..."
source menv/bin/activate

# 验证虚拟环境是否激活
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "警告：虚拟环境可能未正确激活"
else
    echo "虚拟环境已激活: $VIRTUAL_ENV"
fi

# 检查Python版本
echo "检查Python环境..."
python --version

# 设置环境变量
export PYTHONPATH=$PYTHONPATH:.

# 检查配置文件是否存在
if [ ! -f "config.json" ]; then
    echo "配置文件不存在，创建默认配置..."
    cat > config.json << EOF
{
    "camera": {
        "resolution": [1280, 720],
        "fps": 30
    },
    "detection": {
        "confidence_threshold": 0.7,
        "interval": 1.0
    },
    "reminder": {
        "sound_enabled": true,
        "sound_file": "sounds/reminder.mp3"
    },
    "schedule": {
        "enabled": false,
        "start_time": "08:00",
        "end_time": "20:00"
    }
}
EOF
fi

# 检查必要的目录
mkdir -p recordings sounds static templates

# 检查依赖是否安装
echo "检查必要依赖..."
if ! python -c "import flask" 2>/dev/null; then
    echo "错误：未找到Flask依赖"
    echo "请运行安装脚本：./install.sh"
    exit 1
fi

if ! python -c "import cv2" 2>/dev/null; then
    echo "错误：未找到OpenCV依赖"
    echo "请运行安装脚本：./install.sh"
    exit 1
fi

echo "启动儿童姿势监测系统..."
echo "系统将在前台运行，访问 http://$(hostname -I | cut -d' ' -f1):5000 查看界面"
echo "按 Ctrl+C 停止系统"

# 使用静默运行脚本启动应用
python silent_run.py