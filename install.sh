#!/bin/bash

echo "开始安装儿童姿势监测系统..."

# 检查Python是否可用
if ! command -v python3 &> /dev/null; then
    echo "错误：未找到Python3"
    exit 1
fi

# 检查venv模块是否可用
if ! python3 -c "import venv" &> /dev/null; then
    echo "错误：Python venv模块不可用，请安装python3-venv包"
    echo "在Debian/Ubuntu系统上运行：sudo apt-get install python3-venv"
    exit 1
fi

# 创建虚拟环境
echo "创建虚拟环境..."
python3 -m venv menv

# 激活虚拟环境
echo "激活虚拟环境..."
source menv/bin/activate

# 验证虚拟环境是否激活
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "错误：虚拟环境未能正确激活"
    exit 1
else
    echo "虚拟环境已激活: $VIRTUAL_ENV"
fi

# 升级pip
echo "升级pip..."
pip install --upgrade pip

# 安装Python依赖
echo "安装Python依赖..."
pip install flask
pip install opencv-python 
pip install mediapipe 
pip install picamera2 
pip install schedule 
pip install pillow 
pip install numpy

# 检查安装是否成功
echo "验证依赖安装..."
for package in flask cv2 mediapipe picamera2 schedule PIL numpy; do
    if ! python -c "import $package" 2>/dev/null; then
        echo "警告：$package 安装可能不完整"
    else
        echo "$package 安装成功"
    fi
done

# 创建必要的目录
echo "创建必要目录..."
mkdir -p recordings sounds static templates

# 创建默认配置文件
echo "创建默认配置文件..."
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

echo "安装完成！"
echo "运行 ./run.sh 启动系统"