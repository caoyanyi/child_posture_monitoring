# 儿童姿势监测系统

本系统用于监测儿童的不良姿势（如斜视、歪头、咬手等），能够记录照片并进行声音提醒。系统运行在基于Debian的树莓派上，使用IMX500摄像头。

## 功能特点

- 实时监测儿童不良姿势（斜视、歪头、咬手等）
- 记录违规照片
- 声音提醒功能
- 前端Web界面控制
- 手动启动和停止监测
- 定时启动和关闭设置
- 实时直播查看

## 技术栈

- Python
- Flask (Web服务)
- OpenCV (图像处理)
- Picamera2 (摄像头控制)
- Mediapipe (姿势检测)

## 安装步骤

1. 确保树莓派已连接IMX500摄像头
2. 运行安装脚本：
   ```bash
   chmod +x install.sh
   ./install.sh
   ```

## 运行系统

```bash
./run.sh
```

系统启动后，在浏览器中访问 `http://树莓派IP:5000` 查看前端界面。

## 虚拟环境说明

本系统使用Python虚拟环境来管理依赖。安装脚本会自动创建并配置虚拟环境。

如果遇到虚拟环境相关错误，请尝试以下步骤：

1. 删除现有虚拟环境：
   ```bash
   rm -rf menv
   ```

2. 重新运行安装脚本：
   ```bash
   ./install.sh
   ```

3. 检查虚拟环境状态：
   ```bash
   source menv/bin/activate
   python test_env.py
   ```

## 警告信息处理

系统使用了TensorFlow Lite和MediaPipe等机器学习库，在启动时可能会显示一些底层警告信息。这些警告不会影响系统功能，系统已经实现了以下处理措施：

1. 通过环境变量抑制大部分TensorFlow警告
2. 使用专门的过滤脚本[silent_run.py](file:///data/minitor/silent_run.py)过滤特定的MediaPipe警告
3. 保留重要的错误信息以确保问题可诊断

## 目录结构

- `app.py`: 主应用程序
- `camera.py`: 摄像头控制模块
- `detection.py`: 姿势检测算法
- `static/`: 静态资源文件
- `templates/`: HTML模板文件
- `config.json`: 配置文件
- `recordings/`: 记录的照片
- `sounds/`: 提醒音效
- `menv/`: Python虚拟环境目录
- `test_env.py`: 虚拟环境测试脚本
- `silent_run.py`: 静默运行脚本（过滤警告信息）