#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 在导入其他模块之前设置环境变量来抑制警告
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import threading
import time
import datetime
import sys
from typing import Optional, Any, Dict, Union
from collections import deque

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import cv2
    from flask import Flask, render_template, Response, request, jsonify
    from camera import Camera
    # 使用OpenCV检测器替代MediaPipe
    from detection_cv import PostureDetectorCV as PostureDetector
except ImportError as e:
    print(f"导入模块时出错: {e}")
    print("请确保已正确安装所有依赖项并激活虚拟环境")
    sys.exit(1)

app = Flask(__name__, static_folder='.', static_url_path='')

# 全局变量
camera: Optional[Camera] = None
detector: Optional[PostureDetector] = None
is_monitoring = False
monitoring_thread: Optional[threading.Thread] = None
schedule_timer: Optional[threading.Thread] = None

# 用于缓存最近的记录文件名，避免频繁读取磁盘
recordings_cache = deque(maxlen=50)  # 最多缓存50个记录
cache_timestamp = 0
cache_duration = 10  # 缓存10秒

# 加载配置
def load_config():
    with open('config.json', 'r') as f:
        return json.load(f)

config = load_config()

# 保存配置
def save_config(new_config):
    global config
    config = new_config
    with open('config.json', 'w') as f:
        json.dump(config, f, indent=4)

# 初始化系统
def init_system():
    global camera, detector
    camera = Camera(config['camera']['resolution'], config['camera']['fps'])
    # 降低置信度阈值以提高检测率
    detector = PostureDetector(config['detection']['confidence_threshold'] * 0.5)
    
    # 如果启用了定时功能，设置定时任务
    if config['schedule']['enabled']:
        setup_schedule()

# 设置定时任务
def setup_schedule():
    import schedule
    
    def start_monitoring_scheduled():
        global is_monitoring
        if not is_monitoring:
            start_monitoring()
    
    def stop_monitoring_scheduled():
        global is_monitoring
        if is_monitoring:
            stop_monitoring()
    
    # 清除现有的定时任务
    schedule.clear()
    
    # 添加新的定时任务
    schedule.every().day.at(config['schedule']['start_time']).do(start_monitoring_scheduled)
    schedule.every().day.at(config['schedule']['end_time']).do(stop_monitoring_scheduled)
    
    # 启动定时任务线程
    def run_schedule():
        while True:
            schedule.run_pending()
            time.sleep(60)
    
    global schedule_timer
    if schedule_timer:
        schedule_timer.join(timeout=1)
    schedule_timer = threading.Thread(target=run_schedule, daemon=True)
    schedule_timer.start()

# 启动监测
def start_monitoring():
    global is_monitoring, monitoring_thread, camera
    if is_monitoring or camera is None:
        return
    
    is_monitoring = True
    camera.start()
    
    def monitor_loop():
        global detector, camera
        while is_monitoring and camera is not None:
            frame = camera.get_frame()
            if frame is not None and detector is not None:
                try:
                    # 检测不良姿势
                    result = detector.detect(frame)
                    if result['detected']:
                        print(f"检测到不良姿势: {result['type']}")
                        # 保存违规照片
                        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                        filename = f"recordings/{timestamp}_{result['type']}.jpg"
                        detector.save_frame(frame, filename)
                        
                        # 播放提醒音效
                        if config['reminder']['sound_enabled']:
                            print(f"播放声音提醒: {config['reminder']['sound_file']}")
                            detector.play_sound(config['reminder']['sound_file'])
                    else:
                        print("未检测到不良姿势")
                except Exception as e:
                    print(f"检测过程中出现错误: {e}")
                    # 继续执行而不中断
            time.sleep(config['detection']['interval'])
    
    monitoring_thread = threading.Thread(target=monitor_loop, daemon=True)
    monitoring_thread.start()

# 停止监测
def stop_monitoring():
    global is_monitoring, camera
    is_monitoring = False
    if monitoring_thread:
        monitoring_thread.join(timeout=1)
    if camera is not None:
        camera.stop()

# 生成视频流
def generate_frames():
    global camera, detector
    frame_count = 0
    last_frame_time = time.time()
    
    while True:
        if camera is not None:
            frame = camera.get_frame()
            if frame is not None:
                try:
                    # 如果正在监测，进行实时检测显示
                    if is_monitoring and detector is not None:
                        frame = detector.draw_detection(frame)
                    
                    # 编码为JPEG
                    ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])  # 降低质量以减少带宽
                    if ret:
                        frame = buffer.tobytes()
                        yield (b'--frame\r\n' 
                              b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
                        
                        # 控制帧率，避免过度消耗CPU
                        frame_count += 1
                        if frame_count % 30 == 0:  # 每30帧检查一次
                            current_time = time.time()
                            elapsed = current_time - last_frame_time
                            if elapsed < 1.0:  # 至少保持1秒的时间间隔
                                time.sleep(1.0 - elapsed)
                            last_frame_time = time.time()
                except Exception as e:
                    print(f"视频流处理过程中出现错误: {e}")
                    # 发送一个错误帧或跳过
                    continue
        else:
            # 如果没有摄像头，发送一个空帧
            time.sleep(0.1)

# 获取记录文件列表（带缓存）
def get_recordings_with_cache():
    global recordings_cache, cache_timestamp
    
    current_time = time.time()
    # 如果缓存有效且未过期，直接返回缓存
    if current_time - cache_timestamp < cache_duration and len(recordings_cache) > 0:
        return list(recordings_cache)
    
    # 更新缓存
    recordings = []
    if os.path.exists('recordings'):
        # 只获取最新的50个文件，按修改时间排序
        files = os.listdir('recordings')
        files.sort(key=lambda x: os.path.getmtime(os.path.join('recordings', x)), reverse=True)
        recordings = files[:50]  # 限制数量
    
    recordings_cache = deque(recordings, maxlen=50)
    cache_timestamp = current_time
    
    return recordings

# 路由定义
@app.route('/')
def index():
    # 获取记录的照片列表（使用缓存）
    recordings = get_recordings_with_cache()
    
    return render_template('index.html', 
                          is_monitoring=is_monitoring,
                          recordings=recordings,
                          config=config)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/control', methods=['POST'])
def control():
    global camera, detector
    request_data: Optional[Dict[str, Any]] = request.json
    if request_data is None:
        return jsonify({'status': 'error', 'message': '无效请求'})
        
    action = request_data.get('action')
    
    if action == 'start':
        if camera is not None and detector is not None:
            start_monitoring()
            return jsonify({'status': 'success', 'message': '监测已启动'})
        else:
            return jsonify({'status': 'error', 'message': '系统未初始化'})
    elif action == 'stop':
        if camera is not None:
            stop_monitoring()
            return jsonify({'status': 'success', 'message': '监测已停止'})
        else:
            return jsonify({'status': 'error', 'message': '系统未初始化'})
    else:
        return jsonify({'status': 'error', 'message': '未知命令'})

@app.route('/config', methods=['GET', 'POST'])
def handle_config():
    global config
    
    if request.method == 'POST':
        new_config: Optional[Dict[str, Any]] = request.json
        if new_config is not None:
            save_config(new_config)
            
            # 如果定时设置被修改，重新设置定时任务
            if 'schedule' in new_config:
                setup_schedule()
            
            return jsonify({'status': 'success', 'message': '配置已保存'})
        else:
            return jsonify({'status': 'error', 'message': '无效配置'})
    else:
        return jsonify(config)

@app.route('/delete_recording/<filename>', methods=['DELETE'])
def delete_recording(filename):
    filepath = os.path.join('recordings', filename)
    if os.path.exists(filepath):
        os.remove(filepath)
        # 清除缓存以便下次重新加载
        global cache_timestamp
        cache_timestamp = 0
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error'})

if __name__ == '__main__':
    # 初始化系统
    try:
        init_system()
    except Exception as e:
        print(f"初始化系统时出错: {e}")
        sys.exit(1)
    
    # 启动Flask应用
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)