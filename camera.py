#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import threading
import time
import cv2
import numpy as np
from picamera2 import Picamera2
from picamera2.encoders import H264Encoder
from picamera2.outputs import FileOutput

class Camera:
    def __init__(self, resolution=(1280, 720), fps=30):
        self.resolution = resolution
        self.fps = fps
        self.picam2 = None
        self.running = False
        self.frame_lock = threading.Lock()
        self.current_frame = None
        self.capture_thread = None
        self.frame_counter = 0
        self.last_frame_time = 0
        
    def start(self):
        if self.running:
            return
        
        try:
            # 初始化Picamera2
            self.picam2 = Picamera2()
            
            # 配置摄像头，使用较低的分辨率以提高性能
            config = self.picam2.create_preview_configuration(
                main={
                    "size": self.resolution,
                    "format": "BGR888"  # 直接使用BGR格式
                },
                buffer_count=4  # 减少缓冲区数量以降低内存使用
            )
            self.picam2.configure(config)
            
            # 启动摄像头
            self.picam2.start()
            self.running = True
            
            # 启动捕获线程
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            
            print("摄像头已启动")
            
        except Exception as e:
            print(f"摄像头启动失败: {e}")
            self.running = False
    
    def stop(self):
        if not self.running:
            return
        
        self.running = False
        
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
        
        if self.picam2:
            try:
                self.picam2.stop()
                self.picam2.close()
            except Exception as e:
                print(f"摄像头停止失败: {e}")
            self.picam2 = None
        
        print("摄像头已停止")
    
    def _capture_loop(self):
        self.frame_counter = 0
        self.last_frame_time = time.time()
        
        while self.running:
            try:
                if self.picam2 is not None:
                    frame = self.picam2.capture_array()
                    if frame is not None:
                        # 控制帧率，避免过度消耗CPU
                        current_time = time.time()
                        if (current_time - self.last_frame_time) >= (1.0 / self.fps):
                            with self.frame_lock:
                                self.current_frame = frame.copy()
                            self.last_frame_time = current_time
                        
                        # 打印帧率信息用于调试（每30帧打印一次）
                        self.frame_counter += 1
                        if self.frame_counter % 30 == 0:
                            print(f"摄像头帧率: {self.fps}, 分辨率: {self.resolution}")
                    else:
                        # 如果没有获取到帧，短暂休眠
                        time.sleep(0.01)
            except Exception as e:
                print(f"捕获帧时出错: {e}")
                # 短暂暂停后继续
                time.sleep(0.1)
    
    def get_frame(self):
        with self.frame_lock:
            if self.current_frame is not None:
                return self.current_frame.copy()
            return None
    
    def set_resolution(self, width, height):
        self.resolution = (width, height)
        # 如果摄像头正在运行，重启以应用新设置
        if self.running:
            self.stop()
            self.start()
    
    def set_fps(self, fps):
        self.fps = fps
        # FPS设置在下次启动时生效
    
    def __del__(self):
        self.stop()