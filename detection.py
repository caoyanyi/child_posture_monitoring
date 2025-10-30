#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 在导入其他模块之前设置环境变量来抑制警告
import os
import warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import cv2
import numpy as np
import subprocess
from typing import Any

# 进一步抑制警告
import logging
logging.getLogger('absl').setLevel(logging.ERROR)

# 延迟导入MediaPipe以避免初始化时的警告
import mediapipe as mp

class PostureDetector:
    def __init__(self, confidence_threshold=0.7):
        # 初始化Mediapipe
        self.mp_face_mesh: Any = mp.solutions.face_mesh
        self.mp_hands: Any = mp.solutions.hands
        self.mp_drawing: Any = mp.solutions.drawing_utils
        
        # 配置参数
        self.confidence_threshold = confidence_threshold
        
        # 初始化检测器
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            min_detection_confidence=0.3,  # 降低置信度要求
            min_tracking_confidence=0.3,   # 降低跟踪置信度要求
            max_num_faces=1
        )
        self.hands = self.mp_hands.Hands(
            min_detection_confidence=0.3,  # 降低置信度要求
            min_tracking_confidence=0.3,   # 降低跟踪置信度要求
            max_num_hands=2
        )
        
        # 面部关键点索引
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        self.MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
        self.FOREHEAD = 10
        self.CHIN = 152
        self.LEFT_EAR = 234
        self.RIGHT_EAR = 454
    
    def detect(self, frame):
        results = {
            'detected': False,
            'type': None,
            'details': {}
        }
        
        # 添加调试信息
        print(f"输入帧形状: {frame.shape}, 数据类型: {frame.dtype}")
        
        # 转换为RGB格式（MediaPipe需要RGB格式）
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        print(f"RGB帧形状: {rgb_frame.shape}")
        
        # 检测面部
        face_results = self.face_mesh.process(rgb_frame)
        # 检测手部
        hand_results = self.hands.process(rgb_frame)
        
        print(f"面部检测结果: {face_results.multi_face_landmarks is not None}")
        if hand_results.multi_hand_landmarks:
            print(f"手部检测结果: 检测到 {len(hand_results.multi_hand_landmarks)} 只手")
        else:
            print("手部检测结果: 未检测到手部")
        
        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0]
            
            # 检测歪头
            head_tilt_result = self._detect_head_tilt(face_landmarks, frame.shape)
            print(f"歪头检测结果: {head_tilt_result}")
            if head_tilt_result:
                results['detected'] = True
                results['type'] = 'head_tilt'
                results['details']['confidence'] = 0.8
                return results
            
            # 检测斜视
            strabismus_result = self._detect_strabismus(face_landmarks, frame.shape)
            print(f"斜视检测结果: {strabismus_result}")
            if strabismus_result:
                results['detected'] = True
                results['type'] = 'strabismus'
                results['details']['confidence'] = 0.75
                return results
            
            # 如果手部在嘴附近，检测咬手
            if hand_results.multi_hand_landmarks:
                hand_in_mouth_result = self._detect_hand_in_mouth(face_landmarks, hand_results.multi_hand_landmarks, frame.shape)
                print(f"咬手检测结果: {hand_in_mouth_result}")
                if hand_in_mouth_result:
                    results['detected'] = True
                    results['type'] = 'hand_in_mouth'
                    results['details']['confidence'] = 0.85
                    return results
        
        return results
    
    def _detect_head_tilt(self, face_landmarks, frame_shape):
        # 获取关键点坐标
        h, w, _ = frame_shape
        
        # 获取耳朵和头部中心点的坐标
        left_ear = face_landmarks.landmark[self.LEFT_EAR]
        right_ear = face_landmarks.landmark[self.RIGHT_EAR]
        forehead = face_landmarks.landmark[self.FOREHEAD]
        chin = face_landmarks.landmark[self.CHIN]
        
        # 转换为像素坐标
        left_ear_y = int(left_ear.y * h)
        right_ear_y = int(right_ear.y * h)
        forehead_y = int(forehead.y * h)
        chin_y = int(chin.y * h)
        
        # 计算头部倾斜度
        head_height = abs(chin_y - forehead_y)
        ear_diff = abs(left_ear_y - right_ear_y)
        
        # 如果耳朵高度差超过头部高度的20%，认为是歪头
        return ear_diff > head_height * 0.2
    
    def _detect_strabismus(self, face_landmarks, frame_shape):
        # 获取眼睛区域的关键点
        h, w, _ = frame_shape
        
        # 计算左眼和右眼的中心点
        left_eye_center = self._get_landmark_center(face_landmarks, self.LEFT_EYE, frame_shape)
        right_eye_center = self._get_landmark_center(face_landmarks, self.RIGHT_EYE, frame_shape)
        
        # 计算眼睛间距和位置
        eye_distance = abs(left_eye_center[0] - right_eye_center[0])
        
        # 简化的斜视检测：比较眼睛到面部中线的距离
        # 这里使用额头和下巴的连线作为参考
        forehead = face_landmarks.landmark[self.FOREHEAD]
        chin = face_landmarks.landmark[self.CHIN]
        
        # 面部中线x坐标（简化计算）
        face_center_x = (w // 2)
        
        # 计算左眼和右眼到中线的距离差
        left_dist = abs(left_eye_center[0] - face_center_x)
        right_dist = abs(right_eye_center[0] - face_center_x)
        
        # 如果距离差超过眼睛间距的15%，认为可能有斜视
        distance_diff_ratio = abs(left_dist - right_dist) / eye_distance
        return distance_diff_ratio > 0.15
    
    def _detect_hand_in_mouth(self, face_landmarks, hand_landmarks_list, frame_shape):
        # 获取嘴部区域
        mouth_center = self._get_landmark_center(face_landmarks, self.MOUTH, frame_shape)
        
        # 计算嘴部区域大小（用于确定阈值）
        mouth_points = [self._landmark_to_pixel(lm, frame_shape) 
                       for lm in [face_landmarks.landmark[i] for i in self.MOUTH]]
        mouth_area = cv2.contourArea(np.array(mouth_points))
        
        # 嘴部区域的阈值（用于确定手部距离）
        threshold = max(30, int(mouth_area ** 0.5 * 1.5))
        
        # 检查每个手的指尖是否在嘴部附近
        for hand_landmarks in hand_landmarks_list:
            # 检查食指和中指指尖
            for fingertip_idx in [8, 12]:  # 食指和中指指尖索引
                fingertip = hand_landmarks.landmark[fingertip_idx]
                fingertip_pixel = self._landmark_to_pixel(fingertip, frame_shape)
                
                # 计算指尖到嘴部中心的距离
                distance = np.sqrt(
                    (fingertip_pixel[0] - mouth_center[0]) **2 +
                    (fingertip_pixel[1] - mouth_center[1]) ** 2
                )
                
                if distance < threshold:
                    return True
        
        return False
    
    def _get_landmark_center(self, landmarks, indices, frame_shape):
        h, w, _ = frame_shape
        x_sum, y_sum = 0, 0
        
        for idx in indices:
            x_sum += landmarks.landmark[idx].x * w
            y_sum += landmarks.landmark[idx].y * h
        
        return (int(x_sum / len(indices)), int(y_sum / len(indices)))
    
    def _landmark_to_pixel(self, landmark, frame_shape):
        h, w, _ = frame_shape
        return (int(landmark.x * w), int(landmark.y * h))
    
    def draw_detection(self, frame):
        # 复制帧以避免修改原图
        annotated_frame = frame.copy()
        
        # 转换为RGB
        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        # 重新初始化MediaPipe解决方案以避免时间戳错误
        with self.mp_face_mesh.FaceMesh(
            min_detection_confidence=self.confidence_threshold,
            min_tracking_confidence=self.confidence_threshold,
            max_num_faces=1
        ) as face_mesh, self.mp_hands.Hands(
            min_detection_confidence=self.confidence_threshold,
            min_tracking_confidence=self.confidence_threshold,
            max_num_hands=2
        ) as hands:
            
            # 检测面部和手部
            face_results = face_mesh.process(rgb_frame)
            hand_results = hands.process(rgb_frame)
            
            # 绘制面部网格
            if face_results.multi_face_landmarks:
                for face_landmarks in face_results.multi_face_landmarks:
                    # 绘制面部关键点
                    self.mp_drawing.draw_landmarks(
                        image=annotated_frame,
                        landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(0, 255, 0), thickness=1, circle_radius=1)
                    )
            
            # 绘制手部关键点
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        image=annotated_frame,
                        landmark_list=hand_landmarks,
                        connections=self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(0, 0, 255), thickness=2, circle_radius=2),
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(255, 0, 0), thickness=2)
                    )
        
        return annotated_frame
    
    def test_detection(self):
        """测试函数，用于验证MediaPipe是否能正常工作"""
        import numpy as np
        
        # 创建一个简单的测试图像（黑色背景，白色圆圈代表面部）
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        # 绘制一个圆圈代表面部
        cv2.circle(test_image, (320, 240), 100, (255, 255, 255), -1)
        # 绘制两个小圆圈代表眼睛
        cv2.circle(test_image, (280, 200), 15, (0, 0, 0), -1)
        cv2.circle(test_image, (360, 200), 15, (0, 0, 0), -1)
        # 绘制一个弧线代表嘴巴
        cv2.ellipse(test_image, (320, 280), (40, 20), 0, 0, 180, (0, 0, 0), 2)
        
        print(f"测试图像形状: {test_image.shape}")
        
        # 转换为RGB格式
        rgb_frame = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)
        
        # 检测面部
        face_results = self.face_mesh.process(rgb_frame)
        print(f"测试面部检测结果: {face_results.multi_face_landmarks is not None}")
        
        if face_results.multi_face_landmarks:
            print(f"检测到面部，关键点数量: {len(face_results.multi_face_landmarks[0].landmark)}")
        
        return face_results.multi_face_landmarks is not None
    
    def save_frame(self, frame, filename):
        # 确保目录存在
        import os
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # 保存帧
        cv2.imwrite(filename, frame)
        print(f"已保存违规照片: {filename}")
    
    def play_sound(self, sound_file):
        try:
            # 使用系统的音频播放器播放声音
            subprocess.Popen(
                ["aplay", sound_file] if sound_file.endswith('.wav') else ["mpg123", sound_file],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        except Exception as e:
            print(f"播放声音失败: {e}")
    
    def __del__(self):
        # 释放资源
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()
        if hasattr(self, 'hands'):
            self.hands.close()