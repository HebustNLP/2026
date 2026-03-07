import os
import cv2
import whisper
import numpy as np
import ffmpeg
from pathlib import Path

class DataPreprocessor:
    def __init__(self):
        """初始化预处理模块：加载Whisper ASR模型（轻量级base模型，可按需调整）"""
        # Whisper模型可选：tiny/base/small/medium/large（越大越准，速度越慢）
        self.asr_model = whisper.load_model("base", device="cpu")  # 无GPU则用cpu，有则自动用cuda
        # 分帧保存路径（自动创建）
        self.frame_output_dir = "./frames"
        os.makedirs(self.frame_output_dir, exist_ok=True)

    def extract_audio(self, video_path):
        """
        从视频中提取音频（保存为wav格式）
        :param video_path: 输入视频路径
        :return: 提取的音频路径
        """
        audio_path = os.path.join(self.frame_output_dir, f"{Path(video_path).stem}.wav")
        try:
            # 使用ffmpeg提取音频（单声道，16k采样率，适配ASR）
            (
                ffmpeg
                .input(video_path)
                .output(audio_path, ac=1, ar=16000, format="wav")
                .overwrite_output()
                .run(quiet=True)
            )
            return audio_path
        except Exception as e:
            raise RuntimeError(f"音频提取失败: {str(e)}")

    def extract_frames(self, video_path, sample_fps=1):
        """
        视频分帧（按指定帧率采样，默认1帧/秒）
        :param video_path: 输入视频路径
        :param sample_fps: 采样帧率（每秒钟提取多少帧）
        :return: 帧张量形状、帧保存路径列表、视频原fps、时长
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")
        
        # 获取视频基础信息
        original_fps = cap.get(cv2.CAP_PROP_FPS)  # 原视频帧率
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 总帧数
        duration = total_frames / original_fps  # 视频时长（秒）
        
        # 计算采样间隔（每隔多少帧取1帧）
        frame_interval = max(1, int(original_fps / sample_fps))
        frame_paths = []
        frame_count = 0
        
        # 逐帧读取并采样
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            # 按间隔采样帧
            if frame_count % frame_interval == 0:
                frame_name = f"{Path(video_path).stem}_frame_{frame_count}.jpg"
                frame_path = os.path.join(self.frame_output_dir, frame_name)
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
            frame_count += 1
        
        cap.release()
        
        # 生成视频帧张量（模拟模型输入格式，224x224是CNN常用输入尺寸）
        # 实际项目中可将帧resize到224x224并转为tensor
        sample_frame = cv2.imread(frame_paths[0]) if frame_paths else np.zeros((224, 224, 3))
        resized_frame = cv2.resize(sample_frame, (224, 224))
        video_tensor_shape = f"tensor_shape_{resized_frame.shape[0]}x{resized_frame.shape[1]}"
        
        return video_tensor_shape, frame_paths, original_fps, duration

    def asr_transcribe(self, audio_path):
        """
        使用Whisper进行语音转写（ASR）
        :param audio_path: 音频路径
        :return: 转写的文本内容
        """
        try:
            # 转写（自动识别语言，支持中英混合）
            result = self.asr_model.transcribe(audio_path)
            # result = self.asr_model.transcribe(audio_path, language="zh")
            return result["text"].strip()
        except Exception as e:
            raise RuntimeError(f"ASR转写失败: {str(e)}")

    def process(self, video_path):
        """
        完整预处理流程（替代原模拟逻辑）
        :param video_path: 输入视频路径
        :return: 包含帧、音频、ASR文本、元数据的字典
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        try:
            # 1. 提取音频
            audio_path = self.extract_audio(video_path)
            # 2. 视频分帧，获取帧信息和视频元数据
            video_tensor_shape, frame_paths, original_fps, duration = self.extract_frames(video_path)
            # 3. ASR语音转写
            asr_text = self.asr_transcribe(audio_path)

            # 构造音频张量描述（模拟模型输入格式）
            audio_tensor_shape = "tensor_shape_16k"  # 16k采样率的音频张量

            return {
                "video_tensor": video_tensor_shape,  # 帧张量形状
                "audio_tensor": audio_tensor_shape,  # 音频张量形状
                "frame_paths": frame_paths,          # 分帧保存路径（可用于后续模型输入）
                "audio_path": audio_path,            # 提取的音频路径
                "meta": {
                    "text": asr_text,                # 真实ASR转写文本（替代模拟文本）
                    "duration": f"{duration:.1f}s",  # 真实视频时长
                    "fps": original_fps,             # 真实视频帧率
                    "frame_count": len(frame_paths)  # 提取的帧数量
                }
            }
        except Exception as e:
            print(f"预处理失败: {str(e)}")
            # 失败时返回基础结构，避免系统崩溃
            return {
                "video_tensor": "tensor_shape_224x224",
                "audio_tensor": "tensor_shape_16k",
                "meta": {
                    "text": f"预处理错误: {str(e)}",
                    "duration": "0s",
                    "fps": 0
                }
            }