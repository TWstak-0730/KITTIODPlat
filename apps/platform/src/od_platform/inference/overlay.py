"""
HUD覆盖层

提供FPS计数器、Metrics和HUD信息绘制。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import cv2
import numpy as np


class FPSCounter:
    """FPS计数器"""
    
    def __init__(self, window_size: int = 30):
        self._window_size = window_size
        self._timestamps: deque = deque(maxlen=window_size)
    
    def update(self) -> None:
        """更新计数器"""
        self._timestamps.append(time.perf_counter())
    
    @property
    def fps(self) -> float:
        """当前FPS"""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


@dataclass
class SpeedStats:
    """速度统计"""
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0


class Metrics:
    """推理指标集合"""
    
    def __init__(self):
        self.capture = FPSCounter()
        self.infer = FPSCounter()
        self.render = FPSCounter()
        self.loop = FPSCounter()
        self._speed_stats = SpeedStats()
    
    def add_speed(self, speed: Any) -> None:
        """添加速度数据"""
        if speed is not None:
            if hasattr(speed, 'preprocess'):
                self._speed_stats.preprocess_ms = speed.preprocess
            if hasattr(speed, 'inference'):
                self._speed_stats.inference_ms = speed.inference
            if hasattr(speed, 'postprocess'):
                self._speed_stats.postprocess_ms = speed.postprocess
    
    def snapshot(self) -> Dict[str, Any]:
        """获取指标快照"""
        return {
            "capture_fps": self.capture.fps,
            "infer_fps": self.infer.fps,
            "render_fps": self.render.fps,
            "loop_fps": self.loop.fps,
            "current_fps": self.loop.fps,
            "speed_ms": {
                "preprocess": self._speed_stats.preprocess_ms,
                "inference": self._speed_stats.inference_ms,
                "postprocess": self._speed_stats.postprocess_ms,
            },
        }


def draw_hud(
    img: np.ndarray,
    metrics: Metrics,
    n_dets: int = 0,
    show_info: bool = True,
    recording: bool = False,
    position: Tuple[int, int] = (10, 30),
    color: Tuple[int, int, int] = (0, 255, 0),
) -> None:
    """绘制HUD信息"""
    if not show_info:
        return
    
    x, y = position
    snapshot = metrics.snapshot()
    
    cv2.putText(img, f"FPS: {snapshot['loop_fps']:.1f}", (x, y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, f"Detections: {n_dets}", (x, y + 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    if recording:
        cv2.putText(img, "REC", (x + 200, y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def draw_pause(img: np.ndarray) -> None:
    """绘制暂停提示"""
    h, w = img.shape[:2]
    cv2.putText(img, "PAUSED", (w // 2 - 50, h // 2), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
