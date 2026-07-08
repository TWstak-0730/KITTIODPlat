"""
HUD覆盖层

提供FPS计数器和HUD信息绘制。
"""

from __future__ import annotations

import time
from collections import deque
from typing import Tuple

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


class Metrics:
    """推理指标"""
    
    def __init__(self):
        self.capture = FPSCounter()
        self.infer = FPSCounter()
        self.render = FPSCounter()
        self.loop = FPSCounter()


def draw_hud(
    img: np.ndarray,
    fps: float,
    detections: int,
    device: str = "cpu",
    position: Tuple[int, int] = (10, 30),
    color: Tuple[int, int, int] = (0, 255, 0),
) -> None:
    """绘制HUD信息"""
    x, y = position
    cv2.putText(img, f"FPS: {fps:.1f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, f"Detections: {detections}", (x, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, f"Device: {device}", (x, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_pause(img: np.ndarray) -> None:
    """绘制暂停提示"""
    h, w = img.shape[:2]
    cv2.putText(img, "PAUSED", (w // 2 - 50, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
