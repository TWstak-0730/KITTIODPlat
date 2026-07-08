"""
推理钩子系统

提供推理生命周期回调功能。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class FrameEvent:
    """帧事件"""
    frame_idx: int
    image: np.ndarray
    annotated: Optional[np.ndarray] = None
    n_detections: int = 0
    detections: Optional[list] = None


@dataclass
class ProgressEvent:
    """进度事件"""
    frame_idx: int
    total_frames: int
    elapsed: float


class InferHooks:
    """推理钩子集合"""
    
    def __init__(self):
        self.on_frame: Optional[Callable[[FrameEvent], None]] = None
        self.on_progress: Optional[Callable[[ProgressEvent], None]] = None
        self.on_complete: Optional[Callable[[Any], None]] = None
        self.on_error: Optional[Callable[[Exception], None]] = None
    
    def fire_frame(self, event: FrameEvent) -> None:
        """触发帧事件"""
        if self.on_frame:
            self.on_frame(event)
    
    def fire_progress(self, event: ProgressEvent) -> None:
        """触发进度事件"""
        if self.on_progress:
            self.on_progress(event)
    
    def fire_complete(self, result: Any) -> None:
        """触发完成事件"""
        if self.on_complete:
            self.on_complete(result)
    
    def fire_error(self, error: Exception) -> None:
        """触发错误事件"""
        if self.on_error:
            self.on_error(error)
