"""
推理输出适配器

提供推理结果的输出接口。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class OutputSink(ABC):
    """输出适配器基类"""
    
    def open(self, output_dir: Path, source_type: str = "image") -> None:
        """打开输出"""
        pass
    
    @abstractmethod
    def write(self, frame: Any, annotated: np.ndarray) -> None:
        """写入帧"""
        pass
    
    def close(self) -> None:
        """关闭"""
        pass


class NullSink(OutputSink):
    """空输出适配器（不保存）"""
    
    def write(self, frame: Any, annotated: np.ndarray) -> None:
        pass


class LocalFileSink(OutputSink):
    """本地文件输出适配器"""
    
    def __init__(self, output_dir: Path | None = None):
        self.output_dir = output_dir
        self._frame_idx = 0
    
    def open(self, output_dir: Path, source_type: str = "image") -> None:
        """打开输出目录"""
        if self.output_dir is None:
            self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._frame_idx = 0
    
    def write(self, frame: Any, annotated: np.ndarray) -> None:
        """保存帧到文件"""
        import cv2
        if self.output_dir is None:
            return
        save_path = self.output_dir / f"frame_{self._frame_idx:06d}.jpg"
        cv2.imwrite(str(save_path), annotated)
        self._frame_idx += 1
