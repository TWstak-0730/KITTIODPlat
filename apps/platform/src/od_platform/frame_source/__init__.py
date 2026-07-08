"""
帧源模块

提供统一的视频/图片/摄像头帧输入抽象。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np


@dataclass
class Frame:
    """帧数据"""
    image: np.ndarray
    frame_idx: int
    source_id: str
    timestamp: float
    metadata: dict[str, Any] | None = None


class FrameSource(ABC):
    """帧源基类"""
    
    def __init__(self, source_id: str):
        self.source_id = source_id
        self._frame_count = 0
    
    @abstractmethod
    def open(self) -> None:
        """打开帧源"""
        pass
    
    @abstractmethod
    def __iter__(self) -> Iterator[Frame]:
        """迭代帧"""
        pass
    
    @abstractmethod
    def close(self) -> None:
        """关闭帧源"""
        pass
    
    def __enter__(self):
        self.open()
        return self
    
    def __exit__(self, *args):
        self.close()
    
    @property
    def is_open(self) -> bool:
        return False
    
    @property
    def frame_count(self) -> int:
        return self._frame_count
    
    def get_source_type(self) -> str:
        return "unknown"


class ImageSource(FrameSource):
    """单张/多张图片源"""
    
    def __init__(self, source: str | Path, source_id: str | None = None):
        super().__init__(source_id or str(source))
        self._source = Path(source) if isinstance(source, str) else source
        self._images: list[Path] = []
        self._current_idx = 0
    
    def open(self) -> None:
        if self._source.is_file():
            self._images = [self._source]
        elif self._source.is_dir():
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
            self._images = sorted([
                p for p in self._source.iterdir()
                if p.suffix.lower() in exts
            ])
        else:
            raise FileNotFoundError(f"源不存在: {self._source}")
        
        if not self._images:
            raise ValueError(f"未找到图片文件: {self._source}")
        
        self._current_idx = 0
    
    def __iter__(self) -> Iterator[Frame]:
        import cv2
        
        for img_path in self._images:
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            
            frame = Frame(
                image=image,
                frame_idx=self._frame_count,
                source_id=self.source_id,
                timestamp=time.time(),
                metadata={"path": str(img_path)},
            )
            self._frame_count += 1
            yield frame
    
    def close(self) -> None:
        self._images = []
    
    def get_source_type(self) -> str:
        return "image"


class VideoSource(FrameSource):
    """视频文件源"""
    
    def __init__(self, source: str | Path, source_id: str | None = None):
        super().__init__(source_id or str(source))
        self._source = str(source)
        self._cap: Any = None
    
    def open(self) -> None:
        import cv2
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开视频: {self._source}")
    
    def __iter__(self) -> Iterator[Frame]:
        import cv2
        
        while True:
            ret, image = self._cap.read()
            if not ret:
                break
            
            frame = Frame(
                image=image,
                frame_idx=self._frame_count,
                source_id=self.source_id,
                timestamp=time.time(),
            )
            self._frame_count += 1
            yield frame
    
    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
    
    def get_source_type(self) -> str:
        return "video"


class CameraSource(FrameSource):
    """摄像头源"""
    
    def __init__(self, device: int = 0, source_id: str | None = None):
        super().__init__(source_id or f"camera_{device}")
        self._device = device
        self._cap: Any = None
    
    def open(self) -> None:
        import cv2
        self._cap = cv2.VideoCapture(self._device)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开摄像头: {self._device}")
    
    def __iter__(self) -> Iterator[Frame]:
        import cv2
        
        while True:
            ret, image = self._cap.read()
            if not ret:
                break
            
            frame = Frame(
                image=image,
                frame_idx=self._frame_count,
                source_id=self.source_id,
                timestamp=time.time(),
            )
            self._frame_count += 1
            yield frame
    
    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
    
    def get_source_type(self) -> str:
        return "camera"


def create_frame_source(
    source: str | int | Path,
    *,
    source_id: str | None = None,
) -> FrameSource:
    """
    工厂函数：根据source类型创建合适的FrameSource
    
    Args:
        source: 输入源（图片路径/视频路径/摄像头ID/目录路径）
        source_id: 源标识
        
    Returns:
        FrameSource实例
    """
    if isinstance(source, int):
        return CameraSource(device=source, source_id=source_id)
    
    source_str = str(source)
    
    # 检查是否是URL
    if source_str.startswith(("rtsp://", "http://", "https://")):
        return VideoSource(source=source_str, source_id=source_id)
    
    path = Path(source_str)
    
    if not path.exists():
        # 尝试作为数字（摄像头ID）
        try:
            device_id = int(source_str)
            return CameraSource(device=device_id, source_id=source_id)
        except ValueError:
            pass
        raise FileNotFoundError(f"源不存在: {source}")
    
    if path.is_dir():
        # 检查目录中是否有视频文件
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}
        has_video = any(f.suffix.lower() in video_exts for f in path.iterdir())
        if has_video:
            # 目录中有视频，取第一个
            for f in sorted(path.iterdir()):
                if f.suffix.lower() in video_exts:
                    return VideoSource(source=f, source_id=source_id)
        
        # 否则作为图片目录
        return ImageSource(source=path, source_id=source_id)
    
    # 文件
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}
    if path.suffix.lower() in video_exts:
        return VideoSource(source=path, source_id=source_id)
    
    # 默认作为图片
    return ImageSource(source=path, source_id=source_id)
