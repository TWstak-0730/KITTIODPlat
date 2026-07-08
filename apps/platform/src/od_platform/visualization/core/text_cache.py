"""
文本尺寸预计算缓存

启动期一次性计算所有标签文本尺寸，运行期 O(1) 查表。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# 默认字体路径
_DEFAULT_FONT_NAME = "LXGWWenKai-Bold"


def _resolve_font_path(font_path: Optional[str] = None) -> str:
    """解析字体路径"""
    if font_path:
        return font_path
    
    # 尝试系统字体
    try:
        # macOS
        import platform
        if platform.system() == "Darwin":
            candidates = [
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/STHeiti Light.ttc",
            ]
        elif platform.system() == "Windows":
            candidates = [
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/simhei.ttf",
            ]
        else:
            candidates = [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
        
        for candidate in candidates:
            if Path(candidate).exists():
                return candidate
    except Exception:
        pass
    
    # 回退到PIL默认字体
    return ""


class TextSizeCache:
    """文本尺寸预计算缓存"""
    
    def __init__(
        self,
        labels: List[str],
        label_mapping: Optional[Dict[str, str]] = None,
        font_path: Optional[str] = None,
        font_sizes: Optional[Tuple[int, ...]] = None,
        confidence_template: str = "99.0%",
    ):
        self.font_path = _resolve_font_path(font_path)
        self.label_mapping = label_mapping or {}
        self.font_sizes = font_sizes or tuple(range(12, 30, 1))
        self.confidence_template = confidence_template
        
        self._size_cache: Dict[Tuple[str, int], Tuple[int, int]] = {}
        self._font_cache: Dict[int, ImageFont.FreeTypeFont] = {}
        
        self._precompute(labels)
    
    def _load_font(self, size: int) -> ImageFont.FreeTypeFont:
        """加载字体"""
        try:
            if self.font_path:
                return ImageFont.truetype(self.font_path, size)
        except OSError:
            pass
        
        return ImageFont.load_default()
    
    def _precompute(self, labels: List[str]) -> None:
        """预计算所有标签的文本尺寸"""
        # 加载字体
        for size in self.font_sizes:
            self._font_cache[size] = self._load_font(size)
        
        # 准备测量图像
        measure_img = Image.new("RGB", (1, 1))
        measure_draw = ImageDraw.Draw(measure_img)
        
        # 收集所有显示标签
        display_labels = set(labels)
        for label in labels:
            if label in self.label_mapping:
                display_labels.add(self.label_mapping[label])
        
        # 预计算尺寸
        for display_label in display_labels:
            full_text = f"{display_label} {self.confidence_template}"
            
            for size in self.font_sizes:
                font = self._font_cache[size]
                bbox = measure_draw.textbbox((0, 0), full_text, font=font)
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                self._size_cache[(display_label, size)] = (width, height)
    
    def get_size(self, display_label: str, font_size: int) -> Tuple[int, int]:
        """获取文本尺寸"""
        key = (display_label, font_size)
        if key in self._size_cache:
            return self._size_cache[key]
        
        # 找最近的字号
        nearest_size = min(self.font_sizes, key=lambda s: abs(s - font_size))
        fallback_key = (display_label, nearest_size)
        
        if fallback_key in self._size_cache:
            w, h = self._size_cache[fallback_key]
            scale = font_size / nearest_size
            return int(w * scale), int(h * scale)
        
        return (100, 30)
    
    def get_font(self, font_size: int) -> ImageFont.FreeTypeFont:
        """获取缓存的字体"""
        if font_size in self._font_cache:
            return self._font_cache[font_size]
        
        font = self._load_font(font_size)
        self._font_cache[font_size] = font
        return font
