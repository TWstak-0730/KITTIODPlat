"""
文本渲染器

Pillow绘制文本，支持中英文，无BGR<->RGB转换
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from od_platform.visualization.core.data_types import DrawStyle

logger = logging.getLogger(__name__)

# 默认字体路径
_DEFAULT_FONT_PATH = None


class PillowTextRenderer:
    """Pillow文本渲染器"""
    
    def __init__(self, font_path: Optional[str] = None):
        self._font_path = font_path
        self._font_cache = {}
    
    def render_batch(
        self,
        img: np.ndarray,
        texts: List[Tuple[str, Tuple[int, int], Tuple[int, int, int]]],
        style: DrawStyle,
    ) -> np.ndarray:
        """批量渲染文本
        
        Args:
            img: BGR图像
            texts: [(text, position, color_bgr), ...]
            style: 绘制样式
            
        Returns:
            绘制后的BGR图像
        """
        if not texts:
            return img
        
        pil_img = Image.fromarray(img)
        draw = ImageDraw.Draw(pil_img)
        font = self._get_font(style.font_size)
        
        for text, pos, color in texts:
            draw.text(pos, text, font=font, fill=color)
        
        return np.array(pil_img)
    
    def _get_font(self, font_size: int) -> ImageFont.FreeTypeFont:
        """获取字体"""
        if font_size in self._font_cache:
            return self._font_cache[font_size]
        
        try:
            if self._font_path:
                font = ImageFont.truetype(self._font_path, font_size)
            else:
                # 尝试系统字体
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()
        
        self._font_cache[font_size] = font
        return font
