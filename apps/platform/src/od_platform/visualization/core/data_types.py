"""
核心数据类型

Detection: 单个检测结果
DrawStyle: 绘制样式配置
LabelPosition: 标签位置枚举
LabelLayout: 标签布局信息
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


@dataclass
class Detection:
    """单个检测结果"""
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    label: str
    color: Tuple[int, int, int] = (0, 255, 0)  # BGR


class LabelPosition(Enum):
    """标签相对检测框的位置"""
    ABOVE = auto()
    INSIDE_TOP = auto()
    BELOW = auto()


@dataclass
class LabelLayout:
    """标签布局信息"""
    box: Tuple[int, int, int, int]
    text_pos: Tuple[int, int]
    position: LabelPosition
    align_right: bool = False
    label_wider: bool = False


class DrawStyle(BaseModel):
    """绘制样式配置"""
    
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        frozen=False,
    )
    
    font_size: int = Field(default=26, gt=0, le=500)
    line_width: int = Field(default=2, gt=0, le=50)
    padding_x: int = Field(default=10, ge=0, le=500)
    padding_y: int = Field(default=10, ge=0, le=500)
    radius: int = Field(default=8, ge=0, le=500)
    text_color: Tuple[int, int, int] = Field(default=(0, 0, 0))
    
    @field_validator("text_color")
    @classmethod
    def _validate_color(cls, v: Tuple[int, int, int]) -> Tuple[int, int, int]:
        for c in v:
            if not isinstance(c, int) or not (0 <= c <= 255):
                raise ValueError(f"text_color 每个分量必须是 0-255, 得到 {v}")
        return v
    
    @classmethod
    def from_image_size(
        cls,
        height: int,
        width: int,
        ref_dim: int = 720,
        base_font_size: int = 26,
        base_line_width: int = 2,
        base_padding_x: int = 10,
        base_padding_y: int = 10,
        base_radius: int = 8,
        **kwargs,
    ) -> "DrawStyle":
        """根据图像尺寸自适应计算样式参数"""
        scale = min(height, width) / max(ref_dim, 1)
        params = {
            "font_size": max(10, int(base_font_size * scale)),
            "line_width": max(1, int(base_line_width * scale)),
            "padding_x": max(5, int(base_padding_x * scale)),
            "padding_y": max(5, int(base_padding_y * scale)),
            "radius": max(3, int(base_radius * scale)),
        }
        params.update(kwargs)
        return cls(**params)
