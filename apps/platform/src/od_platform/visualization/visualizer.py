"""
美化可视化器

YOLO检测结果美化可视化，支持中英文、圆角框、标签映射
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from od_platform.visualization.core.data_types import Detection, DrawStyle
from od_platform.visualization.core.draw_utils import LayoutCalculator, RoundedRect
from od_platform.visualization.core.renderers import PillowTextRenderer


class BeautifyVisualizer:
    """YOLO检测结果美化可视化器"""
    
    def __init__(
        self,
        labels: List[str],
        label_mapping: Optional[Dict[str, str]] = None,
        color_mapping: Optional[Dict[str, Tuple[int, int, int]]] = None,
        default_color: Tuple[int, int, int] = (0, 255, 0),
        font_path: Optional[str] = None,
    ):
        """初始化美化可视化器
        
        Args:
            labels: 标签列表
            label_mapping: 标签映射字典（如 {"person": "人员"}）
            color_mapping: 颜色映射字典
            default_color: 默认颜色（BGR）
            font_path: 字体路径
        """
        self.label_mapping = label_mapping or {}
        self.color_mapping = color_mapping or {}
        self.default_color = default_color
        self._renderer = PillowTextRenderer(font_path=font_path)
    
    def draw(
        self,
        image: np.ndarray,
        detections: List[Detection],
        style: Optional[DrawStyle] = None,
        use_label_mapping: bool = False,
    ) -> np.ndarray:
        """美化绘制检测结果
        
        Args:
            image: 输入图像（BGR）
            detections: 检测结果列表
            style: 绘制样式（None则自动生成）
            use_label_mapping: 是否使用标签映射
            
        Returns:
            绘制后的图像（BGR）
        """
        if not detections:
            return image.copy()
        
        h, w = image.shape[:2]
        style = style or DrawStyle.from_image_size(h, w)
        
        result = image.copy()
        texts = []
        
        for det in detections:
            x1, y1, x2, y2 = det.box
            color = self.color_mapping.get(det.label, det.color or self.default_color)
            
            # 获取显示标签
            display_label = (
                self.label_mapping.get(det.label, det.label)
                if use_label_mapping
                else det.label
            )
            label_text = f"{display_label} {det.confidence * 100:.1f}%"
            
            # 计算标签布局
            text_size = self._renderer.get_text_size(display_label, style)
            layout = LayoutCalculator.compute(det.box, text_size, (h, w), style)
            
            # 计算圆角配置
            det_corners = LayoutCalculator.get_corners(layout, for_detection=True)
            label_corners = LayoutCalculator.get_corners(layout, for_detection=False)
            
            # 1. 绘制检测框（圆角边框）
            RoundedRect.bordered(
                result, (x1, y1), (x2, y2),
                color, style.line_width, style.radius, det_corners,
            )
            
            # 2. 绘制标签背景（圆角填充）
            lx1, ly1, lx2, ly2 = layout.box
            RoundedRect.filled(
                result, (lx1, ly1), (lx2, ly2),
                color, style.radius, label_corners,
            )
            
            # 3. 收集文本
            texts.append((label_text, layout.text_pos, style.text_color))
        
        # 4. 批量渲染文本
        if texts:
            result = self._renderer.render_batch(result, texts, style)
        
        return result
    
    @staticmethod
    def from_yolo_results(
        boxes: np.ndarray,
        confidences: np.ndarray,
        labels: List[str],
        color_mapping: Optional[Dict[str, Tuple[int, int, int]]] = None,
    ) -> List[Detection]:
        """从YOLO推理结果创建Detection列表"""
        color_mapping = color_mapping or {}
        return [
            Detection(
                box=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                confidence=float(conf),
                label=label,
                color=color_mapping.get(label, (0, 255, 0)),
            )
            for box, conf, label in zip(boxes, confidences, labels)
        ]
