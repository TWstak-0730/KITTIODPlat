"""
格式转换调度层

提供统一的转换入口函数。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from od_platform.common.performance_utils import time_it
from od_platform.data_pipeline.convert.registry import get_converter, ConvertOptions


@time_it(iterations=1, name="格式转换")
def convert_data_to_yolo(
    input_dir: Path,
    output_labels_dir: Path,
    annotation_format: str,
    options: ConvertOptions | None = None,
    *,
    task: str = "detect",
) -> list[str]:
    """
    将指定格式的标注转换为 YOLO 格式
    
    Args:
        input_dir: 输入标注目录
        output_labels_dir: 输出标签目录
        annotation_format: 标注格式名称
        options: 转换选项
        task: 任务类型
        
    Returns:
        类名列表
    """
    entry = get_converter(annotation_format, task)
    
    if options is None:
        options = ConvertOptions(task=task)
    
    return entry.func(input_dir, output_labels_dir, options)
