"""
标签记录解析基础设施

提供标签文件的解析和验证功能。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class LabelRecord:
    """标签记录"""
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float
    line_number: int
    raw_line: str


def parse_label_file(
    label_path: Path,
    nc: int = 0,
    task_type: str = "detect",
) -> List[LabelRecord]:
    """
    解析标签文件
    
    Args:
        label_path: 标签文件路径
        nc: 类别数量（用于校验）
        task_type: 任务类型
        
    Returns:
        标签记录列表
    """
    records = []
    
    if not label_path.exists():
        return records
    
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) < 5:
                    continue
                
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    record = LabelRecord(
                        class_id=class_id,
                        x_center=x_center,
                        y_center=y_center,
                        width=width,
                        height=height,
                        line_number=line_num,
                        raw_line=line,
                    )
                    records.append(record)
                except (ValueError, IndexError):
                    continue
    except Exception as e:
        logger.warning(f"解析标签文件失败 {label_path}: {e}")
    
    return records


def validate_label_record(
    record: LabelRecord,
    nc: int = 0,
) -> Optional[str]:
    """
    验证标签记录
    
    Args:
        record: 标签记录
        nc: 类别数量
        
    Returns:
        错误信息，验证通过返回None
    """
    # 检查类别ID
    if nc > 0 and (record.class_id < 0 or record.class_id >= nc):
        return f"类别ID越界: {record.class_id} (范围: 0-{nc-1})"
    
    # 检查坐标范围
    if not (0 <= record.x_center <= 1):
        return f"x_center越界: {record.x_center}"
    
    if not (0 <= record.y_center <= 1):
        return f"y_center越界: {record.y_center}"
    
    if not (0 < record.width <= 1):
        return f"width越界: {record.width}"
    
    if not (0 < record.height <= 1):
        return f"height越界: {record.height}"
    
    return None
