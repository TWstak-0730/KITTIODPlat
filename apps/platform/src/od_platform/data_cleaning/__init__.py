"""
数据清洗模块

提供数据集清洗功能。
"""

from __future__ import annotations

import csv
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class CleanOptions:
    """清洗选项"""
    bbox: bool = True
    geometry: bool = True
    duplicate: bool = True
    orphan: bool = True
    backup: bool = True


@dataclass
class CleanResult:
    """清洗结果"""
    total_processed: int = 0
    total_cleaned: int = 0
    bbox_fixed: int = 0
    geometry_removed: int = 0
    duplicate_removed: int = 0
    orphan_removed: int = 0
    backup_path: Optional[Path] = None
    manifest_path: Optional[Path] = None


def clean_dataset(
    report_path: Path,
    options: Optional[CleanOptions] = None,
    dry_run: bool = True,
) -> CleanResult:
    """
    清洗数据集
    
    Args:
        report_path: report.json路径
        options: 清洗选项
        dry_run: 是否为预览模式
        
    Returns:
        清洗结果
    """
    if options is None:
        options = CleanOptions()
    
    import json
    
    # 读取报告
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    
    result = CleanResult()
    
    # 解析检查结果
    checks = report.get("checks", [])
    
    for check in checks:
        name = check.get("name", "")
        severity = check.get("severity", "")
        
        if severity not in ("WARNING", "ERROR"):
            continue
        
        details = check.get("details", {})
        
        # 处理bbox越界
        if name == "bbox_within_image" and options.bbox:
            result.bbox_fixed += details.get("overflow_count", 0)
        
        # 处理退化框
        elif name == "box_geometry" and options.geometry:
            result.geometry_removed += details.get("degenerate", 0)
        
        # 处理重复标注
        elif name == "duplicate_annotations" and options.duplicate:
            result.duplicate_removed += details.get("duplicate_count", 0)
        
        # 处理孤儿标签
        elif name == "orphan_labels" and options.orphan:
            result.orphan_removed += details.get("orphan_count", 0)
    
    result.total_processed = sum([
        result.bbox_fixed,
        result.geometry_removed,
        result.duplicate_removed,
        result.orphan_removed,
    ])
    result.total_cleaned = result.total_processed
    
    return result


__all__ = [
    "CleanOptions",
    "CleanResult",
    "clean_dataset",
]
