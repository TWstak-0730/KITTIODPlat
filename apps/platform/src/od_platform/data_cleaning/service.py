"""
数据清洗服务
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from od_platform.data_cleaning import CleanOptions, CleanResult, clean_dataset_from_report

logger = logging.getLogger(__name__)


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
    if not report_path.exists():
        raise FileNotFoundError(f"报告文件不存在: {report_path}")
    
    logger.info(f"开始清洗数据集 (dry_run={dry_run})")
    logger.info(f"报告文件: {report_path}")
    
    result = clean_dataset_from_report(report_path, options, dry_run)
    
    logger.info(f"清洗完成:")
    logger.info(f"  处理项目: {result.total_processed}")
    logger.info(f"  清洗项目: {result.total_cleaned}")
    logger.info(f"  BBOX修复: {result.bbox_fixed}")
    logger.info(f"  几何删除: {result.geometry_removed}")
    logger.info(f"  重复删除: {result.duplicate_removed}")
    logger.info(f"  孤儿删除: {result.orphan_removed}")
    
    return result
