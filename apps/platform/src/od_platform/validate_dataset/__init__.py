"""
数据验证子系统

提供数据集质量检查功能。
"""

from od_platform.validate_dataset.registry import (
    CheckResult,
    CheckSeverity,
    CheckReport,
    ValidationOptions,
)
from od_platform.validate_dataset.report import ValidationReport
from od_platform.validate_dataset.service import (
    validate_dataset,
    validate_dataset_or_raise,
    should_block,
)
from od_platform.validate_dataset.render import render_to_logger

__all__ = [
    "CheckResult",
    "CheckSeverity",
    "CheckReport",
    "ValidationOptions",
    "ValidationReport",
    "validate_dataset",
    "validate_dataset_or_raise",
    "should_block",
    "render_to_logger",
]
