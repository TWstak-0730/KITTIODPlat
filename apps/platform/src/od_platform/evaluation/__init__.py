"""
评估模块

提供YOLO模型评估功能。
"""

from od_platform.evaluation.service import ValService, evaluate_yolo, ValResult

__all__ = [
    "ValService",
    "evaluate_yolo",
    "ValResult",
]
