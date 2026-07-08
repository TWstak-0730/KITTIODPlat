"""
训练模块

提供YOLO模型训练功能。
"""

from od_platform.training.service import TrainService, train_yolo
from od_platform.common.result import TrainResult, TrainMetrics

__all__ = [
    "TrainService",
    "TrainResult",
    "TrainMetrics",
    "train_yolo",
]
