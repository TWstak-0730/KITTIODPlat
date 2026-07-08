"""
训练模块

提供YOLO模型训练功能。
"""

from od_platform.training.service import TrainService, train_yolo, TrainRunResult, TrainRunContext
from od_platform.training.archive import archive_checkpoints
from od_platform.training.plot_training import plot_training_results, TrainingPlotResult
from od_platform.common.result import TrainMetrics

__all__ = [
    "TrainService",
    "train_yolo",
    "TrainRunResult",
    "TrainRunContext",
    "archive_checkpoints",
    "plot_training_results",
    "TrainingPlotResult",
    "TrainMetrics",
]
