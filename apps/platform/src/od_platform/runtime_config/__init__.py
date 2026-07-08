"""
运行配置子系统

提供基于Pydantic的配置管理功能。
"""

from od_platform.runtime_config.base import BaseConfig
from od_platform.runtime_config.train import YOLOTrainConfig
from od_platform.runtime_config.val import YOLOValConfig
from od_platform.runtime_config.infer import YOLOInferConfig
from od_platform.runtime_config.api import build_train_config, build_val_config, build_infer_config

__all__ = [
    "BaseConfig",
    "YOLOTrainConfig",
    "YOLOValConfig",
    "YOLOInferConfig",
    "build_train_config",
    "build_val_config",
    "build_infer_config",
]
