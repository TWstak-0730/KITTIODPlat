"""
运行配置子系统

提供基于Pydantic的配置管理功能。
"""

from od_platform.runtime_config.base import BaseConfig
from od_platform.runtime_config.train import YOLOTrainConfig
from od_platform.runtime_config.val import YOLOValConfig
from od_platform.runtime_config.infer import YOLOInferConfig
from od_platform.runtime_config.loaders import YAMLLoader, CLILoader, drop_none
from od_platform.runtime_config.merger import ConfigMerger, ConfigSource, ConfigMetadata
from od_platform.runtime_config.registry import get_config_entry, list_config_names, CONFIG_REGISTRY
from od_platform.runtime_config.api import build_train_config, build_val_config, build_infer_config
from od_platform.runtime_config.generator import ConfigGenerator

__all__ = [
    # 配置类
    "BaseConfig",
    "YOLOTrainConfig",
    "YOLOValConfig",
    "YOLOInferConfig",
    # 加载器
    "YAMLLoader",
    "CLILoader",
    "drop_none",
    # 合并器
    "ConfigMerger",
    "ConfigSource",
    "ConfigMetadata",
    # 注册表
    "get_config_entry",
    "list_config_names",
    "CONFIG_REGISTRY",
    # API
    "build_train_config",
    "build_val_config",
    "build_infer_config",
    # 生成器
    "ConfigGenerator",
]
