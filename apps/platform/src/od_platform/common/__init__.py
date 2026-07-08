"""
ODPlatform 公共基础设施模块

提供整个平台共享的工具类，包括路径管理、日志系统、字符串处理、系统信息采集等。
"""

from od_platform.common.paths import (
    ROOT_DIR,
    APP_DIR,
    DATA_DIR,
    MODELS_DIR,
    RUNS_DIR,
    RESOURCES_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    PRETRAINED_MODELS_DIR,
    TRAINED_MODELS_DIR,
    CHECKPOINTS_DIR,
    CONFIGS_DIR,
    DATASET_CONFIGS_DIR,
    RUNTIME_CONFIGS_DIR,
    YAMLS_DIR,
    LOGGING_DIR,
    META_LOGGING_DIR,
    VALIDATION_RUNS_DIR,
    PROTECTED_DIRS,
    is_protected,
    get_dirs_to_initialize,
    get_dirs_to_reset,
    dataset_processed_dir,
    dataset_yaml_path,
    runtime_config_path,
    pipeline_config_path,
    validation_run_dir,
)
from od_platform.common.logging_utils import get_logger, ROOT_LOGGER_NAME
from od_platform.common.string_utils import get_display_width, pad_to_width
from od_platform.common.system_utils import get_basic_device_info
from od_platform.common.performance_utils import time_it, measure_time, Timer

__all__ = [
    # paths - 基础路径
    "ROOT_DIR",
    "APP_DIR",
    "DATA_DIR",
    "MODELS_DIR",
    "RUNS_DIR",
    "RESOURCES_DIR",
    # paths - 数据目录
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "TRAIN_DIR",
    "VAL_DIR",
    "TEST_DIR",
    # paths - 模型目录
    "PRETRAINED_MODELS_DIR",
    "TRAINED_MODELS_DIR",
    "CHECKPOINTS_DIR",
    # paths - 配置目录
    "CONFIGS_DIR",
    "DATASET_CONFIGS_DIR",
    "RUNTIME_CONFIGS_DIR",
    "YAMLS_DIR",
    # paths - 其他目录
    "LOGGING_DIR",
    "META_LOGGING_DIR",
    "VALIDATION_RUNS_DIR",
    # paths - 工具
    "PROTECTED_DIRS",
    "is_protected",
    "get_dirs_to_initialize",
    "get_dirs_to_reset",
    "dataset_processed_dir",
    "dataset_yaml_path",
    "runtime_config_path",
    "pipeline_config_path",
    "validation_run_dir",
    # logging
    "get_logger",
    "ROOT_LOGGER_NAME",
    # string
    "get_display_width",
    "pad_to_width",
    # system
    "get_basic_device_info",
    # performance
    "time_it",
    "measure_time",
    "Timer",
]
