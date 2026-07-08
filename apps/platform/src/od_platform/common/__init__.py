"""
ODPlatform 公共基础设施模块

提供整个平台共享的工具类，包括路径管理、日志系统、字符串处理、系统信息采集等。
"""

from od_platform.common.paths import ROOT_DIR, APP_DIR, is_protected
from od_platform.common.logging_utils import get_logger
from od_platform.common.string_utils import get_display_width, pad_to_width
from od_platform.common.system_utils import get_basic_device_info
from od_platform.common.performance_utils import time_it

__all__ = [
    # paths
    "ROOT_DIR",
    "APP_DIR",
    "is_protected",
    # logging
    "get_logger",
    # string
    "get_display_width",
    "pad_to_width",
    # system
    "get_basic_device_info",
    # performance
    "time_it",
]
