"""
划分数据集子系统
"""

from od_platform.data_pipeline.split.manifest import SplitManifest, PairList
from od_platform.data_pipeline.split.strategy_registry import get_strategy, list_strategies, SplitOptions

__all__ = [
    "SplitManifest",
    "PairList",
    "get_strategy",
    "list_strategies",
    "SplitOptions",
]
