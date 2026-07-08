"""
划分策略注册表

提供划分策略的注册、查询和自动发现功能。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from od_platform.data_pipeline.split.manifest import PairList, SplitManifest

# 注册表单例
_STRATEGY_REGISTRY: dict[str, StrategyEntry] = {}
_loaded = False


@dataclass
class SplitOptions:
    """划分选项"""
    train_rate: float = 0.8
    val_rate: float = 0.1
    random_state: int = 1210
    labels_per_image: dict[str, list[str]] | None = None
    group_per_image: dict[str, str] | None = None


@dataclass(frozen=True)
class StrategyEntry:
    """策略条目"""
    func: Callable[..., SplitManifest]
    requires_labels: bool = False


def register_strategy(name: str, requires_labels: bool = False):
    """注册策略装饰器"""
    def decorator(func):
        entry = StrategyEntry(func=func, requires_labels=requires_labels)
        _STRATEGY_REGISTRY[name] = entry
        return func
    return decorator


def _lazy_init():
    """延迟初始化：自动发现策略"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    
    try:
        from od_platform.common.registry_utils import import_package_modules
        import_package_modules("od_platform.data_pipeline.split.strategies")
    except Exception:
        pass


def get_strategy(name: str) -> StrategyEntry:
    """获取策略"""
    _lazy_init()
    
    entry = _STRATEGY_REGISTRY.get(name)
    if entry is None:
        available = ", ".join(_STRATEGY_REGISTRY.keys())
        raise KeyError(f"未知策略: {name!r}。可用策略: {available}")
    
    return entry


def list_strategies() -> list[str]:
    """列出所有策略"""
    _lazy_init()
    return list(_STRATEGY_REGISTRY.keys())
