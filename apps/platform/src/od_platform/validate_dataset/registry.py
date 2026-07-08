"""
验证注册表

提供检查项的注册、查询和自动发现功能。
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# 注册表单例
_CHECK_REGISTRY: dict[str, CheckEntry] = {}
_LAZY_INITIALIZED = False


class CheckSeverity:
    """检查结果严重级别"""
    ERROR = "ERROR"      # 阻塞级
    WARNING = "WARNING"  # 关注级
    INFO = "INFO"        # 告知级
    PASS = "PASS"        # 通过
    
    _RANKS = {"ERROR": 0, "WARNING": 1, "INFO": 2, "PASS": 3}
    
    @classmethod
    def rank(cls, severity: str) -> int:
        """获取严重级别的排序值"""
        return cls._RANKS.get(severity, 3)


@dataclass
class CheckResult:
    """检查结果"""
    name: str
    severity: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationOptions:
    """验证选项"""
    check_images: bool = False
    profile: bool = True
    read_image_headers: bool = True
    top_n_anomalies: int = 20


@dataclass
class CheckContext:
    """检查上下文"""
    yaml_path: Path
    snapshot: Any  # DatasetSnapshot
    options: ValidationOptions


@dataclass(frozen=True)
class CheckEntry:
    """检查项条目"""
    func: Callable[..., CheckResult]
    name: str


def check(name: str):
    """注册检查项装饰器"""
    def decorator(func):
        entry = CheckEntry(func=func, name=name)
        _CHECK_REGISTRY[name] = entry
        return func
    return decorator


def _lazy_init():
    """延迟初始化：自动发现检查项"""
    global _LAZY_INITIALIZED
    if _LAZY_INITIALIZED:
        return
    
    try:
        _import_package_modules("od_platform.validate_dataset.checks")
        _LAZY_INITIALIZED = True
    except Exception:
        pass


def _import_package_modules(package_name: str):
    """导入包下的所有子模块"""
    try:
        package = importlib.import_module(package_name)
    except ImportError:
        return
    
    for importer, modname, ispkg in pkgutil.iter_modules(package.__path__):
        if modname.startswith("_"):
            continue
        try:
            full_name = f"{package_name}.{modname}"
            importlib.import_module(full_name)
        except ImportError:
            continue


def get_all_checks() -> list[CheckEntry]:
    """获取所有检查项"""
    _lazy_init()
    return list(_CHECK_REGISTRY.values())


def get_check(name: str) -> CheckEntry:
    """获取指定检查项"""
    _lazy_init()
    entry = _CHECK_REGISTRY.get(name)
    if entry is None:
        available = ", ".join(_CHECK_REGISTRY.keys())
        raise ValueError(f"未知检查项: {name!r}。可用检查项: {available}")
    return entry


def list_check_names() -> list[str]:
    """列出所有检查项名称"""
    _lazy_init()
    return list(_CHECK_REGISTRY.keys())
