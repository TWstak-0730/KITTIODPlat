"""
转换器注册表

提供格式转换器的注册、查询和自动发现功能。
"""

from __future__ import annotations

import pkgutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# 注册表单例
_REGISTRY: dict[str, ConverterEntry] = {}
_LAZY_INITIALIZED = False


@dataclass(frozen=True)
class ConvertOptions:
    """转换选项"""
    task: str = "detect"
    overwrite: bool = False
    classes: Sequence[str] | None = None
    coco_cls91to80: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConverterEntry:
    """转换器条目"""
    func: Callable[..., list[str]]
    supported_tasks: tuple[str, ...] = ("detect",)

    def supports(self, task: str) -> bool:
        return task in self.supported_tasks


def register(format_name: str, supported_tasks: tuple[str, ...] = ("detect",)):
    """注册转换器装饰器"""
    def decorator(func):
        entry = ConverterEntry(func=func, supported_tasks=supported_tasks)
        _REGISTRY[format_name] = entry
        return func
    return decorator


def _normalize_format_name(name: str) -> str:
    """归一化格式名"""
    return name.strip().lower()


def _ensure_converters_loaded():
    """确保转换器已加载"""
    global _LAZY_INITIALIZED
    if _LAZY_INITIALIZED:
        return
    
    try:
        from od_platform.common.registry_utils import import_package_modules
        import_package_modules("od_platform.data_pipeline.convert.converters")
        _LAZY_INITIALIZED = True
    except Exception:
        pass


def get_converter(name: str, task: str | None = None) -> ConverterEntry:
    """获取转换器"""
    _ensure_converters_loaded()
    
    normalized = _normalize_format_name(name)
    entry = _REGISTRY.get(normalized)
    if entry is None:
        available = ", ".join(_REGISTRY.keys())
        raise ValueError(f"未知格式: {name!r}。可用格式: {available}")
    
    if task and not entry.supports(task):
        raise ValueError(f"格式 {name!r} 不支持任务 {task!r}")
    
    return entry


def list_converters(task: str | None = None) -> list[str]:
    """列出所有转换器"""
    _ensure_converters_loaded()
    
    if task:
        return [name for name, entry in _REGISTRY.items() if entry.supports(task)]
    return list(_REGISTRY.keys())


def list_capabilities() -> dict[str, tuple[str, ...]]:
    """列出所有格式及其支持的任务"""
    _ensure_converters_loaded()
    return {name: entry.supported_tasks for name, entry in _REGISTRY.items()}


def available_formats() -> list[str]:
    """列出所有可用格式"""
    return list_converters()
