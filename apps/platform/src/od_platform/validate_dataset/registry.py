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
    
    @classmethod
    def normalize(cls, severity: str) -> str:
        """规范化严重级别"""
        for valid in cls._RANKS:
            if valid.lower() == severity.lower():
                return valid
        return severity


@dataclass
class CheckResult:
    """检查结果"""
    name: str
    severity: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    
    @property
    def passed(self) -> bool:
        """是否通过"""
        return self.severity in (CheckSeverity.PASS, CheckSeverity.INFO)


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
    enabled: bool = True
    description: str = ""
    tags: tuple[str, ...] = ()


@dataclass
class CheckReport:
    """检查报告汇总"""
    results: list[CheckResult] = field(default_factory=list)
    
    @property
    def passed(self) -> bool:
        """是否全部通过"""
        return all(r.passed for r in self.results)
    
    @property
    def worst_severity(self) -> str:
        """最严重的级别"""
        if not self.results:
            return CheckSeverity.PASS
        
        worst = CheckSeverity.PASS
        for result in self.results:
            if CheckSeverity.rank(result.severity) < CheckSeverity.rank(worst):
                worst = result.severity
        return worst
    
    @property
    def counts(self) -> dict[str, int]:
        """各级别计数"""
        counts = {
            CheckSeverity.ERROR: 0,
            CheckSeverity.WARNING: 0,
            CheckSeverity.INFO: 0,
            CheckSeverity.PASS: 0,
        }
        for result in self.results:
            counts[result.severity] = counts.get(result.severity, 0) + 1
        return counts
    
    @property
    def exit_code(self) -> int:
        """退出码"""
        severity = self.worst_severity
        if severity == CheckSeverity.ERROR:
            return 2
        elif severity == CheckSeverity.WARNING:
            return 1
        else:
            return 0
    
    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "passed": self.passed,
            "worst_severity": self.worst_severity,
            "exit_code": self.exit_code,
            "counts": self.counts,
            "results": [
                {
                    "name": r.name,
                    "severity": r.severity,
                    "summary": r.summary,
                    "details": r.details,
                }
                for r in self.results
            ],
        }


def check(name: str, enabled: bool = True, description: str = "", tags: tuple[str, ...] = ()):
    """注册检查项装饰器"""
    def decorator(func):
        entry = CheckEntry(
            func=func,
            name=name,
            enabled=enabled,
            description=description,
            tags=tags,
        )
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


def get_all_checks(enabled_only: bool = True) -> list[CheckEntry]:
    """获取所有检查项"""
    _lazy_init()
    checks = list(_CHECK_REGISTRY.values())
    if enabled_only:
        checks = [c for c in checks if c.enabled]
    return checks


def get_check(name: str) -> CheckEntry:
    """获取指定检查项"""
    _lazy_init()
    entry = _CHECK_REGISTRY.get(name)
    if entry is None:
        available = ", ".join(_CHECK_REGISTRY.keys())
        raise ValueError(f"未知检查项: {name!r}。可用检查项: {available}")
    return entry


def list_check_names(enabled_only: bool = True) -> list[str]:
    """列出所有检查项名称"""
    _lazy_init()
    checks = _CHECK_REGISTRY.values()
    if enabled_only:
        checks = [c for c in checks if c.enabled]
    return [c.name for c in checks]


def list_checks_by_tag(tag: str) -> list[CheckEntry]:
    """按标签过滤检查项"""
    _lazy_init()
    return [c for c in _CHECK_REGISTRY.values() if tag in c.tags]
