"""
模块自动导入工具

提供包内模块的自动发现和导入功能。
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType
from typing import Optional


def import_package_modules(
    package_name: str,
    exclude: Optional[list[str]] = None,
    include_private: bool = False,
) -> tuple[ModuleType, ...]:
    """
    导入包下的所有子模块
    
    Args:
        package_name: 包名
        exclude: 排除的模块名列表
        include_private: 是否包含私有模块（以_开头）
        
    Returns:
        导入的模块元组
    """
    try:
        package = importlib.import_module(package_name)
    except ImportError:
        return ()
    
    if exclude is None:
        exclude = []
    
    modules = []
    
    for importer, modname, ispkg in pkgutil.iter_modules(package.__path__):
        # 跳过私有模块
        if not include_private and modname.startswith("_"):
            continue
        
        # 跳过排除的模块
        if modname in exclude:
            continue
        
        try:
            full_name = f"{package_name}.{modname}"
            module = importlib.import_module(full_name)
            modules.append(module)
        except ImportError:
            continue
    
    return tuple(modules)
