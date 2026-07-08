"""
注册表工具模块

提供模块自动发现功能。
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType


def import_package_modules(package_name: str) -> tuple[ModuleType, ...]:
    """
    导入包下的所有子模块
    
    Args:
        package_name: 包名
        
    Returns:
        导入的模块元组
    """
    try:
        package = importlib.import_module(package_name)
    except ImportError:
        return ()
    
    modules = []
    
    for importer, modname, ispkg in pkgutil.iter_modules(package.__path__):
        if modname.startswith("_"):
            continue
        
        try:
            full_name = f"{package_name}.{modname}"
            module = importlib.import_module(full_name)
            modules.append(module)
        except ImportError:
            continue
    
    return tuple(modules)
