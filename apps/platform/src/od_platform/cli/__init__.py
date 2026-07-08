"""
CLI 模块 - 命令行接口层

提供 ODPlatform 的命令行工具入口。
"""

from od_platform.cli.init_project import main as init_main

__all__ = ["init_main"]
