"""
配置注册表
"""

from __future__ import annotations

from typing import Any

from od_platform.runtime_config.train import YOLOTrainConfig
from od_platform.runtime_config.val import YOLOValConfig
from od_platform.runtime_config.infer import YOLOInferConfig


# 配置注册表
CONFIG_REGISTRY: dict[str, tuple[type, str]] = {
    "train": (YOLOTrainConfig, "YOLO 训练配置"),
    "val": (YOLOValConfig, "YOLO 验证配置"),
    "infer": (YOLOInferConfig, "YOLO 推理配置"),
}


def get_config_entry(name: str) -> tuple[type, str]:
    """
    获取配置条目
    
    Args:
        name: 配置名称
        
    Returns:
        (配置类, 描述)
        
    Raises:
        ValueError: 未知配置名
    """
    entry = CONFIG_REGISTRY.get(name)
    if entry is None:
        available = ", ".join(CONFIG_REGISTRY.keys())
        raise ValueError(f"未知配置: {name!r}。可用配置: {available}")
    return entry


def list_config_names() -> list[str]:
    """列出所有配置名称"""
    return list(CONFIG_REGISTRY.keys())
