"""
统一引用解析模块

提供 dataset/yaml/config/model 名字到 Path 的统一解析。
"""

from __future__ import annotations

from pathlib import Path

from od_platform.common.paths import (
    DATASET_CONFIGS_DIR,
    PRETRAINED_MODELS_DIR,
    TRAINED_MODELS_DIR,
    PROCESSED_DATA_DIR,
    RUNTIME_CONFIGS_DIR,
)


def resolve_dataset(name: str | Path) -> Path:
    """
    解析数据集路径
    
    支持三种方式：
    1. 绝对路径：直接返回
    2. 数据集名称：在 PROCESSED_DATA_DIR 中查找
    3. 配置文件名：在 DATASET_CONFIGS_DIR 中查找
    
    Args:
        name: 数据集名称或路径
        
    Returns:
        解析后的Path
    """
    if isinstance(name, str):
        name = Path(name)
    
    # 绝对路径
    if name.is_absolute():
        return name
    
    # 在配置目录中查找
    config_candidate = DATASET_CONFIGS_DIR / name
    if config_candidate.exists():
        return config_candidate
    
    # 在processed目录中查找
    processed_candidate = PROCESSED_DATA_DIR / name / "dataset.yaml"
    if processed_candidate.exists():
        return processed_candidate
    
    # 返回原始路径
    return name


def resolve_yaml(name: str | Path) -> Path:
    """
    解析YAML配置路径
    
    Args:
        name: 配置名称或路径
        
    Returns:
        解析后的Path
    """
    if isinstance(name, str):
        name = Path(name)
    
    # 绝对路径
    if name.is_absolute():
        return name
    
    # 在运行时配置目录中查找
    config_candidate = RUNTIME_CONFIGS_DIR / name
    if config_candidate.exists():
        return config_candidate
    
    # 添加.yaml后缀
    if not name.suffix:
        config_candidate = RUNTIME_CONFIGS_DIR / f"{name}.yaml"
        if config_candidate.exists():
            return config_candidate
    
    # 返回原始路径
    return name


def resolve_model(name: str | Path) -> Path:
    """
    解析模型路径
    
    Args:
        name: 模型名称或路径
        
    Returns:
        解析后的Path
    """
    if isinstance(name, str):
        name = Path(name)
    
    # 绝对路径
    if name.is_absolute():
        return name
    
    # 在训练模型目录中查找
    trained_candidate = TRAINED_MODELS_DIR / name
    if trained_candidate.exists():
        return trained_candidate
    
    # 在预训练模型目录中查找
    pretrained_candidate = PRETRAINED_MODELS_DIR / name
    if pretrained_candidate.exists():
        return pretrained_candidate
    
    # 返回原始路径
    return name


def resolve_config(name: str | Path) -> Path:
    """
    解析配置路径
    
    Args:
        name: 配置名称或路径
        
    Returns:
        解析后的Path
    """
    return resolve_yaml(name)
