"""
数据集路径解析

提供数据集YAML路径解析功能。
"""

from __future__ import annotations

from pathlib import Path

from od_platform.common.paths import PROCESSED_DATA_DIR, DATASET_CONFIGS_DIR


def resolve_dataset_path(
    dataset: str | Path,
) -> Path:
    """
    解析数据集路径
    
    支持三种方式：
    1. 绝对路径：直接返回
    2. 文件名：在配置目录中查找
    3. 名称：构造processed目录下的路径
    
    Args:
        dataset: 数据集路径、YAML文件名或名称
        
    Returns:
        解析后的Path
    """
    if isinstance(dataset, str):
        dataset = Path(dataset)
    
    # 1. 绝对路径
    if dataset.is_absolute():
        return dataset
    
    # 2. 在配置目录中查找
    config_candidate = DATASET_CONFIGS_DIR / dataset
    if config_candidate.exists():
        return config_candidate
    
    # 3. 名称：构造processed目录下的路径
    processed_candidate = PROCESSED_DATA_DIR / dataset / "dataset.yaml"
    if processed_candidate.exists():
        return processed_candidate
    
    # 4. fallback：返回原始路径
    return dataset
