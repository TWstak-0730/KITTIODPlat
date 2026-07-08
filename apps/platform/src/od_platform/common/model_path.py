"""
模型路径解析

提供模型权重路径解析功能。
"""

from __future__ import annotations

import logging
from pathlib import Path

from od_platform.common.paths import PRETRAINED_MODELS_DIR, TRAINED_MODELS_DIR, ROOT_DIR

logger = logging.getLogger(__name__)


def resolve_model_path(
    model: str | Path,
    search_dirs: list[Path] | None = None,
) -> Path:
    """
    解析模型路径
    
    支持三种方式：
    1. 绝对路径：直接返回
    2. 文件名：在搜索目录中查找
    3. fallback：返回原始路径（让ultralytics处理）
    
    Args:
        model: 模型路径或名称
        search_dirs: 搜索目录列表
        
    Returns:
        解析后的Path
    """
    if isinstance(model, str):
        model = Path(model)
    
    # 1. 绝对路径
    if model.is_absolute():
        if model.exists():
            return model
        raise FileNotFoundError(f"模型文件不存在: {model}")
    
    # 2. 相对路径（相对于当前目录）
    if model.exists():
        return model.resolve()
    
    # 3. 在搜索目录中查找
    if search_dirs is None:
        search_dirs = [
            TRAINED_MODELS_DIR,
            PRETRAINED_MODELS_DIR,
            Path.cwd(),
            ROOT_DIR,
        ]
    
    for search_dir in search_dirs:
        candidate = search_dir / model
        if candidate.exists():
            logger.info(f"找到模型: {candidate}")
            return candidate
    
    # 4. 尝试在子目录中查找
    for search_dir in search_dirs:
        if search_dir.exists():
            for sub_dir in search_dir.rglob("*"):
                if sub_dir.is_dir():
                    candidate = sub_dir / model
                    if candidate.exists():
                        logger.info(f"找到模型: {candidate}")
                        return candidate
    
    # 5. fallback：返回原始路径（让ultralytics处理）
    logger.warning(f"未找到模型文件: {model}，尝试使用默认路径")
    return model
