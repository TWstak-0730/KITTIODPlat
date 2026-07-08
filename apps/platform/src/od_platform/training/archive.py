"""
模型归档

将训练产出的权重归档到models/trained目录。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from od_platform.common.paths import TRAINED_MODELS_DIR


def archive_checkpoints(
    save_dir: Path,
    experiment_name: str | None = None,
) -> dict[str, Path | None]:
    """
    归档训练检查点
    
    Args:
        save_dir: 训练保存目录
        experiment_name: 实验名称
        
    Returns:
        归档结果字典
    """
    result = {
        "best_weights": None,
        "last_weights": None,
    }
    
    # 确保目标目录存在
    TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 确定目标子目录
    if experiment_name:
        target_dir = TRAINED_MODELS_DIR / experiment_name
    else:
        target_dir = TRAINED_MODELS_DIR
    
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # 归档 best weights
    best_src = save_dir / "weights" / "best.pt"
    if best_src.exists():
        best_dst = target_dir / "best.pt"
        shutil.copy2(best_src, best_dst)
        result["best_weights"] = best_dst
    
    # 归档 last weights
    last_src = save_dir / "weights" / "last.pt"
    if last_src.exists():
        last_dst = target_dir / "last.pt"
        shutil.copy2(last_src, last_dst)
        result["last_weights"] = last_dst
    
    return result
