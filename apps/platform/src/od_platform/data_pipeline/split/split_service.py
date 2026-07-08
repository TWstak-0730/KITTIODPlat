"""
划分调度层
"""

from __future__ import annotations

from od_platform.data_pipeline.split.manifest import PairList, SplitManifest
from od_platform.data_pipeline.split.strategy_registry import get_strategy, SplitOptions


def split_pairs(
    pairs: PairList,
    train_rate: float = 0.8,
    val_rate: float = 0.1,
    random_state: int = 1210,
    *,
    strategy: str = "random",
    labels_per_image: dict[str, list[str]] | None = None,
    group_per_image: dict[str, str] | None = None,
) -> SplitManifest:
    """
    划分数据集
    
    Args:
        pairs: 图片-标签配对列表
        train_rate: 训练集比例
        val_rate: 验证集比例
        random_state: 随机种子
        strategy: 划分策略名称
        labels_per_image: 每张图片的标签列表（用于分层划分）
        group_per_image: 每张图片的分组（用于多标签分层）
        
    Returns:
        划分结果
    """
    entry = get_strategy(strategy)
    
    if entry.requires_labels and not labels_per_image:
        raise ValueError(f"策略 {strategy!r} 需要 labels_per_image 参数")
    
    options = SplitOptions(
        train_rate=train_rate,
        val_rate=val_rate,
        random_state=random_state,
        labels_per_image=labels_per_image,
        group_per_image=group_per_image,
    )
    
    return entry.func(pairs, options)
