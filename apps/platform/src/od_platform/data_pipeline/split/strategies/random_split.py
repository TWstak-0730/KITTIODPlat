"""
随机划分策略
"""

from __future__ import annotations

import random

from od_platform.data_pipeline.split.manifest import PairList, SplitManifest
from od_platform.data_pipeline.split.strategy_registry import register_strategy, SplitOptions
from od_platform.data_pipeline.split.strategies.common import (
    validate_rates,
    three_way_counts,
)


@register_strategy("random")
def random_split(pairs: PairList, options: SplitOptions) -> SplitManifest:
    """
    随机划分
    
    Args:
        pairs: 图片-标签配对列表
        options: 划分选项
        
    Returns:
        划分结果
    """
    validate_rates(options.train_rate, options.val_rate)
    
    # 使用同一个 RNG 实例保证确定性
    rng = random.Random(options.random_state)
    
    # 排序后洗牌（保证输入顺序不影响结果）
    shuffled = list(pairs)
    shuffled.sort(key=lambda p: str(p[0]))
    rng.shuffle(shuffled)
    
    # 计算数量
    total = len(shuffled)
    train_count, val_count, test_count = three_way_counts(
        total, options.train_rate, options.val_rate
    )
    
    # 划分
    train = shuffled[:train_count]
    val = shuffled[train_count:train_count + val_count]
    test = shuffled[train_count + val_count:]
    
    return SplitManifest(
        train=train,
        val=val,
        test=test,
        train_rate=options.train_rate,
        val_rate=options.val_rate,
        random_state=options.random_state,
        strategy_name="random",
    )
