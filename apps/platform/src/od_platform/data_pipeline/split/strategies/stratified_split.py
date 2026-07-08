"""
分层划分策略

按主类别分层，保证每类在各组中的比例一致。
"""

from __future__ import annotations

from collections import defaultdict

from od_platform.data_pipeline.split.manifest import PairList, SplitManifest
from od_platform.data_pipeline.split.strategy_registry import register_strategy, SplitOptions
from od_platform.data_pipeline.split.strategies.common import (
    validate_rates,
    three_way_counts,
    seeded_shuffle,
)


@register_strategy("stratified", requires_labels=True)
def stratified_split(pairs: PairList, options: SplitOptions) -> SplitManifest:
    """
    分层划分
    
    Args:
        pairs: 图片-标签配对列表
        options: 划分选项（需要 labels_per_image）
        
    Returns:
        划分结果
    """
    validate_rates(options.train_rate, options.val_rate)
    
    if not options.labels_per_image:
        raise ValueError("分层划分需要 labels_per_image")
    
    # 按主类别分组
    groups: dict[str, PairList] = defaultdict(list)
    for pair in pairs:
        img_key = str(pair[0])
        labels = options.labels_per_image.get(img_key, [])
        if labels:
            # 使用第一个标签作为主类别
            primary = labels[0]
        else:
            primary = "__no_label__"
        groups[primary].append(pair)
    
    # 对每组进行划分
    train, val, test = [], [], []
    
    for group_pairs in groups.values():
        shuffled = seeded_shuffle(group_pairs, options.random_state)
        total = len(shuffled)
        train_count, val_count, test_count = three_way_counts(
            total, options.train_rate, options.val_rate
        )
        
        train.extend(shuffled[:train_count])
        val.extend(shuffled[train_count:train_count + val_count])
        test.extend(shuffled[train_count + val_count:])
    
    # 最终洗牌
    train = seeded_shuffle(train, options.random_state)
    val = seeded_shuffle(val, options.random_state)
    test = seeded_shuffle(test, options.random_state)
    
    return SplitManifest(
        train=train,
        val=val,
        test=test,
        train_rate=options.train_rate,
        val_rate=options.val_rate,
        random_state=options.random_state,
        strategy_name="stratified",
    )
