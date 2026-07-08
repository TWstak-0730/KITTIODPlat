"""
分层划分策略

按主类别分层，保证每类在各组中的比例一致。
"""

from __future__ import annotations

import random
from collections import defaultdict

from od_platform.data_pipeline.split.manifest import PairList, SplitManifest
from od_platform.data_pipeline.split.strategy_registry import register_strategy, SplitOptions
from od_platform.data_pipeline.split.strategies.common import (
    validate_rates,
    three_way_counts,
)


def _choose_primary_label(labels: list[str]) -> str:
    """按字母序选择主类别"""
    if not labels:
        return "__no_label__"
    return sorted(labels)[0]


def _labels_for_pair(pair: PairList, labels_per_image: dict[str, list[str]]) -> list[str]:
    """获取配对的标签"""
    img_key = str(pair[0])
    # 尝试多种 key 格式
    for key in [img_key, pair[0].name, pair[0].stem]:
        if key in labels_per_image:
            return labels_per_image[key]
    return []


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
    
    # 使用同一个 RNG 实例保证确定性
    rng = random.Random(options.random_state)
    
    # 按主类别分组
    groups: dict[str, PairList] = defaultdict(list)
    for pair in pairs:
        labels = _labels_for_pair(pair, options.labels_per_image)
        primary = _choose_primary_label(labels)
        groups[primary].append(pair)
    
    # 对每组进行划分
    train, val, test = [], [], []
    
    for group_pairs in groups.values():
        # 排序后洗牌
        shuffled = list(group_pairs)
        shuffled.sort(key=lambda p: str(p[0]))
        rng.shuffle(shuffled)
        
        total = len(shuffled)
        train_count, val_count, test_count = three_way_counts(
            total, options.train_rate, options.val_rate
        )
        
        train.extend(shuffled[:train_count])
        val.extend(shuffled[train_count:train_count + val_count])
        test.extend(shuffled[train_count + val_count:])
    
    # 最终洗牌
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    
    return SplitManifest(
        train=train,
        val=val,
        test=test,
        train_rate=options.train_rate,
        val_rate=options.val_rate,
        random_state=options.random_state,
        strategy_name="stratified",
    )
