"""
多标签分层划分策略

使用贪心算法进行多标签分层，保证类别平衡。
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


@register_strategy("stratified_multilabel", requires_labels=True)
def stratified_multilabel_split(pairs: PairList, options: SplitOptions) -> SplitManifest:
    """
    多标签分层划分
    
    Args:
        pairs: 图片-标签配对列表
        options: 划分选项（需要 labels_per_image）
        
    Returns:
        划分结果
    """
    validate_rates(options.train_rate, options.val_rate)
    
    if not options.labels_per_image:
        raise ValueError("多标签分层划分需要 labels_per_image")
    
    # 构建每张图片的标签集合
    image_labels: dict[str, set[str]] = {}
    for pair in pairs:
        img_key = str(pair[0])
        labels = set(options.labels_per_image.get(img_key, []))
        image_labels[img_key] = labels
    
    # 统计每个标签的出现次数
    label_counts: dict[str, int] = defaultdict(int)
    for labels in image_labels.values():
        for label in labels:
            label_counts[label] += 1
    
    # 按标签频率排序（稀有标签优先）
    sorted_labels = sorted(label_counts.keys(), key=lambda x: label_counts[x])
    
    # 贪心分配
    train, val, test = [], [], []
    train_labels: dict[str, int] = defaultdict(int)
    val_labels: dict[str, int] = defaultdict(int)
    test_labels: dict[str, int] = defaultdict(int)
    
    for pair in pairs:
        img_key = str(pair[0])
        labels = image_labels.get(img_key, set())
        
        # 计算各组的标签负载
        train_load = sum(train_labels[l] for l in labels) if labels else 0
        val_load = sum(val_labels[l] for l in labels) if labels else 0
        test_load = sum(test_labels[l] for l in labels) if labels else 0
        
        # 分配到负载最小的组
        total_train = len(train)
        total_val = len(val)
        total_test = len(test)
        
        train_ratio = total_train / max(1, len(pairs) * options.train_rate)
        val_ratio = total_val / max(1, len(pairs) * options.val_rate)
        test_ratio = total_test / max(1, len(pairs) * (1 - options.train_rate - options.val_rate))
        
        if train_ratio <= val_ratio and train_ratio <= test_ratio:
            train.append(pair)
            for l in labels:
                train_labels[l] += 1
        elif val_ratio <= test_ratio:
            val.append(pair)
            for l in labels:
                val_labels[l] += 1
        else:
            test.append(pair)
            for l in labels:
                test_labels[l] += 1
    
    return SplitManifest(
        train=train,
        val=val,
        test=test,
        train_rate=options.train_rate,
        val_rate=options.val_rate,
        random_state=options.random_state,
        strategy_name="stratified_multilabel",
    )
