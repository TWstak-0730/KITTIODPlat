"""
划分策略公共工具
"""

from __future__ import annotations

import random
from pathlib import Path

from od_platform.data_pipeline.split.manifest import Pair, PairList


def validate_rates(train_rate: float, val_rate: float) -> None:
    """校验划分比例"""
    if not (0 < train_rate < 1):
        raise ValueError(f"train_rate 必须在 (0, 1) 之间，当前: {train_rate}")
    if not (0 <= val_rate < 1):
        raise ValueError(f"val_rate 必须在 [0, 1) 之间，当前: {val_rate}")
    if train_rate + val_rate >= 1:
        raise ValueError(f"train_rate + val_rate 必须 < 1，当前: {train_rate + val_rate}")


def three_way_counts(total: int, train_rate: float, val_rate: float) -> tuple[int, int, int]:
    """计算三组的数量"""
    train_count = int(total * train_rate)
    val_count = int(total * val_rate)
    test_count = total - train_count - val_count
    return train_count, val_count, test_count


def seeded_shuffle(items: PairList, seed: int) -> PairList:
    """带种子的洗牌"""
    rng = random.Random(seed)
    result = list(items)
    rng.shuffle(result)
    return result


def sorted_pairs(pairs: PairList) -> PairList:
    """排序配对列表"""
    return sorted(pairs, key=lambda p: str(p[0]))
