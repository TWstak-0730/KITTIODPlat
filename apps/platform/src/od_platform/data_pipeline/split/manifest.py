"""
划分数据结构

定义划分结果的数据结构。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 类型别名
Pair = tuple[Path, Path]  # (image_path, label_path)
PairList = list[Pair]


@dataclass
class SplitManifest:
    """划分结果载体"""
    train: PairList
    val: PairList
    test: PairList
    train_rate: float
    val_rate: float
    random_state: int
    strategy_name: str
    classes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @property
    def total(self) -> int:
        return len(self.train) + len(self.val) + len(self.test)
    
    def summary(self) -> dict[str, Any]:
        """返回划分摘要"""
        return {
            "train": len(self.train),
            "val": len(self.val),
            "test": len(self.test),
            "total": self.total,
            "train_rate": self.train_rate,
            "val_rate": self.val_rate,
            "strategy": self.strategy_name,
            "random_state": self.random_state,
        }
    
    def odp_meta_split(self) -> dict[str, Any]:
        """返回可用于 YAML 的元数据"""
        return {
            "train_count": len(self.train),
            "val_count": len(self.val),
            "test_count": len(self.test),
            "total_count": self.total,
            "train_rate": self.train_rate,
            "val_rate": self.val_rate,
            "strategy": self.strategy_name,
            "seed": self.random_state,
        }
