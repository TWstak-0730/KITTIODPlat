"""
数据集快照基础设施

提供一次扫描多次复用的数据集快照功能。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set

logger = logging.getLogger(__name__)


@dataclass
class SplitStats:
    """划分统计信息"""
    name: str
    images: List[str] = field(default_factory=list)
    labels: List[str] = field(default_factory=list)
    image_count: int = 0
    label_count: int = 0
    class_instances: Dict[str, int] = field(default_factory=dict)
    class_images: Dict[str, int] = field(default_factory=dict)
    label_stems: Set[str] = field(default_factory=set)
    image_stems: Set[str] = field(default_factory=set)


@dataclass(frozen=True)
class DatasetSnapshot:
    """数据集快照"""
    yaml_path: Path
    data_root: Path
    task_type: str
    nc: int
    class_names: List[str]
    splits: Dict[str, SplitStats]
    scan_warnings: List[str] = field(default_factory=list)
    yaml_load_error: str | None = None
    
    @property
    def total_images(self) -> int:
        return sum(s.image_count for s in self.splits.values())
    
    @property
    def total_labels(self) -> int:
        return sum(s.label_count for s in self.splits.values())
