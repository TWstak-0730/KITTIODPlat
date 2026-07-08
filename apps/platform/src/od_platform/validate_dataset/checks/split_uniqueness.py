"""
跨划分唯一性检查项
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


@check("split_uniqueness")
def check_split_uniqueness(ctx: CheckContext) -> CheckResult:
    """
    检查跨划分 stem 是否重复（数据泄露检测）
    """
    # 收集所有划分的文件名 stem
    stems_per_split: dict[str, set[str]] = defaultdict(set)
    
    for split_name, stats in ctx.snapshot.splits.items():
        for img_file in stats.images:
            stem = Path(img_file).stem
            stems_per_split[split_name].add(stem)
    
    # 检查跨划分重复
    all_stems: dict[str, list[str]] = defaultdict(list)
    for split_name, stems in stems_per_split.items():
        for stem in stems:
            all_stems[stem].append(split_name)
    
    duplicates = {
        stem: splits
        for stem, splits in all_stems.items()
        if len(splits) > 1
    }
    
    if not duplicates:
        return CheckResult(
            name="split_uniqueness",
            severity=CheckSeverity.PASS,
            summary="跨划分无重复文件名",
        )
    
    # 一票否决：任何重复都是 ERROR
    return CheckResult(
        name="split_uniqueness",
        severity=CheckSeverity.ERROR,
        summary=f"发现 {len(duplicates)} 个跨划分重复文件名（数据泄露风险）",
        details={"duplicates": dict(list(duplicates.items())[:ctx.options.top_n_anomalies])},
    )
