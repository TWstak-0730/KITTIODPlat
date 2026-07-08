"""
文件名冲突检查项
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


@check("stem_collision")
def check_stem_collision(ctx: CheckContext) -> CheckResult:
    """
    检查同名异扩展名冲突
    """
    collision_count = 0
    examples = []
    
    for split_name, stats in ctx.snapshot.splits.items():
        stems: dict[str, list[str]] = defaultdict(list)
        
        for img_file in stats.images:
            stem = Path(img_file).stem
            stems[stem].append(img_file)
        
        for stem, files in stems.items():
            if len(set(Path(f).suffix.lower() for f in files)) > 1:
                collision_count += 1
                if len(examples) < ctx.options.top_n_anomalies:
                    examples.append({
                        "split": split_name,
                        "stem": stem,
                        "files": files,
                    })
    
    if collision_count > 0:
        severity = CheckSeverity.WARNING
        summary = f"发现 {collision_count} 个文件名冲突"
    else:
        severity = CheckSeverity.PASS
        summary = "无文件名冲突"
    
    return CheckResult(
        name="stem_collision",
        severity=severity,
        summary=summary,
        details={"collision_count": collision_count, "examples": examples},
    )
