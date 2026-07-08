"""
重复标注检查项
"""

from __future__ import annotations

import logging
from pathlib import Path

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


@check("duplicate_annotations")
def check_duplicate_annotations(ctx: CheckContext) -> CheckResult:
    """
    检查重复标注（完全重复行）
    """
    duplicate_count = 0
    total_count = 0
    examples = []
    
    for split_name, stats in ctx.snapshot.splits.items():
        for label_file in stats.labels:
            label_path = ctx.snapshot.data_root / "labels" / split_name / label_file
            if not label_path.exists():
                continue
            
            try:
                with open(label_path, "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
                    total_count += len(lines)
                    
                    # 检查完全重复行
                    seen = set()
                    for line in lines:
                        if line in seen:
                            duplicate_count += 1
                            if len(examples) < ctx.options.top_n_anomalies:
                                examples.append({
                                    "split": split_name,
                                    "file": label_file,
                                    "line": line,
                                })
                        else:
                            seen.add(line)
            except IOError:
                pass
    
    if total_count == 0:
        return CheckResult(
            name="duplicate_annotations",
            severity=CheckSeverity.PASS,
            summary="无需检查（无标注）",
        )
    
    if duplicate_count > 0:
        severity = CheckSeverity.WARNING
        summary = f"发现 {duplicate_count} 个完全重复的标注行"
    else:
        severity = CheckSeverity.PASS
        summary = "无重复标注"
    
    return CheckResult(
        name="duplicate_annotations",
        severity=severity,
        summary=summary,
        details={"duplicate_count": duplicate_count, "total_count": total_count, "examples": examples},
    )
