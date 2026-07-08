"""
标注覆盖率检查项
"""

from __future__ import annotations

import logging

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


@check("annotation_coverage")
def check_annotation_coverage(ctx: CheckContext) -> CheckResult:
    """
    检查无标注图片占比
    """
    unannotated_count = 0
    total_count = 0
    
    for split_name, stats in ctx.snapshot.splits.items():
        total_count += stats.image_count
        # 无标注图片 = 有图片但无标签
        unannotated_count += max(0, stats.image_count - stats.label_count)
    
    if total_count == 0:
        return CheckResult(
            name="annotation_coverage",
            severity=CheckSeverity.PASS,
            summary="无需检查（无图片）",
        )
    
    unannotated_ratio = unannotated_count / total_count
    
    if unannotated_ratio >= 0.3:
        severity = CheckSeverity.WARNING
        summary = f"无标注图片占比过高: {unannotated_ratio:.1%} ({unannotated_count}/{total_count})"
    elif unannotated_ratio >= 0.05:
        severity = CheckSeverity.INFO
        summary = f"无标注图片占比: {unannotated_ratio:.1%} ({unannotated_count}/{total_count})"
    else:
        severity = CheckSeverity.PASS
        summary = f"标注覆盖率良好: {1-unannotated_ratio:.1%}"
    
    return CheckResult(
        name="annotation_coverage",
        severity=severity,
        summary=summary,
        details={"unannotated_count": unannotated_count, "total_count": total_count, "ratio": unannotated_ratio},
    )
