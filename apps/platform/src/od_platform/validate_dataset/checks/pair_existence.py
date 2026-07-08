"""
图像-标签配对检查项
"""

from __future__ import annotations

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext


@check("pair_existence")
def check_pair_existence(ctx: CheckContext) -> CheckResult:
    """
    检查每张图片是否有对应标签
    """
    issues = []
    
    for split_name, stats in ctx.snapshot.splits.items():
        missing = stats.image_count - stats.label_count
        if missing > 0:
            ratio = missing / stats.image_count if stats.image_count > 0 else 0
            
            if ratio >= 0.5:
                severity = CheckSeverity.ERROR
            elif ratio >= 0.05:
                severity = CheckSeverity.WARNING
            else:
                severity = CheckSeverity.INFO
            
            issues.append({
                "split": split_name,
                "missing": missing,
                "ratio": ratio,
                "severity": severity,
            })
    
    if not issues:
        return CheckResult(
            name="pair_existence",
            severity=CheckSeverity.PASS,
            summary="所有图片都有对应标签",
        )
    
    # 使用最严重的级别
    max_severity = CheckSeverity.INFO
    for issue in issues:
        if issue["severity"] == CheckSeverity.ERROR:
            max_severity = CheckSeverity.ERROR
            break
        elif issue["severity"] == CheckSeverity.WARNING:
            max_severity = CheckSeverity.WARNING
    
    total_missing = sum(i["missing"] for i in issues)
    return CheckResult(
        name="pair_existence",
        severity=max_severity,
        summary=f"共 {total_missing} 张图片缺少标签",
        details={"issues": issues},
    )
