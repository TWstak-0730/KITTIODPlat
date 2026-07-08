"""
空划分检查项

检查是否存在空的划分目录。
"""

from __future__ import annotations

from od_platform.validate_dataset.registry import CheckContext, CheckResult, CheckSeverity, check


@check("empty_split")
def check_empty_split(ctx: CheckContext) -> CheckResult:
    """检查空划分"""
    issues = []
    
    for split_name, stats in ctx.snapshot.splits.items():
        if stats.image_count == 0:
            issues.append({
                "split": split_name,
                "issue": "划分为空（无图片）",
                "severity": "ERROR" if split_name == "train" else "WARNING",
            })
    
    if not issues:
        return CheckResult(
            name="empty_split",
            severity=CheckSeverity.PASS,
            summary="所有划分都有内容",
        )
    
    # 使用最严重的级别
    max_severity = CheckSeverity.INFO
    for issue in issues:
        if issue["severity"] == "ERROR":
            max_severity = CheckSeverity.ERROR
            break
        elif issue["severity"] == "WARNING":
            max_severity = CheckSeverity.WARNING
    
    return CheckResult(
        name="empty_split",
        severity=max_severity,
        summary=f"发现 {len(issues)} 个空划分",
        details={"issues": issues},
    )
