"""
划分存在性检查项
"""

from __future__ import annotations

import logging

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


@check("split_presence")
def check_split_presence(ctx: CheckContext) -> CheckResult:
    """
    检查划分的存在性和规模
    """
    issues = []
    
    # 检查必要划分
    for required_split in ["train", "val"]:
        if required_split not in ctx.snapshot.splits:
            issues.append({
                "split": required_split,
                "issue": "缺失必要划分",
                "severity": CheckSeverity.ERROR if required_split == "train" else CheckSeverity.WARNING,
            })
        elif ctx.snapshot.splits[required_split].image_count == 0:
            issues.append({
                "split": required_split,
                "issue": "划分为空",
                "severity": CheckSeverity.WARNING,
            })
    
    # 检查可选划分
    if "test" in ctx.snapshot.splits and ctx.snapshot.splits["test"].image_count == 0:
        issues.append({
            "split": "test",
            "issue": "划分为空",
            "severity": CheckSeverity.INFO,
        })
    
    if not issues:
        return CheckResult(
            name="split_presence",
            severity=CheckSeverity.PASS,
            summary="所有划分存在且有内容",
        )
    
    # 使用最严重的级别
    max_severity = CheckSeverity.INFO
    for issue in issues:
        if issue["severity"] == CheckSeverity.ERROR:
            max_severity = CheckSeverity.ERROR
            break
        elif issue["severity"] == CheckSeverity.WARNING:
            max_severity = CheckSeverity.WARNING
    
    return CheckResult(
        name="split_presence",
        severity=max_severity,
        summary=f"发现 {len(issues)} 个划分问题",
        details={"issues": issues},
    )
