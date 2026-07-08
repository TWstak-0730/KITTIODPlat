"""
类别存在性检查项
"""

from __future__ import annotations

import logging

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


@check("class_presence")
def check_class_presence(ctx: CheckContext) -> CheckResult:
    """
    检查类别在各划分中的出现性
    """
    if not ctx.snapshot.class_names:
        return CheckResult(
            name="class_presence",
            severity=CheckSeverity.PASS,
            summary="无需检查（无类别）",
        )
    
    # 收集每个划分的类别
    classes_per_split: dict[str, set[str]] = {}
    for split_name, stats in ctx.snapshot.splits.items():
        classes_per_split[split_name] = set(stats.class_instances.keys()) if stats.class_instances else set()
    
    issues = []
    
    # 检查 train 有但 val/test 没有
    train_classes = classes_per_split.get("train", set())
    for split_name in ["val", "test"]:
        split_classes = classes_per_split.get(split_name, set())
        
        # val 有但 train 没有
        extra_in_split = split_classes - train_classes
        if extra_in_split:
            issues.append({
                "split": split_name,
                "issue": f"类别 {extra_in_split} 在 {split_name} 中出现但 train 中缺失",
                "severity": CheckSeverity.WARNING,
            })
        
        # train 有但 split 没有
        missing_in_split = train_classes - split_classes
        if missing_in_split and split_classes:
            issues.append({
                "split": split_name,
                "issue": f"类别 {missing_in_split} 在 train 中出现但 {split_name} 中缺失",
                "severity": CheckSeverity.INFO,
            })
    
    if not issues:
        return CheckResult(
            name="class_presence",
            severity=CheckSeverity.PASS,
            summary="类别在各划分中出现一致",
        )
    
    # 使用最严重的级别
    max_severity = CheckSeverity.INFO
    for issue in issues:
        if issue["severity"] == CheckSeverity.WARNING:
            max_severity = CheckSeverity.WARNING
    
    return CheckResult(
        name="class_presence",
        severity=max_severity,
        summary=f"发现 {len(issues)} 个类别存在性问题",
        details={"issues": issues},
    )
