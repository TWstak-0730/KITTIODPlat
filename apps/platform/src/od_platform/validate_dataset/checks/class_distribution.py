"""
类别分布检查项

检查各类别在训练/验证/测试集中的分布情况。
"""

from __future__ import annotations

from collections import defaultdict

from od_platform.validate_dataset.registry import CheckContext, CheckResult, CheckSeverity, check


@check("class_distribution")
def check_class_distribution(ctx: CheckContext) -> CheckResult:
    """检查类别分布"""
    if not ctx.snapshot.class_names:
        return CheckResult(
            name="class_distribution",
            severity=CheckSeverity.PASS,
            summary="无需检查（无类别）",
        )
    
    # 统计每个划分的类别分布
    distributions = {}
    for split_name, stats in ctx.snapshot.splits.items():
        distributions[split_name] = stats.class_instances or {}
    
    if not distributions:
        return CheckResult(
            name="class_distribution",
            severity=CheckSeverity.PASS,
            summary="无需检查（无实例）",
        )
    
    # 检查是否有类别在某个划分中完全缺失
    all_classes = set(ctx.snapshot.class_names)
    issues = []
    
    for split_name, dist in distributions.items():
        if not dist:
            continue
        
        present_classes = set(dist.keys())
        missing_classes = all_classes - present_classes
        
        if missing_classes and split_name == "train":
            # 训练集中缺失类别是严重问题
            issues.append({
                "split": split_name,
                "missing": list(missing_classes),
                "severity": "ERROR",
            })
        elif missing_classes:
            # 其他划分中缺失类别是警告
            issues.append({
                "split": split_name,
                "missing": list(missing_classes),
                "severity": "WARNING",
            })
    
    if not issues:
        return CheckResult(
            name="class_distribution",
            severity=CheckSeverity.PASS,
            summary="类别分布正常",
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
        name="class_distribution",
        severity=max_severity,
        summary=f"发现 {len(issues)} 个类别分布问题",
        details={"issues": issues},
    )
