"""
类别平衡检查项
"""

from __future__ import annotations

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext


@check("class_balance")
def check_class_balance(ctx: CheckContext) -> CheckResult:
    """
    检查类别平衡性
    """
    if not ctx.snapshot.class_names:
        return CheckResult(
            name="class_balance",
            severity=CheckSeverity.PASS,
            summary="无需检查（无类别）",
        )
    
    # 收集所有划分的类别实例数
    total_instances: dict[str, int] = {}
    for stats in ctx.snapshot.splits.values():
        for cls, count in stats.class_instances.items():
            total_instances[cls] = total_instances.get(cls, 0) + count
    
    if not total_instances:
        return CheckResult(
            name="class_balance",
            severity=CheckSeverity.PASS,
            summary="无需检查（无实例）",
        )
    
    # 计算失衡比
    counts = list(total_instances.values())
    max_count = max(counts)
    min_count = min(c for c in counts if c > 0) if any(c > 0 for c in counts) else 1
    
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    # 判断严重级别
    if imbalance_ratio >= 50:
        severity = CheckSeverity.WARNING
        summary = f"类别严重失衡: {imbalance_ratio:.1f}x (最大: {max_count}, 最小: {min_count})"
    elif imbalance_ratio >= 10:
        severity = CheckSeverity.INFO
        summary = f"类别轻度失衡: {imbalance_ratio:.1f}x"
    else:
        severity = CheckSeverity.PASS
        summary = f"类别平衡: {imbalance_ratio:.1f}x"
    
    return CheckResult(
        name="class_balance",
        severity=severity,
        summary=summary,
        details={
            "class_instances": total_instances,
            "imbalance_ratio": imbalance_ratio,
        },
    )
