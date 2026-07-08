"""
空标签文件检查项

检查是否存在空的标签文件。
"""

from __future__ import annotations

from od_platform.validate_dataset.registry import CheckContext, CheckResult, CheckSeverity, check


@check("empty_label_file")
def check_empty_label_file(ctx: CheckContext) -> CheckResult:
    """检查空标签文件"""
    empty_count = 0
    total_count = 0
    
    for split_name, stats in ctx.snapshot.splits.items():
        for label_file in stats.labels:
            total_count += 1
            
            # 检查文件是否为空
            label_path = ctx.snapshot.data_root / "labels" / split_name / label_file
            if not label_path.exists():
                continue
            
            try:
                if label_path.stat().st_size == 0:
                    empty_count += 1
            except OSError:
                pass
    
    if total_count == 0:
        return CheckResult(
            name="empty_label_file",
            severity=CheckSeverity.PASS,
            summary="无需检查（无标签文件）",
        )
    
    if empty_count > 0:
        severity = CheckSeverity.WARNING if empty_count < total_count * 0.1 else CheckSeverity.ERROR
        return CheckResult(
            name="empty_label_file",
            severity=severity,
            summary=f"发现 {empty_count} 个空标签文件",
            details={"empty_count": empty_count, "total_count": total_count},
        )
    
    return CheckResult(
        name="empty_label_file",
        severity=CheckSeverity.PASS,
        summary="无空标签文件",
    )
