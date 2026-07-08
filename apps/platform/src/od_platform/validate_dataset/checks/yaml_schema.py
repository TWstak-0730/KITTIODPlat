"""
YAML Schema 检查项
"""

from __future__ import annotations

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext


@check("yaml_schema")
def check_yaml_schema(ctx: CheckContext) -> CheckResult:
    """
    检查 YAML 文件字段完整性
    """
    if ctx.snapshot.yaml_load_error:
        return CheckResult(
            name="yaml_schema",
            severity=CheckSeverity.ERROR,
            summary=f"YAML 加载失败: {ctx.snapshot.yaml_load_error}",
            details={"error": ctx.snapshot.yaml_load_error},
        )
    
    errors = []
    
    # 检查必要字段
    if ctx.snapshot.nc <= 0:
        errors.append("nc 必须大于 0")
    
    if not ctx.snapshot.class_names:
        errors.append("names 不能为空")
    
    if ctx.snapshot.nc != len(ctx.snapshot.class_names):
        errors.append(f"nc ({ctx.snapshot.nc}) 与 names 数量 ({len(ctx.snapshot.class_names)}) 不匹配")
    
    if errors:
        return CheckResult(
            name="yaml_schema",
            severity=CheckSeverity.ERROR,
            summary=f"YAML 字段校验失败: {'; '.join(errors)}",
            details={"errors": errors},
        )
    
    return CheckResult(
        name="yaml_schema",
        severity=CheckSeverity.PASS,
        summary="YAML 字段校验通过",
    )
