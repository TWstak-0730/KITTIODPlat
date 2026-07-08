"""
标签格式检查项
"""

from __future__ import annotations

import logging
from pathlib import Path

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


def _validate_label_line(line: str, line_num: int, nc: int, task_type: str) -> str | None:
    """
    验证单行标签格式
    
    Args:
        line: 标签行内容
        line_num: 行号
        nc: 类别数
        task_type: 任务类型
        
    Returns:
        错误信息或None
    """
    parts = line.strip().split()
    
    if not parts:
        return None  # 空行跳过
    
    if task_type == "detect":
        # YOLO detect格式: class_id x_center y_center width height
        if len(parts) != 5:
            return f"行{line_num}: 字段数应为5，实际为{len(parts)}"
        
        try:
            class_id = int(parts[0])
            if class_id < 0 or (nc > 0 and class_id >= nc):
                return f"行{line_num}: class_id {class_id} 越界 [0, {nc})"
            
            for i, val in enumerate(parts[1:], 1):
                try:
                    v = float(val)
                    if v < 0 or v > 1:
                        return f"行{line_num}: 第{i+1}个值 {v} 越界 [0, 1]"
                except ValueError:
                    return f"行{line_num}: 第{i+1}个值 '{val}' 不是有效数字"
        except ValueError:
            return f"行{line_num}: class_id '{parts[0]}' 不是整数"
    
    elif task_type == "segment":
        # YOLO segment格式: class_id x_center y_center width height [points...]
        if len(parts) < 5:
            return f"行{line_num}: 字段数应>=5，实际为{len(parts)}"
        
        try:
            class_id = int(parts[0])
            if class_id < 0 or (nc > 0 and class_id >= nc):
                return f"行{line_num}: class_id {class_id} 越界 [0, {nc})"
        except ValueError:
            return f"行{line_num}: class_id '{parts[0]}' 不是整数"
    
    return None


@check("label_format")
def check_label_format(ctx: CheckContext) -> CheckResult:
    """
    检查标签行格式
    """
    issues = []
    
    for split_name, stats in ctx.snapshot.splits.items():
        split_issues = []
        
        for label_file in stats.labels:
            # 读取标签文件
            label_path = ctx.snapshot.data_root / "labels" / split_name / label_file
            if not label_path.exists():
                continue
            
            try:
                with open(label_path, "r", encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        error = _validate_label_line(line, line_num, ctx.snapshot.nc, ctx.snapshot.task_type)
                        if error:
                            split_issues.append({
                                "file": label_file,
                                "error": error,
                            })
            except IOError as e:
                split_issues.append({
                    "file": label_file,
                    "error": f"读取失败: {e}",
                })
        
        if split_issues:
            issues.append({
                "split": split_name,
                "count": len(split_issues),
                "issues": split_issues[:ctx.options.top_n_anomalies],
            })
    
    if not issues:
        return CheckResult(
            name="label_format",
            severity=CheckSeverity.PASS,
            summary="所有标签格式正确",
        )
    
    total_issues = sum(i["count"] for i in issues)
    return CheckResult(
        name="label_format",
        severity=CheckSeverity.ERROR,
        summary=f"发现 {total_issues} 个标签格式错误",
        details={"issues": issues},
    )
