"""
边界框越界检查项
"""

from __future__ import annotations

import logging
from pathlib import Path

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


def _check_bbox_overflow(x_center: float, y_center: float, width: float, height: float) -> bool:
    """检查边界框是否超出图像范围"""
    # 检查左右边界
    if x_center - width / 2 < -1e-6 or x_center + width / 2 > 1 + 1e-6:
        return True
    
    # 检查上下边界
    if y_center - height / 2 < -1e-6 or y_center + height / 2 > 1 + 1e-6:
        return True
    
    return False


@check("bbox_within_image")
def check_bbox_within_image(ctx: CheckContext) -> CheckResult:
    """
    检查边界框是否超出图像范围
    """
    if ctx.snapshot.task_type != "detect":
        return CheckResult(
            name="bbox_within_image",
            severity=CheckSeverity.INFO,
            summary="非detect任务，跳过检查",
        )
    
    overflow_count = 0
    total_count = 0
    overflow_examples = []
    
    for split_name, stats in ctx.snapshot.splits.items():
        for label_file in stats.labels:
            label_path = ctx.snapshot.data_root / "labels" / split_name / label_file
            if not label_path.exists():
                continue
            
            try:
                with open(label_path, "r", encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        
                        total_count += 1
                        
                        try:
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            if _check_bbox_overflow(x_center, y_center, width, height):
                                overflow_count += 1
                                if len(overflow_examples) < ctx.options.top_n_anomalies:
                                    overflow_examples.append({
                                        "split": split_name,
                                        "file": label_file,
                                        "line": line_num,
                                        "bbox": [x_center, y_center, width, height],
                                    })
                        except (ValueError, IndexError):
                            pass
            except IOError:
                pass
    
    if total_count == 0:
        return CheckResult(
            name="bbox_within_image",
            severity=CheckSeverity.PASS,
            summary="无需检查（无标注）",
        )
    
    overflow_ratio = overflow_count / total_count
    
    if overflow_ratio >= 0.1:
        severity = CheckSeverity.ERROR
    elif overflow_count > 0:
        severity = CheckSeverity.WARNING
    else:
        severity = CheckSeverity.PASS
    
    return CheckResult(
        name="bbox_within_image",
        severity=severity,
        summary=f"发现 {overflow_count}/{total_count} 个越界边界框 ({overflow_ratio:.1%})",
        details={"overflow_count": overflow_count, "total_count": total_count, "examples": overflow_examples},
    )
