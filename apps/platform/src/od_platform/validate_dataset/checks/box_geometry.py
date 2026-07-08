"""
边界框几何检查项
"""

from __future__ import annotations

import logging
from pathlib import Path

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)

# 阈值常量
DEGENERATE_BOX_MIN_SIZE = 1e-6
EXTREME_ASPECT_RATIO = 100


@check("box_geometry")
def check_box_geometry(ctx: CheckContext) -> CheckResult:
    """
    检查边界框几何质量（退化框和极端宽高比）
    """
    if ctx.snapshot.task_type != "detect":
        return CheckResult(
            name="box_geometry",
            severity=CheckSeverity.INFO,
            summary="非detect任务，跳过检查",
        )
    
    degenerate_count = 0
    extreme_ratio_count = 0
    total_count = 0
    examples = []
    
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
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            # 检查退化框
                            if width < DEGENERATE_BOX_MIN_SIZE or height < DEGENERATE_BOX_MIN_SIZE:
                                degenerate_count += 1
                                if len(examples) < ctx.options.top_n_anomalies:
                                    examples.append({
                                        "split": split_name,
                                        "file": label_file,
                                        "line": line_num,
                                        "type": "degenerate",
                                        "width": width,
                                        "height": height,
                                    })
                            
                            # 检查极端宽高比
                            if width > 0 and height > 0:
                                aspect_ratio = max(width / height, height / width)
                                if aspect_ratio > EXTREME_ASPECT_RATIO:
                                    extreme_ratio_count += 1
                                    if len(examples) < ctx.options.top_n_anomalies:
                                        examples.append({
                                            "split": split_name,
                                            "file": label_file,
                                            "line": line_num,
                                            "type": "extreme_ratio",
                                            "aspect_ratio": aspect_ratio,
                                        })
                        except (ValueError, IndexError):
                            pass
            except IOError:
                pass
    
    if total_count == 0:
        return CheckResult(
            name="box_geometry",
            severity=CheckSeverity.PASS,
            summary="无需检查（无标注）",
        )
    
    issues = degenerate_count + extreme_ratio_count
    
    if issues > 0:
        severity = CheckSeverity.WARNING
        summary = f"发现 {issues} 个问题边界框（退化: {degenerate_count}, 极端宽高比: {extreme_ratio_count}）"
    else:
        severity = CheckSeverity.PASS
        summary = "边界框几何质量良好"
    
    return CheckResult(
        name="box_geometry",
        severity=severity,
        summary=summary,
        details={"degenerate": degenerate_count, "extreme_ratio": extreme_ratio_count, "examples": examples},
    )
