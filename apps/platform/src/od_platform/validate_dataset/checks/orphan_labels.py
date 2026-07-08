"""
孤儿标签检查项
"""

from __future__ import annotations

import logging
from pathlib import Path

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


@check("orphan_labels")
def check_orphan_labels(ctx: CheckContext) -> CheckResult:
    """
    检查有标签无图片的孤儿文件
    """
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    orphan_count = 0
    total_labels = 0
    
    for split_name, stats in ctx.snapshot.splits.items():
        total_labels += len(stats.labels)
        
        for label_file in stats.labels:
            label_stem = Path(label_file).stem
            
            # 检查是否有对应的图片
            has_image = False
            for img_file in stats.images:
                if Path(img_file).stem == label_stem:
                    has_image = True
                    break
            
            if not has_image:
                orphan_count += 1
    
    if total_labels == 0:
        return CheckResult(
            name="orphan_labels",
            severity=CheckSeverity.PASS,
            summary="无需检查（无标签）",
        )
    
    orphan_ratio = orphan_count / total_labels
    
    if orphan_ratio >= 0.1:
        severity = CheckSeverity.WARNING
    elif orphan_count > 0:
        severity = CheckSeverity.INFO
    else:
        severity = CheckSeverity.PASS
    
    return CheckResult(
        name="orphan_labels",
        severity=severity,
        summary=f"发现 {orphan_count} 个孤儿标签 ({orphan_ratio:.1%})",
        details={"orphan_count": orphan_count, "total_labels": total_labels},
    )
