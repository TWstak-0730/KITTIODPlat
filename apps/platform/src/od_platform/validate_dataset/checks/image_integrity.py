"""
图像完整性检查项
"""

from __future__ import annotations

import logging
from pathlib import Path

from od_platform.validate_dataset.registry import check, CheckResult, CheckSeverity, CheckContext

logger = logging.getLogger(__name__)


@check("image_integrity")
def check_image_integrity(ctx: CheckContext) -> CheckResult:
    """
    检查图像完整性（默认关闭）
    """
    if not ctx.options.check_images:
        return CheckResult(
            name="image_integrity",
            severity=CheckSeverity.INFO,
            summary="图像完整性检查未开启（使用 --check-images 开启）",
        )
    
    try:
        from PIL import Image
    except ImportError:
        return CheckResult(
            name="image_integrity",
            severity=CheckSeverity.INFO,
            summary="Pillow 未安装，图像检查跳过",
        )
    
    corrupt_count = 0
    total_count = 0
    
    for split_name, stats in ctx.snapshot.splits.items():
        for img_file in stats.images:
            img_path = ctx.snapshot.data_root / "images" / split_name / img_file
            if not img_path.exists():
                continue
            
            total_count += 1
            
            try:
                with Image.open(img_path) as img:
                    img.verify()  # 验证图像完整性
            except Exception:
                corrupt_count += 1
    
    if total_count == 0:
        return CheckResult(
            name="image_integrity",
            severity=CheckSeverity.PASS,
            summary="无需检查（无图片）",
        )
    
    if corrupt_count > 0:
        severity = CheckSeverity.ERROR if corrupt_count / total_count >= 0.1 else CheckSeverity.WARNING
        summary = f"发现 {corrupt_count}/{total_count} 个损坏图片"
    else:
        severity = CheckSeverity.PASS
        summary = f"所有 {total_count} 个图片完整"
    
    return CheckResult(
        name="image_integrity",
        severity=severity,
        summary=summary,
        details={"corrupt_count": corrupt_count, "total_count": total_count},
    )
