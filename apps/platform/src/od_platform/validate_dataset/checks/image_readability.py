"""
图片可读性检查项

轻量级图片可读性检查（不读取完整像素数据）。
"""

from __future__ import annotations

import struct
from pathlib import Path

from od_platform.validate_dataset.registry import CheckContext, CheckResult, CheckSeverity, check


def _check_image_header(image_path: Path) -> bool:
    """检查图片文件头是否有效"""
    try:
        with open(image_path, "rb") as f:
            header = f.read(8)
            
            # JPEG: FF D8 FF
            if header[:3] == b'\xff\xd8\xff':
                return True
            
            # PNG: 89 50 4E 47
            if header[:4] == b'\x89PNG':
                return True
            
            # BMP: 42 4D
            if header[:2] == b'BM':
                return True
            
            # TIFF: 49 49 或 4D 4D
            if header[:2] in (b'II', b'MM'):
                return True
            
            return False
    except Exception:
        return False


@check("image_readability")
def check_image_readability(ctx: CheckContext) -> CheckResult:
    """检查图片可读性"""
    corrupt_count = 0
    total_count = 0
    
    for split_name, stats in ctx.snapshot.splits.items():
        for img_file in stats.images:
            img_path = ctx.snapshot.data_root / "images" / split_name / img_file
            if not img_path.exists():
                continue
            
            total_count += 1
            
            if not _check_image_header(img_path):
                corrupt_count += 1
    
    if total_count == 0:
        return CheckResult(
            name="image_readability",
            severity=CheckSeverity.PASS,
            summary="无需检查（无图片）",
        )
    
    if corrupt_count > 0:
        severity = CheckSeverity.WARNING if corrupt_count < total_count * 0.1 else CheckSeverity.ERROR
        return CheckResult(
            name="image_readability",
            severity=severity,
            summary=f"发现 {corrupt_count} 个损坏图片",
            details={"corrupt_count": corrupt_count, "total_count": total_count},
        )
    
    return CheckResult(
        name="image_readability",
        severity=CheckSeverity.PASS,
        summary=f"所有 {total_count} 个图片可读",
    )
