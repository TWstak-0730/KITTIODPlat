"""
落盘模块

将划分结果写入文件系统。
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from od_platform.data_pipeline.split.manifest import SplitManifest


@dataclass
class SplitOutputDirs:
    """输出目录结构"""
    train_images: Path
    train_labels: Path
    val_images: Path
    val_labels: Path
    test_images: Path
    test_labels: Path
    
    @classmethod
    def from_root(cls, root: Path) -> SplitOutputDirs:
        return cls(
            train_images=root / "train" / "images",
            train_labels=root / "train" / "labels",
            val_images=root / "val" / "images",
            val_labels=root / "val" / "labels",
            test_images=root / "test" / "images",
            test_labels=root / "test" / "labels",
        )


def _copy_or_link(src: Path, dst: Path) -> None:
    """复制或硬链接文件"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        os.link(src, dst)  # 硬链接
    except OSError:
        shutil.copy2(src, dst)  # 退回复制


def materialize(
    manifest: SplitManifest,
    dirs: SplitOutputDirs,
    *,
    image_root: Path,
    labels_root: Path,
) -> dict[str, int]:
    """
    将划分结果落盘
    
    Args:
        manifest: 划分结果
        dirs: 输出目录
        image_root: 原始图片根目录
        labels_root: 原始标签根目录
        
    Returns:
        各组的文件数量
    """
    counts = {"train": 0, "val": 0, "test": 0}
    
    for split_name, pairs, img_dir, lbl_dir in [
        ("train", manifest.train, dirs.train_images, dirs.train_labels),
        ("val", manifest.val, dirs.val_images, dirs.val_labels),
        ("test", manifest.test, dirs.test_images, dirs.test_labels),
    ]:
        for img_path, lbl_path in pairs:
            # 复制图片
            if img_path.exists():
                dst_img = img_dir / img_path.name
                _copy_or_link(img_path, dst_img)
            
            # 复制标签
            if lbl_path.exists():
                dst_lbl = lbl_dir / lbl_path.name
                _copy_or_link(lbl_path, dst_lbl)
            
            counts[split_name] += 1
    
    return counts
