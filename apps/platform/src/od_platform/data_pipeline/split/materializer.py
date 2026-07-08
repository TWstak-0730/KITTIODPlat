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
    def for_dataset_root(cls, root: Path) -> SplitOutputDirs:
        """从数据集根目录创建"""
        return cls(
            train_images=root / "train" / "images",
            train_labels=root / "train" / "labels",
            val_images=root / "val" / "images",
            val_labels=root / "val" / "labels",
            test_images=root / "test" / "images",
            test_labels=root / "test" / "labels",
        )


def _copy_or_link(src: Path, dst: Path, *, relative_to: Path | None = None) -> None:
    """复制或硬链接文件，保持相对路径结构"""
    if relative_to:
        try:
            rel_path = src.relative_to(relative_to)
        except ValueError:
            rel_path = Path(src.name)
        dst = dst / rel_path
    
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
    # 清理已有目录
    for dir_path in [
        dirs.train_images, dirs.train_labels,
        dirs.val_images, dirs.val_labels,
        dirs.test_images, dirs.test_labels,
    ]:
        if dir_path.exists():
            shutil.rmtree(dir_path)
    
    counts = {"train": 0, "val": 0, "test": 0}
    
    for split_name, pairs, img_dir, lbl_dir in [
        ("train", manifest.train, dirs.train_images, dirs.train_labels),
        ("val", manifest.val, dirs.val_images, dirs.val_labels),
        ("test", manifest.test, dirs.test_images, dirs.test_labels),
    ]:
        for img_path, lbl_path in pairs:
            # 复制图片（保持相对路径结构）
            if img_path.exists():
                _copy_or_link(img_path, img_dir, relative_to=image_root)
            
            # 复制标签（保持相对路径结构）
            if lbl_path.exists():
                _copy_or_link(lbl_path, lbl_dir, relative_to=labels_root)
            
            counts[split_name] += 1
    
    return counts
