"""
数据集快照

一次扫描，多次复用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SplitStats:
    """单个划分的统计信息"""
    name: str
    images: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    image_count: int = 0
    label_count: int = 0
    class_instances: dict[str, int] = field(default_factory=dict)
    class_images: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetSnapshot:
    """数据集快照"""
    yaml_path: Path
    data_root: Path
    task_type: str
    nc: int
    class_names: list[str]
    splits: dict[str, SplitStats]
    scan_warnings: list[str] = field(default_factory=list)
    yaml_load_error: str | None = None
    
    @property
    def total_images(self) -> int:
        return sum(s.image_count for s in self.splits.values())
    
    @property
    def total_labels(self) -> int:
        return sum(s.label_count for s in self.splits.values())


def build_snapshot(yaml_path: Path, task_type: str | None = None) -> DatasetSnapshot:
    """
    构建数据集快照
    
    Args:
        yaml_path: dataset.yaml 路径
        task_type: 任务类型（可选，从yaml读取）
        
    Returns:
        数据集快照
    """
    scan_warnings = []
    
    # 加载 YAML
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)
    except Exception as e:
        return DatasetSnapshot(
            yaml_path=yaml_path,
            data_root=yaml_path.parent,
            task_type=task_type or "detect",
            nc=0,
            class_names=[],
            splits={},
            yaml_load_error=str(e),
        )
    
    # 解析基本字段
    data_root = Path(yaml_data.get("path", yaml_path.parent))
    if not data_root.is_absolute():
        data_root = yaml_path.parent / data_root
    
    nc = yaml_data.get("nc", 0)
    names = yaml_data.get("names", {})
    
    # 解析类名
    if isinstance(names, dict):
        class_names = [names.get(str(i), f"class_{i}") for i in range(nc)]
    elif isinstance(names, list):
        class_names = names[:nc]
    else:
        class_names = [f"class_{i}" for i in range(nc)]
    
    # 任务类型
    if task_type is None:
        task_type = yaml_data.get("task", "detect")
    
    # 扫描各划分
    splits = {}
    annotations_config = yaml_data.get("annotations", {})
    
    for split_name in ["train", "val", "test"]:
        split_path = yaml_data.get(split_name)
        if split_path is None:
            continue
        
        # 解析划分路径
        if isinstance(split_path, str):
            split_dir = data_root / split_path
        elif isinstance(split_path, dict):
            split_dir = data_root / split_path.get("images", split_path.get("path", ""))
        else:
            continue
        
        # 解析标签目录
        annotations_path = annotations_config.get(split_name)
        if annotations_path:
            labels_dir = data_root / annotations_path
        else:
            labels_dir = None
        
        stats = _scan_split(split_dir, split_name, class_names, data_root, labels_dir)
        splits[split_name] = stats
    
    return DatasetSnapshot(
        yaml_path=yaml_path,
        data_root=data_root,
        task_type=task_type,
        nc=nc,
        class_names=class_names,
        splits=splits,
        scan_warnings=scan_warnings,
    )


def _scan_split(split_dir: Path, split_name: str, class_names: list[str], data_root: Path | None = None, labels_dir: Path | None = None) -> SplitStats:
    """扫描单个划分"""
    images = []
    labels = []
    class_instances: dict[str, int] = {name: 0 for name in class_names}
    class_images: dict[str, int] = {name: 0 for name in class_names}
    
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    
    # 扫描图片
    if split_dir.exists():
        for img_path in split_dir.rglob("*"):
            if img_path.suffix.lower() in image_exts:
                images.append(str(img_path.relative_to(split_dir)))
    
    # 扫描标签 - 使用指定的标签目录或尝试多种目录结构
    if labels_dir is None:
        if data_root is None:
            data_root = split_dir.parent.parent
        
        label_dirs_to_try = [
            split_dir.parent / "labels" / split_name,
            data_root / "annotations" / split_name,
            data_root / "annotations",
            split_dir,
        ]
        
        for candidate in label_dirs_to_try:
            if candidate.exists() and candidate.is_dir():
                # 检查是否有txt文件
                txt_files = list(candidate.glob("*.txt"))
                if txt_files:
                    labels_dir = candidate
                    break
        else:
            labels_dir = split_dir
    
    if labels_dir.exists():
        for lbl_path in labels_dir.rglob("*.txt"):
            labels.append(str(lbl_path.relative_to(labels_dir)))
            
            # 解析标签内容
            try:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            if 0 <= class_id < len(class_names):
                                cls_name = class_names[class_id]
                                class_instances[cls_name] = class_instances.get(cls_name, 0) + 1
                                class_images[cls_name] = class_images.get(cls_name, 0) + 1
            except (ValueError, IndexError, IOError):
                pass
    
    return SplitStats(
        name=split_name,
        images=images,
        labels=labels,
        image_count=len(images),
        label_count=len(labels),
        class_instances=class_instances,
        class_images=class_images,
    )
