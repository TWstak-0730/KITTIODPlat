"""
YAML 配置生成器
"""

from __future__ import annotations

from pathlib import Path

import yaml

from od_platform.data_pipeline.split.manifest import SplitManifest


def write_dataset_yaml(
    yaml_path: Path,
    *,
    dataset_root: Path,
    classes: list[str],
    manifest: SplitManifest,
    dataset_name: str = "",
    source_format: str = "",
    task: str = "detect",
) -> None:
    """
    生成 dataset.yaml 配置文件
    
    Args:
        yaml_path: 输出 YAML 文件路径
        dataset_root: 数据集根目录
        classes: 类名列表
        manifest: 划分结果
        dataset_name: 数据集名称
        source_format: 源格式
        task: 任务类型
    """
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    
    data = {
        "path": str(dataset_root),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(classes),
        "names": {i: name for i, name in enumerate(classes)},
    }
    
    # 添加元数据
    data["odp_meta"] = {
        "dataset_name": dataset_name,
        "source_format": source_format,
        "task": task,
        **manifest.odp_meta_split(),
    }
    
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
