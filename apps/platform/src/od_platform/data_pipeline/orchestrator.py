"""
数据流水线编排器

串联格式转换、划分、落盘的完整流程。
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from od_platform.common import paths
from od_platform.data_pipeline.convert.registry import get_converter, ConvertOptions
from od_platform.data_pipeline.split.split_service import split_pairs
from od_platform.data_pipeline.split.materializer import materialize, SplitOutputDirs
from od_platform.data_pipeline.split.yaml_writer import write_dataset_yaml
from od_platform.data_pipeline.split.report import analyze_class_balance, render_balance_report


@dataclass
class DatasetPipelineResult:
    """流水线执行结果"""
    counts: dict[str, int]
    yaml_path: Path
    processed_root: Path
    classes: list[str]


class DatasetPipeline:
    """数据集处理流水线"""
    
    def __init__(
        self,
        dataset: str,
        annotation_format: str,
        *,
        task: str = "detect",
        train_rate: float = 0.8,
        val_rate: float = 0.1,
        classes: list[str] | None = None,
        random_state: int = 1210,
        split_strategy: str = "random",
        convert_extra: dict | None = None,
        overwrite: bool = False,
        coco_cls91to80: bool = False,
    ):
        self.dataset = dataset
        self.annotation_format = annotation_format
        self.task = task
        self.train_rate = train_rate
        self.val_rate = val_rate
        self.classes = classes
        self.random_state = random_state
        self.split_strategy = split_strategy
        self.convert_extra = convert_extra or {}
        self.overwrite = overwrite
        self.coco_cls91to80 = coco_cls91to80
    
    def run(self) -> DatasetPipelineResult:
        """执行流水线"""
        # 1. 校验原始目录
        raw_dir = paths.dataset_raw_dir(self.dataset)
        if not raw_dir.exists():
            raise FileNotFoundError(f"原始数据集不存在: {raw_dir}")
        
        # 2. 查找标注目录
        annotations_dir = None
        for name in ["annotations", "labels", "Annotations"]:
            candidate = raw_dir / name
            if candidate.exists():
                annotations_dir = candidate
                break
        
        if annotations_dir is None:
            raise FileNotFoundError(f"未找到标注目录: {raw_dir}")
        
        # 3. 查找图片目录
        images_dir = None
        for name in ["images", "Images"]:
            candidate = raw_dir / name
            if candidate.exists():
                images_dir = candidate
                break
        
        if images_dir is None:
            images_dir = raw_dir  # 假设图片在根目录
        
        # 4. 使用 tempfile 进行转换（保护 raw 只读）
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            staging_labels = tmp_path / "labels"
            
            # 5. 转换格式
            options = ConvertOptions(
                task=self.task,
                overwrite=self.overwrite,
                classes=self.classes,
                coco_cls91to80=self.coco_cls91to80,
                extra=self.convert_extra,
            )
            
            converter_entry = get_converter(self.annotation_format, self.task)
            classes = converter_entry.func(annotations_dir, staging_labels, options)
            
            # 6. 配对图片和标签
            pairs = self._pair_images_with_labels(images_dir, staging_labels)
            
            # 7. 构建标签映射
            labels_per_image = self._build_labels_per_image(pairs, staging_labels)
            
            # 8. 类别平衡报告
            report = analyze_class_balance(labels_per_image, classes, self.train_rate, self.val_rate)
            balance_lines = render_balance_report(report, self.annotation_format)
            for line, is_warning in balance_lines:
                if is_warning:
                    print(f"  ⚠️ {line}")
                else:
                    print(f"  {line}")
            
            # 9. 划分数据集
            manifest = split_pairs(
                pairs,
                train_rate=self.train_rate,
                val_rate=self.val_rate,
                random_state=self.random_state,
                strategy=self.split_strategy,
                labels_per_image=labels_per_image,
            )
            
            # 10. 落盘
            processed_dir = paths.dataset_processed_dir(self.dataset)
            dirs = SplitOutputDirs.from_root(processed_dir)
            
            counts = materialize(
                manifest,
                dirs,
                image_root=images_dir,
                labels_root=staging_labels,
            )
            
            # 11. 生成 YAML
            yaml_path = paths.dataset_yaml_path(self.dataset)
            write_dataset_yaml(
                yaml_path,
                dataset_root=processed_dir,
                classes=classes,
                manifest=manifest,
                dataset_name=self.dataset,
                source_format=self.annotation_format,
                task=self.task,
            )
            
            return DatasetPipelineResult(
                counts=counts,
                yaml_path=yaml_path,
                processed_root=processed_dir,
                classes=classes,
            )
    
    def _pair_images_with_labels(
        self,
        images_dir: Path,
        labels_dir: Path,
    ) -> list[tuple[Path, Path]]:
        """配对图片和标签"""
        pairs = []
        
        # 支持的图片格式
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        
        for img_path in images_dir.rglob("*"):
            if img_path.suffix.lower() in image_extensions:
                # 查找对应的标签文件
                lbl_path = labels_dir / (img_path.stem + ".txt")
                pairs.append((img_path, lbl_path))
        
        return pairs
    
    def _build_labels_per_image(
        self,
        pairs: list[tuple[Path, Path]],
        labels_dir: Path,
    ) -> dict[str, list[str]]:
        """构建每张图片的标签映射"""
        result = {}
        
        for img_path, lbl_path in pairs:
            img_key = str(img_path)
            labels = []
            
            if lbl_path.exists():
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if parts:
                            # YOLO 格式：class_id x_center y_center width height
                            # 这里只返回 class_id 字符串
                            labels.append(parts[0])
            
            result[img_key] = labels
        
        return result
