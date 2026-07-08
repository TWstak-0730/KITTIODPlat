"""
YOLO训练配置类
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import field_validator

from od_platform.runtime_config.base import BaseConfig


class YOLOTrainConfig(BaseConfig):
    """YOLO训练配置"""
    
    FRAMEWORK_ONLY_FIELDS: ClassVar[set[str]] = BaseConfig.FRAMEWORK_ONLY_FIELDS | {"experiment_name"}
    
    # 核心参数
    task: str = "detect"
    experiment_name: str | None = None
    
    # 训练控制
    epochs: int = 100
    time: float | None = None
    patience: int = 50
    resume: bool = False
    close_mosaic: int = 10
    multi_scale: bool = False
    fraction: float = 1.0
    freeze: int | list | None = None
    
    # 优化器配置
    optimizer: str = "auto"
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    cos_lr: bool = False
    
    # 学习率预热
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    
    # 损失权重
    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5
    pose: float = 12.0
    kobj: float = 1.0
    nbs: int = 64
    
    # 数据增强-颜色
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    bgr: float = 1.0
    
    # 数据增强-几何
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    
    # 数据增强-拼接
    mosaic: float = 1.0
    mixup: float = 0.0
    copy_paste: float = 0.0
    
    # 验证和输出
    val: bool = True
    plots: bool = True
    save_period: int = -1
    
    # 任务特定
    overlap_mask: bool = True
    mask_ratio: int = 4
    dropout: float = 0.0
    copy_paste_mode: str = "flip"
    auto_augment: str = "randaugment"
    erasing: float = 0.4
    
    # 高级设置
    pretrained: bool = True
    single_cls: bool = False
    classes: int | None = None
    compile: bool = False
    profile: bool = False
    augmentations: str | None = None
    
    @field_validator("task", mode="before")
    @classmethod
    def _validate_task(cls, v: Any) -> str:
        """验证task参数"""
        valid_tasks = {"detect", "segment"}
        if v not in valid_tasks:
            raise ValueError(f"task 必须是 {valid_tasks} 之一，当前: {v}。如果需要自定义名称，请使用 experiment_name 字段")
        return v
    
    def get_field_groups(self) -> dict[str, list[str]]:
        """获取字段分组"""
        base_groups = super().get_field_groups()
        base_groups.update({
            "训练控制": ["epochs", "time", "patience", "resume", "close_mosaic", "multi_scale", "fraction", "freeze"],
            "优化器配置": ["optimizer", "lr0", "lrf", "momentum", "weight_decay", "cos_lr"],
            "学习率预热": ["warmup_epochs", "warmup_momentum", "warmup_bias_lr"],
            "损失权重": ["box", "cls", "dfl", "pose", "kobj", "nbs"],
            "数据增强-颜色": ["hsv_h", "hsv_s", "hsv_v", "bgr"],
            "数据增强-几何": ["degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr"],
            "数据增强-拼接": ["mosaic", "mixup", "copy_paste"],
            "验证和输出": ["val", "plots", "save_period"],
            "任务特定": ["overlap_mask", "mask_ratio", "dropout", "copy_paste_mode", "auto_augment", "erasing"],
            "高级设置": ["pretrained", "single_cls", "classes", "compile", "profile", "augmentations"],
        })
        base_groups["核心参数"].extend(["task", "experiment_name"])
        return base_groups
