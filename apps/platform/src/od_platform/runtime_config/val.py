"""
YOLO验证配置类
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import field_validator

from od_platform.runtime_config.base import BaseConfig


class YOLOValConfig(BaseConfig):
    """YOLO验证配置"""
    
    FRAMEWORK_ONLY_FIELDS: ClassVar[set[str]] = BaseConfig.FRAMEWORK_ONLY_FIELDS | {"experiment_name", "task"}
    
    # 核心参数
    task: str = "detect"
    experiment_name: str | None = None
    
    # 验证控制
    split: str = "val"
    conf: float = 0.001
    iou: float = 0.6
    max_det: int = 300
    
    # 评估设置
    half: bool = False
    plots: bool = False
    save_json: bool = False
    save_hybrid: bool = False
    
    # 任务特定
    mask_ratio: int = 4
    overlap_mask: bool = True
    dnn: bool = False
    
    @field_validator("task", mode="before")
    @classmethod
    def _validate_task(cls, v: Any) -> str:
        """验证task参数"""
        valid_tasks = {"detect", "segment"}
        if v not in valid_tasks:
            raise ValueError(f"task 必须是 {valid_tasks} 之一，当前: {v}")
        return v
    
    def get_field_groups(self) -> dict[str, list[str]]:
        """获取字段分组"""
        base_groups = super().get_field_groups()
        base_groups.update({
            "验证控制": ["split", "conf", "iou", "max_det"],
            "评估设置": ["half", "plots", "save_json", "save_hybrid"],
            "任务特定": ["mask_ratio", "overlap_mask", "dnn"],
        })
        base_groups["核心参数"].extend(["task", "experiment_name"])
        return base_groups
