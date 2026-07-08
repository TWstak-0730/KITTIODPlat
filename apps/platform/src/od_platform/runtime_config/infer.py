"""
YOLO推理配置类
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import field_validator

from od_platform.runtime_config.base import BaseConfig


class YOLOInferConfig(BaseConfig):
    """YOLO推理配置"""
    
    FRAMEWORK_ONLY_FIELDS: ClassVar[set[str]] = BaseConfig.FRAMEWORK_ONLY_FIELDS | {"experiment_name", "task"}
    
    # 核心参数
    task: str = "detect"
    experiment_name: str | None = None
    source: str | None = None
    
    # 推理控制
    conf: float = 0.25
    iou: float = 0.7
    max_det: int = 300
    classes: int | None = None
    agnostic_nms: bool = False
    augment: bool = False
    
    # 视频流
    vid_stride: int = 1
    stream: bool = False
    stream_buffer: bool = False
    
    # 输出控制
    save_txt: bool = False
    save_conf: bool = False
    save_crop: bool = False
    save_frames: bool = False
    show: bool = False
    show_labels: bool = True
    show_conf: bool = True
    show_boxes: bool = True
    line_width: int | None = None
    
    # 任务特定
    retina_masks: bool = False
    visualize: bool = False
    embed: list | None = None
    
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
            "推理控制": ["conf", "iou", "max_det", "classes", "agnostic_nms", "augment"],
            "视频流": ["vid_stride", "stream", "stream_buffer"],
            "输出控制": ["save_txt", "save_conf", "save_crop", "save_frames", "show", "show_labels", "show_conf", "show_boxes", "line_width"],
            "任务特定": ["retina_masks", "visualize", "embed"],
        })
        base_groups["核心参数"].extend(["task", "experiment_name", "source"])
        return base_groups
