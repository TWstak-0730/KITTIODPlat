"""
推理流水线配置

提供推理流水线的配置加载功能。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """推理流水线配置"""
    # 帧源配置
    source: str = ""
    source_type: str = "auto"
    
    # 可视化配置
    viz_enabled: bool = True
    show_labels: bool = True
    show_conf: bool = True
    show_boxes: bool = True
    line_width: int = 2
    
    # 标签映射
    label_mapping: Optional[Dict[str, str]] = None
    color_mapping: Optional[Dict[str, tuple[int, int, int]]] = None
    default_color: tuple[int, int, int] = (0, 255, 0)
    font_path: Optional[str] = None
    
    # 性能配置
    batch_size: int = 1
    warmup_frames: int = 0
    
    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "PipelineConfig":
        """从YAML文件加载配置"""
        if not yaml_path.exists():
            return cls()
        
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            
            if data is None:
                return cls()
            
            # 提取配置
            config = cls()
            
            if "source" in data:
                config.source = str(data["source"])
            
            if "source_type" in data:
                config.source_type = data["source_type"]
            
            if "visualization" in data:
                viz = data["visualization"]
                config.viz_enabled = viz.get("enabled", True)
                config.show_labels = viz.get("show_labels", True)
                config.show_conf = viz.get("show_conf", True)
                config.show_boxes = viz.get("show_boxes", True)
                config.line_width = viz.get("line_width", 2)
            
            if "labels" in data:
                labels = data["labels"]
                if "mapping" in labels:
                    config.label_mapping = labels["mapping"]
                if "colors" in labels:
                    config.color_mapping = {
                        k: tuple(v) for k, v in labels["colors"].items()
                    }
            
            if "performance" in data:
                perf = data["performance"]
                config.batch_size = perf.get("batch_size", 1)
                config.warmup_frames = perf.get("warmup_frames", 0)
            
            return config
            
        except Exception as e:
            logger.warning(f"加载流水线配置失败: {e}")
            return cls()
    
    def to_audit(self) -> dict[str, Any]:
        """生成审计数据"""
        return {
            "source": self.source,
            "source_type": self.source_type,
            "viz_enabled": self.viz_enabled,
            "show_labels": self.show_labels,
            "show_conf": self.show_conf,
            "show_boxes": self.show_boxes,
            "batch_size": self.batch_size,
            "warmup_frames": self.warmup_frames,
        }


def load_pipeline_config(yaml_path: Optional[Path] = None) -> PipelineConfig:
    """加载流水线配置"""
    if yaml_path is None:
        return PipelineConfig()
    return PipelineConfig.from_yaml(yaml_path)
