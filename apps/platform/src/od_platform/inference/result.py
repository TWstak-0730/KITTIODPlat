"""
推理结果数据结构
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class InferStats:
    """推理统计信息"""
    frames: int = 0
    detections: int = 0
    per_class: dict[str, int] = field(default_factory=dict)
    infer_time_sec: float = 0.0
    
    @property
    def avg_fps(self) -> float:
        return self.frames / self.infer_time_sec if self.infer_time_sec > 0 else 0.0
    
    @property
    def avg_latency_ms(self) -> float:
        return (self.infer_time_sec / self.frames * 1000.0) if self.frames else 0.0
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "detections": self.detections,
            "per_class": dict(self.per_class),
            "infer_time_sec": round(self.infer_time_sec, 4),
            "avg_fps": round(self.avg_fps, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


@dataclass(frozen=True)
class InferResult:
    """推理结果"""
    success: bool
    output_dir: Path | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    infer_time: float | None = None
    saved: bool = False
    error: str | None = None
    audit_path: Path | None = None
    log_path: Path | None = None
