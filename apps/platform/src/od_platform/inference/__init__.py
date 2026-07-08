"""
推理模块

提供YOLO模型推理功能，支持多线程流水线加速。
"""

from od_platform.inference.service import InferService, infer_yolo
from od_platform.inference.result import InferResult, InferStats
from od_platform.inference.cancel import CancelToken
from od_platform.inference.hooks import InferHooks, FrameEvent, ProgressEvent
from od_platform.inference.sinks import OutputSink, NullSink, LocalFileSink
from od_platform.inference.overlay import FPSCounter, Metrics, draw_hud, draw_pause
from od_platform.inference.pipeline import ThreadedPipeline

__all__ = [
    # 服务
    "InferService",
    "infer_yolo",
    # 结果
    "InferResult",
    "InferStats",
    # 取消
    "CancelToken",
    # 钩子
    "InferHooks",
    "FrameEvent",
    "ProgressEvent",
    # 输出
    "OutputSink",
    "NullSink",
    "LocalFileSink",
    # 覆盖层
    "FPSCounter",
    "Metrics",
    "draw_hud",
    "draw_pause",
    # 流水线
    "ThreadedPipeline",
]
