"""
推理模块

提供YOLO模型推理功能。
"""

from od_platform.inference.service import InferService, infer_yolo
from od_platform.inference.result import InferResult, InferStats
from od_platform.inference.cancel import CancelToken

__all__ = [
    "InferService",
    "infer_yolo",
    "InferResult",
    "InferStats",
    "CancelToken",
]
