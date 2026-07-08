"""
常量定义模块

提供项目级别的常量定义，包括：
- 任务类型
- 标注格式
- 划分策略
- 质量阈值
"""

from __future__ import annotations

from enum import Enum


class Task(str, Enum):
    """支持的视觉任务类型"""
    DETECT = "detect"
    SEGMENT = "segment"
    CLASSIFY = "classify"


class AnnotationFormat(str, Enum):
    """支持的标注格式"""
    PASCAL_VOC = "pascal_voc"
    VOC = "voc"
    XML = "xml"
    COCO = "coco"
    YOLO = "yolo"


class SplitStrategy(str, Enum):
    """支持的数据集划分策略"""
    RANDOM = "random"
    STRATIFIED = "stratified"
    STRATIFIED_MULTILABEL = "stratified_multilabel"


# ============================================================
# 质量阈值
# ============================================================

# 覆盖率阈值
COVERAGE_HARD_THRESHOLD = 0.50  # 低于此值硬停
COVERAGE_SOFT_THRESHOLD = 0.90  # 低于此值警告

# 默认划分比例
DEFAULT_TRAIN_RATE = 0.8
DEFAULT_VAL_RATE = 0.1
# test_rate = 1 - train_rate - val_rate

# 默认随机种子
DEFAULT_RANDOM_SEED = 1210

# 格式别名映射
FORMAT_ALIASES = {
    "pascal_voc": AnnotationFormat.PASCAL_VOC,
    "voc": AnnotationFormat.VOC,
    "xml": AnnotationFormat.XML,
    "coco": AnnotationFormat.COCO,
    "yolo": AnnotationFormat.YOLO,
}

# 策略别名映射
STRATEGY_ALIASES = {
    "random": SplitStrategy.RANDOM,
    "stratified": SplitStrategy.STRATIFIED,
    "stratified_multilabel": SplitStrategy.STRATIFIED_MULTILABEL,
}
