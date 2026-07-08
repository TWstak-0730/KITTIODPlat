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


class _ConstantGroup:
    """常量组基类"""
    
    @classmethod
    def all(cls) -> list[str]:
        """返回所有常量值"""
        return [v.value for v in cls]
    
    @classmethod
    def contains(cls, value: str) -> bool:
        """检查值是否在常量组中"""
        return value in cls.all()


class Task(_ConstantGroup, str, Enum):
    """支持的视觉任务类型"""
    DETECT = "detect"
    SEGMENT = "segment"


class AnnotationFormat(_ConstantGroup, str, Enum):
    """支持的标注格式"""
    PASCAL_VOC = "pascal_voc"
    VOC = "voc"
    XML = "xml"
    COCO = "coco"
    YOLO = "yolo"


class SplitStrategy(_ConstantGroup, str, Enum):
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

# 默认随机种子
DEFAULT_RANDOM_SEED = 1210

# 平衡报告阈值
CLASS_MIN_IMAGES_HARD = 2
CLASS_MIN_BOXES_WARN = 5
CLASS_MIN_BOX_SHARE = 0.01
CLASS_IMBALANCE_WARN_RATIO = 50
CLASS_IMBALANCE_INFO_RATIO = 10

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

# 图片扩展名
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
