"""
类别平衡报告
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ClassStat:
    """单个类别的统计信息"""
    name: str
    image_count: int = 0
    box_count: int = 0
    
    @property
    def image_pct(self) -> float:
        """图片占比"""
        return 0.0  # 由外部计算
    
    @property
    def box_pct(self) -> float:
        """框数占比"""
        return 0.0  # 由外部计算


@dataclass
class ClassBalanceReport:
    """类别平衡报告"""
    classes: list[str]
    class_stats: dict[str, ClassStat] = field(default_factory=dict)
    total_images: int = 0
    total_boxes: int = 0
    
    @property
    def imbalance_ratio(self) -> float:
        """失衡比"""
        if not self.class_stats:
            return 1.0
        
        counts = [s.image_count for s in self.class_stats.values() if s.image_count > 0]
        if not counts:
            return 1.0
        
        max_count = max(counts)
        min_count = min(counts)
        return max_count / min_count if min_count > 0 else float('inf')


def analyze_class_balance(
    labels_per_image: dict[str, list[str]],
    classes: list[str],
    train_rate: float,
    val_rate: float,
) -> ClassBalanceReport:
    """
    分析类别平衡
    
    Args:
        labels_per_image: 每张图片的标签列表
        classes: 类名列表
        train_rate: 训练集比例
        val_rate: 验证集比例
        
    Returns:
        类别平衡报告
    """
    report = ClassBalanceReport(classes=classes)
    
    # 统计每个类的图片数和框数
    for img_key, labels in labels_per_image.items():
        for label in labels:
            if label in classes:
                if label not in report.class_stats:
                    report.class_stats[label] = ClassStat(name=label)
                
                report.class_stats[label].image_count += 1
                # 框数假设为1（简化计算）
                report.class_stats[label].box_count += 1
    
    # 计算总数
    report.total_images = sum(s.image_count for s in report.class_stats.values())
    report.total_boxes = sum(s.box_count for s in report.class_stats.values())
    
    return report


def render_balance_report(report: ClassBalanceReport, source_format: str = "") -> list[tuple[str, bool]]:
    """
    渲染平衡报告
    
    Args:
        report: 类别平衡报告
        source_format: 源格式
        
    Returns:
        (行文本, 是否警告) 列表
    """
    lines: list[tuple[str, bool]] = []
    
    lines.append(("类别平衡报告", False))
    lines.append(("-" * 40, False))
    
    if not report.class_stats:
        lines.append(("无类别数据", False))
        return lines
    
    # 计算最大值
    max_image_count = max(s.image_count for s in report.class_stats.values()) if report.class_stats else 1
    
    for cls_name, stats in sorted(report.class_stats.items()):
        image_ratio = stats.image_count / max_image_count if max_image_count > 0 else 0
        
        # 判断是否不平衡
        if image_ratio < 0.1:
            status = "⚠️ 严重不足"
            warning = True
        elif image_ratio < 0.3:
            status = "⚠️ 偏少"
            warning = True
        elif image_ratio < 0.5:
            status = "ℹ️ 轻度失衡"
            warning = False
        else:
            status = "✓ 正常"
            warning = False
        
        lines.append((
            f"{status} {cls_name}: {stats.image_count} 张图片, {stats.box_count} 个框",
            warning
        ))
    
    # 失衡比
    if report.imbalance_ratio >= 10:
        lines.append(("", False))
        lines.append((f"⚠️ 整体失衡比: {report.imbalance_ratio:.1f}x", True))
    
    return lines
