"""
类别平衡报告
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ClassBalanceReport:
    """类别平衡报告"""
    classes: list[str]
    train_counts: dict[str, int] = field(default_factory=dict)
    val_counts: dict[str, int] = field(default_factory=dict)
    test_counts: dict[str, int] = field(default_factory=dict)
    
    @property
    def total_per_class(self) -> dict[str, int]:
        """每个类的总数"""
        result = {}
        for cls in self.classes:
            result[cls] = (
                self.train_counts.get(cls, 0)
                + self.val_counts.get(cls, 0)
                + self.test_counts.get(cls, 0)
            )
        return result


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
    
    # 统计每个类的图片数
    for img_key, labels in labels_per_image.items():
        for label in labels:
            if label in classes:
                # 简化：假设均匀分布
                report.train_counts[label] = report.train_counts.get(label, 0) + 1
                report.val_counts[label] = report.val_counts.get(label, 0) + 1
                report.test_counts[label] = report.test_counts.get(label, 0) + 1
    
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
    
    total = report.total_per_class
    max_count = max(total.values()) if total else 1
    
    for cls in report.classes:
        count = total.get(cls, 0)
        ratio = count / max_count if max_count > 0 else 0
        warning = ratio < 0.5  # 少于50%视为不平衡
        
        status = "⚠️" if warning else "✓"
        lines.append((f"{status} {cls}: {count} 张图片", warning))
    
    return lines
