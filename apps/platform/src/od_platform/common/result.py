"""
训练结果数据结构

提供训练结果的结构化表示。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrainMetrics:
    """训练指标"""
    # 基础指标
    epoch: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    mAP50: float = 0.0
    mAP50_95: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    
    # 学习率
    lr0: float = 0.0
    lr1: float = 0.0
    lr2: float = 0.0
    
    # 其他指标
    metrics: dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_ultralytics(cls, results: Any) -> "TrainMetrics":
        """从ultralytics结果创建"""
        try:
            # 尝试从results对象提取指标
            if hasattr(results, 'results_dict'):
                d = results.results_dict
                return cls(
                    epoch=d.get('epoch', 0),
                    train_loss=d.get('train/box_loss', 0) + d.get('train/cls_loss', 0) + d.get('train/dfl_loss', 0),
                    val_loss=d.get('val/box_loss', 0) + d.get('val/cls_loss', 0) + d.get('val/dfl_loss', 0),
                    mAP50=d.get('metrics/mAP50(B)', 0),
                    mAP50_95=d.get('metrics/mAP50-95(B)', 0),
                    precision=d.get('metrics/precision(B)', 0),
                    recall=d.get('metrics/recall(B)', 0),
                )
        except Exception:
            pass
        
        return cls()


@dataclass
class TrainResult:
    """训练结果"""
    success: bool
    error: str | None = None
    save_dir: Path | None = None
    metrics: TrainMetrics | None = None
    best_weights: Path | None = None
    last_weights: Path | None = None
    config_snapshot: dict[str, Any] | None = None
    
    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "success": self.success,
            "error": self.error,
            "save_dir": str(self.save_dir) if self.save_dir else None,
            "best_weights": str(self.best_weights) if self.best_weights else None,
            "last_weights": str(self.last_weights) if self.last_weights else None,
        }


def log_train_metrics(metrics: TrainMetrics, logger: Any = None) -> None:
    """
    记录训练指标
    
    Args:
        metrics: 训练指标
        logger: logger实例
    """
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("训练指标:")
    logger.info(f"  Epoch: {metrics.epoch}")
    logger.info(f"  Train Loss: {metrics.train_loss:.4f}")
    logger.info(f"  Val Loss: {metrics.val_loss:.4f}")
    logger.info(f"  mAP50: {metrics.mAP50:.4f}")
    logger.info(f"  mAP50-95: {metrics.mAP50_95:.4f}")
    logger.info(f"  Precision: {metrics.precision:.4f}")
    logger.info(f"  Recall: {metrics.recall:.4f}")
    logger.info("=" * 60)
