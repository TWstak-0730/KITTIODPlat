"""
训练曲线图生成

从YOLO results.csv生成出版风格训练过程图。
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TrainingPlotResult:
    """训练曲线图结果"""
    csv_path: Path
    output_path: Optional[Path] = None
    epochs: int = 0
    plot_generated: bool = False


def plot_training_results(
    results_csv: Path,
    output_dir: Optional[Path] = None,
    output_format: str = "png",
) -> TrainingPlotResult:
    """
    从训练结果CSV生成曲线图
    
    Args:
        results_csv: results.csv路径
        output_dir: 输出目录
        output_format: 输出格式（png/pdf）
        
    Returns:
        训练曲线图结果
    """
    if not results_csv.exists():
        raise FileNotFoundError(f"结果文件不存在: {results_csv}")
    
    # 读取CSV
    rows = []
    with open(results_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    
    result = TrainingPlotResult(
        csv_path=results_csv,
        epochs=len(rows),
    )
    
    if not rows:
        logger.warning("结果文件为空")
        return result
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")
        
        # 准备数据
        epochs = list(range(1, len(rows) + 1))
        
        # 提取指标
        train_loss = [float(row.get("train/box_loss", 0)) + 
                      float(row.get("train/cls_loss", 0)) + 
                      float(row.get("train/dfl_loss", 0)) for row in rows]
        
        val_loss = [float(row.get("val/box_loss", 0)) + 
                    float(row.get("val/cls_loss", 0)) + 
                    float(row.get("val/dfl_loss", 0)) for row in rows]
        
        map50 = [float(row.get("metrics/mAP50(B)", 0)) for row in rows]
        map50_95 = [float(row.get("metrics/mAP50-95(B)", 0)) for row in rows]
        precision = [float(row.get("metrics/precision(B)", 0)) for row in rows]
        recall = [float(row.get("metrics/recall(B)", 0)) for row in rows]
        
        # 创建图表
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("Training Results", fontsize=16)
        
        # Train Loss
        axes[0, 0].plot(epochs, train_loss, "b-", label="Train")
        axes[0, 0].set_title("Train Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Val Loss
        axes[0, 1].plot(epochs, val_loss, "r-", label="Val")
        axes[0, 1].set_title("Val Loss")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Loss")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # mAP50
        axes[0, 2].plot(epochs, map50, "g-", label="mAP50")
        axes[0, 2].set_title("mAP50")
        axes[0, 2].set_xlabel("Epoch")
        axes[0, 2].set_ylabel("mAP")
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # mAP50-95
        axes[1, 0].plot(epochs, map50_95, "m-", label="mAP50-95")
        axes[1, 0].set_title("mAP50-95")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("mAP")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Precision
        axes[1, 1].plot(epochs, precision, "c-", label="Precision")
        axes[1, 1].set_title("Precision")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Precision")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Recall
        axes[1, 2].plot(epochs, recall, "y-", label="Recall")
        axes[1, 2].set_title("Recall")
        axes[1, 2].set_xlabel("Epoch")
        axes[1, 2].set_ylabel("Recall")
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图表
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"training_curve.{output_format}"
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            result.output_path = output_path
            result.plot_generated = True
            logger.info(f"训练曲线图已保存: {output_path}")
        
        plt.close()
        
    except ImportError:
        logger.warning("matplotlib未安装，跳过曲线图生成")
    except Exception as e:
        logger.error(f"生成曲线图失败: {e}")
    
    return result
