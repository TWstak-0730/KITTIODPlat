"""
训练曲线图生成

从YOLO results.csv生成出版风格训练过程图。
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# 学术风格配置
TRAINING_PLOT_RCPARAMS = {
    "figure.figsize": (15, 10),
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

# 色盲友好颜色方案
COLOR_PALETTE = [
    "#0072B2",  # 蓝色
    "#D55E00",  # 橙色
    "#009E73",  # 绿色
    "#CC79A7",  # 粉色
    "#F0E442",  # 黄色
    "#56B4E9",  # 天蓝
    "#E69F00",  # 深橙
    "#000000",  # 黑色
]

# 必要的CSV列
REQUIRED_COLUMNS = [
    "epoch",
    "train/box_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "val/box_loss",
    "val/cls_loss",
    "val/dfl_loss",
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
]


@dataclass
class TrainingPlotResult:
    """训练曲线图结果"""
    csv_path: Path
    output_paths: Dict[str, Path] | None = None
    steady_epoch_seconds: float = 0.0
    epoch_count: int = 0


def read_training_results_csv(csv_path: Path) -> List[Dict[str, Any]]:
    """读取训练结果CSV文件"""
    if not csv_path.exists():
        raise FileNotFoundError(f"结果文件不存在: {csv_path}")
    
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # 清洗列名空格
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            # 清洗值中的空格
            cleaned = {k.strip(): v.strip() if isinstance(v, str) else v 
                      for k, v in row.items()}
            rows.append(cleaned)
    
    return rows


def _safe_float(value: str) -> float:
    """安全转换为浮点数"""
    try:
        result = float(value)
        if result != result:  # NaN check
            return 0.0
        return result
    except (ValueError, TypeError):
        return 0.0


def plot_training_results(
    results_csv: Path,
    output_dir: Optional[Path] = None,
    output_format: str = "png",
    use_latex: bool = False,
) -> TrainingPlotResult:
    """
    从训练结果CSV生成曲线图
    
    Args:
        results_csv: results.csv路径
        output_dir: 输出目录
        output_format: 输出格式（png/pdf）
        use_latex: 是否使用LaTeX渲染
        
    Returns:
        训练曲线图结果
    """
    if not results_csv.exists():
        raise FileNotFoundError(f"结果文件不存在: {results_csv}")
    
    # 读取CSV
    rows = read_training_results_csv(results_csv)
    
    result = TrainingPlotResult(
        csv_path=results_csv,
        epoch_count=len(rows),
    )
    
    if not rows:
        logger.warning("结果文件为空")
        return result
    
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        
        # 应用学术风格
        plt.rcParams.update(TRAINING_PLOT_RCPARAMS)
        
        # 准备数据
        epochs = [_safe_float(row.get("epoch", i)) for i, row in enumerate(rows)]
        
        # 分项损失
        train_box_loss = [_safe_float(row.get("train/box_loss", 0)) for row in rows]
        train_cls_loss = [_safe_float(row.get("train/cls_loss", 0)) for row in rows]
        train_dfl_loss = [_safe_float(row.get("train/dfl_loss", 0)) for row in rows]
        
        val_box_loss = [_safe_float(row.get("val/box_loss", 0)) for row in rows]
        val_cls_loss = [_safe_float(row.get("val/cls_loss", 0)) for row in rows]
        val_dfl_loss = [_safe_float(row.get("val/dfl_loss", 0)) for row in rows]
        
        # 总损失
        train_total_loss = [b + c + d for b, c, d in zip(train_box_loss, train_cls_loss, train_dfl_loss)]
        val_total_loss = [b + c + d for b, c, d in zip(val_box_loss, val_cls_loss, val_dfl_loss)]
        
        # 指标
        precision = [_safe_float(row.get("metrics/precision(B)", 0)) for row in rows]
        recall = [_safe_float(row.get("metrics/recall(B)", 0)) for row in rows]
        map50 = [_safe_float(row.get("metrics/mAP50(B)", 0)) for row in rows]
        map50_95 = [_safe_float(row.get("metrics/mAP50-95(B)", 0)) for row in rows]
        
        # 学习率
        lr = [_safe_float(row.get("lr/pg0", 0)) for row in rows]
        
        # 每轮耗时
        epoch_time = [_safe_float(row.get("time", 0)) for row in rows]
        
        # 计算稳定阶段耗时中位数
        if len(epoch_time) > 5:
            sorted_time = sorted(epoch_time[5:])  # 跳过前5个epoch（warmup）
            steady_epoch_seconds = sorted_time[len(sorted_time) // 2]
        else:
            steady_epoch_seconds = 0.0
        result.steady_epoch_seconds = steady_epoch_seconds
        
        # 创建图表
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("Training Results", fontsize=16, fontweight="bold")
        
        # 1. 分项损失
        ax = axes[0, 0]
        ax.plot(epochs, train_box_loss, color=COLOR_PALETTE[0], label="box", linestyle="-")
        ax.plot(epochs, train_cls_loss, color=COLOR_PALETTE[1], label="cls", linestyle="-")
        ax.plot(epochs, train_dfl_loss, color=COLOR_PALETTE[2], label="dfl", linestyle="-")
        ax.plot(epochs, val_box_loss, color=COLOR_PALETTE[0], label="val/box", linestyle="--")
        ax.plot(epochs, val_cls_loss, color=COLOR_PALETTE[1], label="val/cls", linestyle="--")
        ax.plot(epochs, val_dfl_loss, color=COLOR_PALETTE[2], label="val/dfl", linestyle="--")
        ax.set_title("Loss Components")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # 2. 总损失
        ax = axes[0, 1]
        ax.plot(epochs, train_total_loss, color=COLOR_PALETTE[0], label="Train")
        ax.plot(epochs, val_total_loss, color=COLOR_PALETTE[1], label="Val")
        
        # 标注最小值
        min_val_loss = min(val_total_loss)
        min_idx = val_total_loss.index(min_val_loss)
        ax.annotate(f"min: {min_val_loss:.4f}",
                    xy=(epochs[min_idx], min_val_loss),
                    xytext=(epochs[min_idx] + 1, min_val_loss + 0.1),
                    arrowprops=dict(arrowstyle="->", color="red"),
                    fontsize=9, color="red")
        
        ax.set_title("Total Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Precision/Recall
        ax = axes[0, 2]
        ax.plot(epochs, precision, color=COLOR_PALETTE[0], label="Precision")
        ax.plot(epochs, recall, color=COLOR_PALETTE[1], label="Recall")
        ax.set_title("Precision / Recall")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. mAP
        ax = axes[1, 0]
        ax.plot(epochs, map50, color=COLOR_PALETTE[0], label="mAP50")
        ax.plot(epochs, map50_95, color=COLOR_PALETTE[1], label="mAP50-95")
        
        # 标注峰值
        max_map = max(map50_95)
        max_idx = map50_95.index(max_map)
        ax.annotate(f"max: {max_map:.4f}",
                    xy=(epochs[max_idx], max_map),
                    xytext=(epochs[max_idx] - 2, max_map - 0.05),
                    arrowprops=dict(arrowstyle="->", color="green"),
                    fontsize=9, color="green")
        
        ax.set_title("mAP")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("mAP")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 5. 学习率
        ax = axes[1, 1]
        ax.plot(epochs, lr, color=COLOR_PALETTE[2])
        ax.set_title("Learning Rate")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("LR")
        ax.grid(True, alpha=0.3)
        
        # 6. 每轮耗时
        ax = axes[1, 2]
        ax.plot(epochs, epoch_time, color=COLOR_PALETTE[3])
        if steady_epoch_seconds > 0:
            ax.axhline(y=steady_epoch_seconds, color="gray", linestyle="--", alpha=0.5)
            ax.text(epochs[-1], steady_epoch_seconds, f"median: {steady_epoch_seconds:.1f}s",
                    fontsize=9, color="gray", ha="right")
        ax.set_title("Epoch Time")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Time (s)")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图表
        output_paths = {}
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # PNG
            png_path = output_dir / "training_curve.png"
            plt.savefig(png_path, dpi=150, bbox_inches="tight")
            output_paths["png"] = png_path
            
            # PDF（可选）
            if output_format == "pdf":
                pdf_path = output_dir / "training_curve.pdf"
                plt.savefig(pdf_path, bbox_inches="tight")
                output_paths["pdf"] = pdf_path
            
            result.output_paths = output_paths
            logger.info(f"训练曲线图已保存: {list(output_paths.values())}")
        
        plt.close()
        
    except ImportError:
        logger.warning("matplotlib未安装，跳过曲线图生成")
    except Exception as e:
        logger.error(f"生成曲线图失败: {e}")
    
    return result
