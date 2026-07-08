"""
学术绘图风格

提供matplotlib学术发表风格配置。
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def apply_academic_style(
    *,
    use_matplotx: bool = True,
    matplotx_style: str = "pitaya_smoothie_light",
) -> None:
    """
    应用matplotlib学术发表风格
    
    Args:
        use_matplotx: 是否使用matplotx样式
        matplotx_style: matplotx样式名称
    """
    try:
        import matplotlib.pyplot as plt
        
        # 基础样式
        plt.rcParams.update({
            "figure.figsize": (10, 6),
            "figure.dpi": 150,
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "lines.linewidth": 2,
            "lines.markersize": 8,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        })
        
        # 尝试使用matplotx样式
        if use_matplotx:
            try:
                import matplotx
                plt.style.use(matplotx_style)
                logger.debug(f"已应用matplotx样式: {matplotx_style}")
            except ImportError:
                logger.debug("matplotx未安装，跳过样式应用")
            except Exception as e:
                logger.debug(f"matplotx样式应用失败: {e}")
        
        logger.debug("已应用学术绘图风格")
        
    except ImportError:
        logger.debug("matplotlib未安装，跳过样式配置")
    except Exception as e:
        logger.debug(f"样式配置失败: {e}")


def get_academic_style() -> dict[str, Any]:
    """
    获取学术样式配置字典
    
    Returns:
        样式配置字典
    """
    return {
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "lines.linewidth": 2,
        "lines.markersize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
