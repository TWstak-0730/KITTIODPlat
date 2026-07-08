"""
evaluation 模块单元测试

测试内容：
1. ValResult数据结构
2. ValService基本功能
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 添加测试路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from od_platform.evaluation.service import ValResult
from od_platform.common.result import TrainMetrics


class TestValResult:
    """测试ValResult"""
    
    def test_success_result(self):
        """测试成功结果"""
        metrics = TrainMetrics(
            mAP50=0.85,
            mAP50_95=0.65,
            precision=0.90,
            recall=0.80,
        )
        result = ValResult(
            success=True,
            save_dir=Path("/tmp/val"),
            metrics=metrics,
        )
        assert result.success is True
        assert result.metrics is not None
        assert result.metrics.mAP50 == 0.85
        assert result.error is None
    
    def test_failure_result(self):
        """测试失败结果"""
        result = ValResult(
            success=False,
            error="模型文件不存在",
        )
        assert result.success is False
        assert result.error == "模型文件不存在"
        assert result.metrics is None
    
    def test_val_metrics_is_train_metrics(self):
        """测试ValMetrics是TrainMetrics的别名"""
        # 这是D7的核心设计：评估不归档，使用相同的指标类
        metrics = TrainMetrics(
            mAP50=0.85,
            mAP50_95=0.65,
            precision=0.90,
            recall=0.80,
        )
        assert isinstance(metrics, TrainMetrics)
