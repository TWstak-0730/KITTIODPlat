"""
training 模块单元测试

测试内容：
1. TrainRunResult数据结构
2. _next_train_run_name函数
3. archive_checkpoints函数
4. plot_training_results函数
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 添加测试路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from od_platform.training.service import TrainRunResult, TrainRunContext, _next_train_run_name
from od_platform.training.archive import archive_checkpoints, _sha256_file
from od_platform.common.result import TrainMetrics


class TestTrainRunResult:
    """测试TrainRunResult"""
    
    def test_success_result(self):
        """测试成功结果"""
        metrics = TrainMetrics(
            mAP50=0.85,
            mAP50_95=0.65,
            precision=0.90,
            recall=0.80,
        )
        result = TrainRunResult(
            success=True,
            metrics=metrics,
            train_time=120.5,
        )
        assert result.success is True
        assert result.metrics is not None
        assert result.metrics.mAP50 == 0.85
        assert result.train_time == 120.5
        assert result.error is None
    
    def test_failure_result(self):
        """测试失败结果"""
        result = TrainRunResult(
            success=False,
            error="训练失败",
        )
        assert result.success is False
        assert result.error == "训练失败"
        assert result.metrics is None
    
    def test_dry_run_result(self):
        """测试dry-run结果"""
        result = TrainRunResult(
            success=True,
        )
        assert result.success is True


class TestTrainRunContext:
    """测试TrainRunContext"""
    
    def test_context_creation(self):
        """测试上下文创建"""
        context = TrainRunContext(
            run_name="train-1",
            timestamp="20260708-120000",
            model_slug="yolo11n",
            task="detect",
            project_dir=Path("/tmp/runs/training"),
            run_dir=Path("/tmp/runs/training/train-1"),
        )
        assert context.run_name == "train-1"
        assert context.task == "detect"
        assert context.log_file is None


class TestNextTrainRunName:
    """测试_next_train_run_name函数"""
    
    def test_first_run(self, tmp_path):
        """测试第一次运行"""
        # 临时修改RUNS_DIR
        import od_platform.common.paths as paths
        original_runs = paths.RUNS_DIR
        paths.RUNS_DIR = tmp_path
        
        try:
            name = _next_train_run_name()
            assert name == "train-1"
        finally:
            paths.RUNS_DIR = original_runs
    
    def test_incremental_run(self, tmp_path):
        """测试递增编号"""
        # 创建已有目录（注意：_next_train_run_name使用RUNS_DIR/training）
        training_dir = tmp_path / "training"
        (training_dir / "train-1").mkdir(parents=True)
        (training_dir / "train-2").mkdir(parents=True)
        
        # 临时修改RUNS_DIR
        import od_platform.common.paths as paths
        original_runs = paths.RUNS_DIR
        paths.RUNS_DIR = tmp_path
        
        try:
            # 需要重新导入以获取新的RUNS_DIR值
            import importlib
            import od_platform.training.service as service_module
            importlib.reload(service_module)
            
            name = service_module._next_train_run_name()
            assert name == "train-3"
        finally:
            paths.RUNS_DIR = original_runs


class TestArchiveCheckpoints:
    """测试archive_checkpoints函数"""
    
    def test_archive_empty_dir(self, tmp_path):
        """测试归档空目录"""
        save_dir = tmp_path / "save"
        save_dir.mkdir()
        
        result = archive_checkpoints(save_dir, "train-1")
        
        assert result["best_weights"] is None
        assert result["last_weights"] is None
        assert result["manifest"] is not None
    
    def test_archive_with_weights(self, tmp_path):
        """测试归档有权重的目录"""
        save_dir = tmp_path / "save"
        weights_dir = save_dir / "weights"
        weights_dir.mkdir(parents=True)
        
        # 创建假权重文件
        best_pt = weights_dir / "best.pt"
        best_pt.write_bytes(b"fake weights content")
        
        last_pt = weights_dir / "last.pt"
        last_pt.write_bytes(b"fake weights content")
        
        # 临时修改TRAINED_MODELS_DIR
        import od_platform.common.paths as paths
        original_trained = paths.TRAINED_MODELS_DIR
        paths.TRAINED_MODELS_DIR = tmp_path / "trained"
        
        try:
            result = archive_checkpoints(save_dir, "train-1")
            
            assert result["best_weights"] is not None
            assert result["last_weights"] is not None
            assert result["manifest"] is not None
            assert result["best_weights"].exists()
            assert result["last_weights"].exists()
        finally:
            paths.TRAINED_MODELS_DIR = original_trained


class TestSha256File:
    """测试_sha256_file函数"""
    
    def test_sha256(self, tmp_path):
        """测试SHA256计算"""
        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world")
        
        hash_value = _sha256_file(test_file)
        
        # 验证SHA256格式
        assert len(hash_value) == 64
        assert all(c in "0123456789abcdef" for c in hash_value)
