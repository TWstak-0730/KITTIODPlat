"""
paths 模块单元测试

测试内容：
1. ROOT_DIR 定位
2. 路径常量正确性
3. 受保护目录检查
4. 目录初始化/重置列表
5. 数据集相关路径
6. 训练运行相关路径
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest

# 添加测试路径
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from od_platform.common.paths import (
    ROOT_DIR,
    APP_DIR,
    SRC_DIR,
    DATA_DIR,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    MODELS_PRETRAINED_DIR,
    MODELS_TRAINED_DIR,
    RUNS_DIR,
    CONFIGS_DIR,
    LOGGING_DIR,
    PROTECTED_DIRS,
    is_protected,
    get_dirs_to_initialize,
    get_dirs_to_reset,
    dataset_raw_dir,
    dataset_processed_dir,
    dataset_yaml_path,
    training_run_dir,
    validation_run_dir,
    model_pretrained_path,
    model_trained_path,
    ensure_dirs,
)


class TestROOT_DIR:
    """测试 ROOT_DIR 定位"""
    
    def test_root_dir_exists(self):
        """测试 ROOT_DIR 存在"""
        assert ROOT_DIR.exists()
    
    def test_root_dir_is_directory(self):
        """测试 ROOT_DIR 是目录"""
        assert ROOT_DIR.is_dir()
    
    def test_workspace_marker_exists(self):
        """测试 .odp-workspace 标记文件存在"""
        marker_path = ROOT_DIR / ".odp-workspace"
        assert marker_path.exists()
    
    def test_root_dir_contains_apps(self):
        """测试 ROOT_DIR 包含 apps 目录"""
        apps_dir = ROOT_DIR / "apps"
        assert apps_dir.exists()


class TestPathConstants:
    """测试路径常量"""
    
    def test_app_dir(self):
        """测试 APP_DIR 路径"""
        assert APP_DIR == ROOT_DIR / "apps" / "platform"
    
    def test_src_dir(self):
        """测试 SRC_DIR 路径"""
        assert SRC_DIR == APP_DIR / "src"
    
    def test_data_dir(self):
        """测试 DATA_DIR 路径"""
        assert DATA_DIR == ROOT_DIR / "data"
    
    def test_data_raw_dir(self):
        """测试 DATA_RAW_DIR 路径"""
        assert DATA_RAW_DIR == DATA_DIR / "raw"
    
    def test_data_processed_dir(self):
        """测试 DATA_PROCESSED_DIR 路径"""
        assert DATA_PROCESSED_DIR == DATA_DIR / "processed"
    
    def test_models_dir(self):
        """测试 MODELS_DIR 路径"""
        assert MODELS_DIR == ROOT_DIR / "models"
    
    def test_models_pretrained_dir(self):
        """测试 MODELS_PRETRAINED_DIR 路径"""
        assert MODELS_PRETRAINED_DIR == MODELS_DIR / "pretrained"
    
    def test_models_trained_dir(self):
        """测试 MODELS_TRAINED_DIR 路径"""
        assert MODELS_TRAINED_DIR == MODELS_DIR / "trained"
    
    def test_runs_dir(self):
        """测试 RUNS_DIR 路径"""
        assert RUNS_DIR == ROOT_DIR / "runs"
    
    def test_configs_dir(self):
        """测试 CONFIGS_DIR 路径"""
        assert CONFIGS_DIR == ROOT_DIR / "configs"
    
    def test_logging_dir(self):
        """测试 LOGGING_DIR 路径"""
        assert LOGGING_DIR == ROOT_DIR / "logging"


class TestProtectedDirs:
    """测试受保护目录"""
    
    def test_protected_dirs_is_set(self):
        """测试 PROTECTED_DIRS 是集合"""
        assert isinstance(PROTECTED_DIRS, set)
    
    def test_root_dir_is_protected(self):
        """测试 ROOT_DIR 受保护"""
        assert is_protected(ROOT_DIR)
    
    def test_data_dir_is_protected(self):
        """测试 DATA_DIR 受保护"""
        assert is_protected(DATA_DIR)
    
    def test_data_raw_dir_is_protected(self):
        """测试 DATA_RAW_DIR 受保护"""
        assert is_protected(DATA_RAW_DIR)
    
    def test_models_dir_is_protected(self):
        """测试 MODELS_DIR 受保护"""
        assert is_protected(MODELS_DIR)
    
    def test_models_pretrained_dir_is_protected(self):
        """测试 MODELS_PRETRAINED_DIR 受保护"""
        assert is_protected(MODELS_PRETRAINED_DIR)
    
    def test_docs_dir_is_protected(self):
        """测试 DOCS_DIR 受保护"""
        docs_dir = ROOT_DIR / "docs"
        assert is_protected(docs_dir)
    
    def test_non_protected_dir(self):
        """测试非受保护目录"""
        non_protected = ROOT_DIR / "some_random_dir"
        assert not is_protected(non_protected)


class TestDirLists:
    """测试目录列表"""
    
    def test_get_dirs_to_initialize(self):
        """测试 get_dirs_to_initialize"""
        dirs = get_dirs_to_initialize()
        assert isinstance(dirs, list)
        assert len(dirs) > 0
        assert DATA_RAW_DIR in dirs
        assert DATA_PROCESSED_DIR in dirs
        assert MODELS_PRETRAINED_DIR in dirs
        assert MODELS_TRAINED_DIR in dirs
        assert RUNS_DIR in dirs
        assert CONFIGS_DIR in dirs
    
    def test_get_dirs_to_reset(self):
        """测试 get_dirs_to_reset"""
        dirs = get_dirs_to_reset()
        assert isinstance(dirs, list)
        assert len(dirs) > 0
        assert DATA_PROCESSED_DIR in dirs
        assert MODELS_TRAINED_DIR in dirs
        assert RUNS_DIR in dirs
        assert LOGGING_DIR in dirs
    
    def test_dirs_to_reset_not_protected(self):
        """测试 dirs_to_reset 不包含受保护目录"""
        dirs_to_reset = get_dirs_to_reset()
        for dir_path in dirs_to_reset:
            assert not is_protected(dir_path), f"{dir_path} should not be protected"


class TestDatasetPaths:
    """测试数据集相关路径"""
    
    def test_dataset_raw_dir(self):
        """测试 dataset_raw_dir"""
        result = dataset_raw_dir("my_dataset")
        assert result == DATA_RAW_DIR / "my_dataset"
    
    def test_dataset_processed_dir(self):
        """测试 dataset_processed_dir"""
        result = dataset_processed_dir("my_dataset")
        assert result == DATA_PROCESSED_DIR / "my_dataset"
    
    def test_dataset_yaml_path(self):
        """测试 dataset_yaml_path"""
        result = dataset_yaml_path("my_dataset")
        assert result == DATA_PROCESSED_DIR / "my_dataset" / "dataset.yaml"


class TestTrainingPaths:
    """测试训练运行相关路径"""
    
    def test_training_run_dir(self):
        """测试 training_run_dir"""
        result = training_run_dir("train-001")
        assert result == RUNS_DIR / "training" / "train-001"
    
    def test_validation_run_dir(self):
        """测试 validation_run_dir"""
        result = validation_run_dir("val-001")
        assert result == RUNS_DIR / "validation" / "val-001"


class TestModelPaths:
    """测试模型相关路径"""
    
    def test_model_pretrained_path(self):
        """测试 model_pretrained_path"""
        result = model_pretrained_path("yolo11n.pt")
        assert result == MODELS_PRETRAINED_DIR / "yolo11n.pt"
    
    def test_model_trained_path(self):
        """测试 model_trained_path"""
        result = model_trained_path("best.pt")
        assert result == MODELS_TRAINED_DIR / "best.pt"


class TestEnsureDirs:
    """测试 ensure_dirs"""
    
    def test_ensure_dirs_creates_directories(self, tmp_path):
        """测试 ensure_dirs 创建目录"""
        # 这个测试验证函数不会抛出异常
        # 实际目录创建在真实环境中测试
        try:
            ensure_dirs()
        except Exception as e:
            pytest.fail(f"ensure_dirs raised {e}")
