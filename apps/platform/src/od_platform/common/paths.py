"""
路径管理模块 - ODPlatform 路径真相来源（SSoT）

负责：
1. 通过 marker file 定位项目根目录
2. 定义所有路径常量
3. 提供目录初始化/重置列表
4. 受保护目录检查

设计原则：
- 代码从任意位置向上查找，遇到 .odp-workspace 即为根
- 不硬编码层级数，避免重构时路径错位
- 路径常量集中管理，作为全局 SSoT
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Set

# ============================================================
# Marker File 配置
# ============================================================

WORKSPACE_MARKER = ".odp-workspace"
"""项目根标记文件名"""


def _find_root(start: Path | None = None) -> Path:
    """
    从 start 位置向上查找项目根目录
    
    查找逻辑：
    1. 从 start 目录开始（默认为当前文件所在目录）
    2. 逐级向上查找
    3. 遇到包含 WORKSPACE_MARKER 的目录即为根
    4. 如果到达文件系统根仍未找到，返回 start 所在的驱动器根
    
    Args:
        start: 起始查找路径，默认为当前文件所在目录
        
    Returns:
        项目根目录的 Path 对象
    """
    if start is None:
        # 从当前文件所在目录开始查找
        start = Path(__file__).resolve().parent
        
    current = start
    
    # 向上查找 marker file
    while True:
        if (current / WORKSPACE_MARKER).exists():
            return current
            
        # 获取父目录
        parent = current.parent
        
        # 如果已经到达文件系统根（parent == current）
        if parent == current:
            # Windows: 返回驱动器根
            # Unix: 返回 /
            return current
            
        current = parent


def _find_app_dir(root: Path) -> Path:
    """
    定位 platform 应用目录
    
    Args:
        root: 项目根目录
        
    Returns:
        platform 应用目录的 Path 对象
    """
    return root / "apps" / "platform"


# ============================================================
# 路径常量 - SSoT
# ============================================================

ROOT_DIR: Path = _find_root()
"""项目根目录"""

APP_DIR: Path = _find_app_dir(ROOT_DIR)
"""platform 应用目录"""

# 源代码目录
SRC_DIR: Path = APP_DIR / "src"
"""源代码目录"""

OD_PLATFORM_DIR: Path = SRC_DIR / "od_platform"
"""od_platform 包目录"""

# 数据目录
DATA_DIR: Path = ROOT_DIR / "data"
"""数据根目录"""

DATA_RAW_DIR: Path = DATA_DIR / "raw"
"""原始数据目录（只读）"""

DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
"""处理后的数据目录（派生）"""

# 模型目录
MODELS_DIR: Path = ROOT_DIR / "models"
"""模型根目录"""

MODELS_PRETRAINED_DIR: Path = MODELS_DIR / "pretrained"
"""预训练权重目录"""

MODELS_TRAINED_DIR: Path = MODELS_DIR / "trained"
"""训练产出权重目录"""

# 运行记录目录
RUNS_DIR: Path = ROOT_DIR / "runs"
"""训练运行记录目录"""

# 配置目录
CONFIGS_DIR: Path = ROOT_DIR / "configs"
"""运行配置目录"""

# 文档目录
DOCS_DIR: Path = ROOT_DIR / "docs"
"""项目文档目录"""

# 脚本目录
SCRIPTS_DIR: Path = ROOT_DIR / "scripts"
"""开发期脚本目录"""

# 测试目录
TESTS_DIR: Path = ROOT_DIR / "tests"
"""跨端测试目录"""

# 日志目录
LOGGING_DIR: Path = ROOT_DIR / "logging"
"""日志目录"""

# ============================================================
# 受保护目录 - 不允许 reset 删除
# ============================================================

PROTECTED_DIRS: Set[Path] = {
    ROOT_DIR,
    DATA_DIR,
    DATA_RAW_DIR,
    MODELS_DIR,
    MODELS_PRETRAINED_DIR,
    DOCS_DIR,
    SCRIPTS_DIR,
    CONFIGS_DIR,
    SRC_DIR,
    OD_PLATFORM_DIR,
}
"""受保护的目录集合，reset 操作不会删除这些目录"""


def is_protected(path: Path) -> bool:
    """
    检查路径是否受保护
    
    Args:
        path: 要检查的路径
        
    Returns:
        True 如果路径受保护，否则 False
    """
    try:
        resolved = path.resolve()
        # 检查是否是受保护目录本身或其直接子目录
        for protected in PROTECTED_DIRS:
            protected_resolved = protected.resolve()
            # 只保护受保护目录本身，不保护其子目录
            if resolved == protected_resolved:
                return True
        return False
    except Exception:
        return False


# ============================================================
# 目录初始化/重置列表
# ============================================================

def get_dirs_to_initialize() -> List[Path]:
    """
    获取需要初始化的目录列表
    
    Returns:
        需要创建的目录列表
    """
    return [
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_PRETRAINED_DIR,
        MODELS_TRAINED_DIR,
        RUNS_DIR,
        CONFIGS_DIR,
        LOGGING_DIR,
    ]


def get_dirs_to_reset() -> List[Path]:
    """
    获取可以重置的目录列表
    
    Returns:
        可以删除的目录列表（不包含受保护目录）
    """
    return [
        DATA_PROCESSED_DIR,
        MODELS_TRAINED_DIR,
        RUNS_DIR,
        LOGGING_DIR,
    ]


# ============================================================
# 数据集相关路径
# ============================================================

def dataset_raw_dir(dataset_name: str) -> Path:
    """
    获取原始数据集目录
    
    Args:
        dataset_name: 数据集名称
        
    Returns:
        原始数据集目录路径
    """
    return DATA_RAW_DIR / dataset_name


def dataset_processed_dir(dataset_name: str) -> Path:
    """
    获取处理后数据集目录
    
    Args:
        dataset_name: 数据集名称
        
    Returns:
        处理后数据集目录路径
    """
    return DATA_PROCESSED_DIR / dataset_name


def dataset_yaml_path(dataset_name: str) -> Path:
    """
    获取数据集 YAML 配置文件路径
    
    Args:
        dataset_name: 数据集名称
        
    Returns:
        dataset.yaml 文件路径
    """
    return dataset_processed_dir(dataset_name) / "dataset.yaml"


# ============================================================
# 训练运行相关路径
# ============================================================

def training_run_dir(run_name: str) -> Path:
    """
    获取训练运行目录
    
    Args:
        run_name: 运行名称
        
    Returns:
        训练运行目录路径
    """
    return RUNS_DIR / "training" / run_name


def validation_run_dir(run_name: str) -> Path:
    """
    获取验证运行目录
    
    Args:
        run_name: 运行名称
        
    Returns:
        验证运行目录路径
    """
    return RUNS_DIR / "validation" / run_name


# ============================================================
# 模型相关路径
# ============================================================

def model_pretrained_path(model_name: str) -> Path:
    """
    获取预训练模型路径
    
    Args:
        model_name: 模型名称
        
    Returns:
        预训练模型文件路径
    """
    return MODELS_PRETRAINED_DIR / model_name


def model_trained_path(model_name: str) -> Path:
    """
    获取已训练模型路径
    
    Args:
        model_name: 模型名称
        
    Returns:
        已训练模型文件路径
    """
    return MODELS_TRAINED_DIR / model_name


# ============================================================
# 工具函数
# ============================================================

def ensure_dirs() -> None:
    """
    确保所有必要的目录存在
    
    如果目录不存在则创建，已存在则忽略。
    """
    for dir_path in get_dirs_to_initialize():
        dir_path.mkdir(parents=True, exist_ok=True)


def print_paths() -> None:
    """打印所有路径常量（调试用）"""
    print(f"ROOT_DIR:           {ROOT_DIR}")
    print(f"APP_DIR:            {APP_DIR}")
    print(f"SRC_DIR:            {SRC_DIR}")
    print(f"DATA_DIR:           {DATA_DIR}")
    print(f"DATA_RAW_DIR:       {DATA_RAW_DIR}")
    print(f"DATA_PROCESSED_DIR: {DATA_PROCESSED_DIR}")
    print(f"MODELS_DIR:         {MODELS_DIR}")
    print(f"MODELS_PRETRAINED:  {MODELS_PRETRAINED_DIR}")
    print(f"MODELS_TRAINED:     {MODELS_TRAINED_DIR}")
    print(f"RUNS_DIR:           {RUNS_DIR}")
    print(f"CONFIGS_DIR:        {CONFIGS_DIR}")
    print(f"DOCS_DIR:           {DOCS_DIR}")
    print(f"LOGGING_DIR:        {LOGGING_DIR}")
