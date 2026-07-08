"""
路径管理模块 - ODPlatform 路径真相来源（SSoT）

负责：
1. 通过 marker file 定位项目根目录
2. 定义所有路径常量
3. 提供目录初始化/重置列表
4. 受保护目录检查

设计原则：
- 代码从任意位置向上查找，遇到 .odp-workspace 即为根
- 找不到 marker 时抛出异常，而非静默回退
- 路径常量集中管理，作为全局 SSoT
- 受保护目录支持子路径和祖先判断
"""

from __future__ import annotations

from pathlib import Path

# ============================================================
# Marker File 配置
# ============================================================

WORKSPACE_MARKER: str = ".odp-workspace"
"""项目根标记文件名"""


def _find_workspace_root(
    start: Path,
    markers: tuple[str, ...] = (WORKSPACE_MARKER,),
) -> Path:
    """
    从 start 位置向上查找项目根目录
    
    Args:
        start: 起始查找路径
        markers: 标记文件名元组
        
    Returns:
        项目根目录的 Path 对象
        
    Raises:
        FileNotFoundError: 找不到 marker 文件时抛出
    """
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for parent in [current, *current.parents]:
        for marker in markers:
            if (parent / marker).exists():
                return parent
    raise FileNotFoundError(
        f"找不到workspace marker文件 ({markers})"
        f"请确认仓库根目录已存在 {WORKSPACE_MARKER} 文件"
    )


# ============================================================
# 路径常量 - SSoT
# ============================================================

ROOT_DIR: Path = _find_workspace_root(Path(__file__))
"""项目根目录"""

APP_DIR: Path = ROOT_DIR / "apps" / "platform"
"""platform 应用目录"""

# ---- 共享资产 ----
DATA_DIR: Path = ROOT_DIR / "data"
"""数据根目录"""

MODELS_DIR: Path = ROOT_DIR / "models"
"""模型根目录"""

RUNS_DIR: Path = ROOT_DIR / "runs"
"""运行记录根目录"""

RESOURCES_DIR: Path = ROOT_DIR / "resources"
"""资源文件目录"""

# D4 增量: 数据验证运行目录
VALIDATION_RUNS_DIR: Path = RUNS_DIR / "data_validation"
"""验证运行目录"""

# 模型子目录
PRETRAINED_MODELS_DIR: Path = MODELS_DIR / "pretrained"
"""预训练权重目录"""

TRAINED_MODELS_DIR: Path = MODELS_DIR / "trained"
"""训练产出权重目录"""

CHECKPOINTS_DIR: Path = MODELS_DIR / "checkpoints"
"""模型检查点目录"""

# 数据子目录
RAW_DATA_DIR: Path = DATA_DIR / "raw"
"""原始数据目录（只读）"""

PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
"""处理后的数据目录（派生）"""

TRAIN_DIR: Path = DATA_DIR / "train"
"""训练集目录"""

VAL_DIR: Path = DATA_DIR / "val"
"""验证集目录"""

TEST_DIR: Path = DATA_DIR / "test"
"""测试集目录"""

# ---- 端私有资产 ----
CONFIGS_DIR: Path = APP_DIR / "configs"
"""配置目录"""

DATASET_CONFIGS_DIR: Path = CONFIGS_DIR / "datasets"
"""数据集配置目录"""

# D5 增量: 运行配置目录
RUNTIME_CONFIGS_DIR: Path = CONFIGS_DIR / "runtime"
"""运行配置目录"""

INFER_PIPELINE_CONFIG_DIR: Path = RUNTIME_CONFIGS_DIR
"""推理管线配置目录"""

YAMLS_DIR: Path = CONFIGS_DIR / "yamls"
"""YAML配置目录"""

LOGGING_DIR: Path = APP_DIR / "logging"
"""日志目录"""

UNIT_TEST_DIR: Path = APP_DIR / "tests"
"""单元测试目录"""

# ---- 元工具日志 (D2.5) ----
META_LOGGING_DIR: Path = APP_DIR / "meta_logging"
"""元工具日志目录"""

# ---- 工程基础设施 ----
DOCS_DIR: Path = ROOT_DIR / "docs"
"""项目文档目录"""

SCRIPTS_DIR: Path = ROOT_DIR / "scripts"
"""开发期脚本目录"""

# ============================================================
# 受保护目录清单 (D2.5)
# ============================================================

PROTECTED_DIRS: tuple[Path, ...] = (
    ROOT_DIR,
    ROOT_DIR / ".git",
    ROOT_DIR / "apps",
    APP_DIR / "src",
    ROOT_DIR / "scripts",
    ROOT_DIR / "docs",
    ROOT_DIR / WORKSPACE_MARKER,
    RAW_DATA_DIR,
    PRETRAINED_MODELS_DIR,
    RESOURCES_DIR,
    CONFIGS_DIR,
    META_LOGGING_DIR,
)
"""受保护的目录元组，reset 操作不会删除这些目录"""


def is_protected(path: Path) -> bool:
    """
    检查路径是否受保护
    
    规则:
        1. 不在 ROOT_DIR 内 -> 受保护
        2. 等于 PROTECTED_DIRS 中任一条目 -> 受保护
        3. 是 PROTECTED_DIRS 中任一条目的子路径或祖先 -> 受保护
        
    ROOT_DIR 与 apps 只保护自身，避免误伤 apps/platform/logging 这类运行时目录。
    
    Args:
        path: 要检查的路径
        
    Returns:
        True 如果路径受保护，否则 False
        
    Raises:
        TypeError: path 不是 Path 实例时抛出
    """
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path instance")

    resolved_path = path.resolve(strict=False)
    resolved_root = ROOT_DIR.resolve(strict=False)
    
    try:
        if not resolved_path.is_relative_to(resolved_root):
            return True
    except ValueError:
        return True

    for protected in PROTECTED_DIRS:
        resolved_protected = protected.resolve(strict=False)
        if resolved_path == resolved_protected:
            return True
        # ROOT_DIR 和 apps 只保护自身，不保护子路径
        if resolved_protected in {
            resolved_root,
            (ROOT_DIR / "apps").resolve(strict=False),
        }:
            continue
        try:
            if resolved_path.is_relative_to(resolved_protected):
                return True
        except ValueError:
            pass
        try:
            if resolved_protected.is_relative_to(resolved_path):
                return True
        except ValueError:
            pass
    return False


# ============================================================
# 目录初始化/重置列表
# ============================================================

def get_dirs_to_initialize() -> list[Path]:
    """
    获取需要初始化的目录列表
    
    Returns:
        需要创建的目录列表
    """
    return [
        DATA_DIR,
        MODELS_DIR,
        RUNS_DIR,
        RESOURCES_DIR,
        PRETRAINED_MODELS_DIR,
        TRAINED_MODELS_DIR,
        CHECKPOINTS_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        CONFIGS_DIR,
        DATASET_CONFIGS_DIR,
        RUNTIME_CONFIGS_DIR,
        YAMLS_DIR,
        LOGGING_DIR,
        META_LOGGING_DIR,
        UNIT_TEST_DIR,
        DOCS_DIR,
        SCRIPTS_DIR,
    ]


def get_dirs_to_reset() -> list[Path]:
    """
    获取可以重置的目录列表
    
    Returns:
        可以删除的目录列表（不包含受保护目录）
    """
    return [
        RUNS_DIR,
        CHECKPOINTS_DIR,
        LOGGING_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
    ]


# ============================================================
# 数据集相关路径
# ============================================================

def _normalize_dataset_name(dataset_name: str) -> str:
    """
    校验并规范化数据集名称
    
    Args:
        dataset_name: 数据集名称
        
    Returns:
        规范化后的名称
        
    Raises:
        ValueError: 名称为空、是绝对路径、或包含多层路径时抛出
    """
    clean_name = dataset_name.strip()
    if not clean_name:
        raise ValueError("dataset_name 不能为空")

    path = Path(clean_name)
    if path.is_absolute() or len(path.parts) != 1 or path.name != clean_name:
        raise ValueError(f"dataset_name 必须是单层数据集名称: {dataset_name!r}")
    return clean_name


def dataset_processed_dir(dataset_name: str) -> Path:
    """
    获取处理后数据集目录
    
    Args:
        dataset_name: 数据集名称
        
    Returns:
        处理后数据集目录路径
    """
    return PROCESSED_DATA_DIR / _normalize_dataset_name(dataset_name)


def dataset_yaml_path(dataset_name: str) -> Path:
    """
    获取数据集 YAML 配置文件路径
    
    Args:
        dataset_name: 数据集名称
        
    Returns:
        数据集配置文件路径
    """
    name = _normalize_dataset_name(dataset_name)
    return DATASET_CONFIGS_DIR / f"{name}.yaml"


# ============================================================
# 运行配置相关路径 (D5)
# ============================================================

def runtime_config_path(name: str) -> Path:
    """
    获取运行配置文件路径
    
    Args:
        name: 配置名，如 "train" / "val" / "infer"；可省略 .yaml 后缀
        
    Returns:
        配置文件路径
        
    Raises:
        ValueError: 名称为空或不是单层名称时抛出
    """
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("name 不能为空")
    path = Path(clean_name)
    if path.is_absolute() or len(path.parts) != 1 or path.name != clean_name:
        raise ValueError(f"name 必须是单层配置名: {name!r}")
    suffix = path.suffix.lower()
    stem = path.stem if suffix in {".yaml", ".yml"} else clean_name
    return RUNTIME_CONFIGS_DIR / f"{stem}.yaml"


def pipeline_config_path(name: str = "infer_pipeline") -> Path:
    """
    获取推理管线配置文件路径
    
    Args:
        name: 配置名，如 "infer_pipeline"；可省略 .yaml 后缀
        
    Returns:
        配置文件路径
        
    Raises:
        ValueError: 名称为空或不是单层名称时抛出
    """
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("name 不能为空")
    path = Path(clean_name)
    if path.is_absolute() or len(path.parts) != 1 or path.name != clean_name:
        raise ValueError(f"name 必须是单层配置名: {name!r}")
    suffix = path.suffix.lower()
    stem = path.stem if suffix in {".yaml", ".yml"} else clean_name
    return INFER_PIPELINE_CONFIG_DIR / f"{stem}.yaml"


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


def validation_run_dir(run_id: str) -> Path:
    """
    获取验证运行目录
    
    Args:
        run_id: 运行ID
        
    Returns:
        验证运行目录路径
    """
    clean_run_id = run_id.strip()
    if not clean_run_id:
        raise ValueError("run_id 不能为空")
    return VALIDATION_RUNS_DIR / clean_run_id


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
    return PRETRAINED_MODELS_DIR / model_name


def model_trained_path(model_name: str) -> Path:
    """
    获取已训练模型路径
    
    Args:
        model_name: 模型名称
        
    Returns:
        已训练模型文件路径
    """
    return TRAINED_MODELS_DIR / model_name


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


if __name__ == "__main__":
    print(f"ROOT_DIR = {ROOT_DIR}")
    print(f"init: {len(get_dirs_to_initialize())} dirs")
    print(f"reset: {len(get_dirs_to_reset())} dirs")
    print(f"protected: {len(PROTECTED_DIRS)} dirs")
