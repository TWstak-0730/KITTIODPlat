"""
项目初始化 CLI 入口

负责：
1. 创建项目目录结构
2. 初始化 .odp-workspace 标记文件
3. 检查原始数据状态
4. 显示环境信息

退出码：
- 0: 成功
- 1: 失败
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from od_platform.common.paths import (
    ROOT_DIR,
    WORKSPACE_MARKER,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    MODELS_PRETRAINED_DIR,
    MODELS_TRAINED_DIR,
    RUNS_DIR,
    CONFIGS_DIR,
    LOGGING_DIR,
    get_dirs_to_initialize,
)


def create_directories(dirs: List[Path]) -> tuple[int, List[str]]:
    """
    创建目录
    
    Args:
        dirs: 要创建的目录列表
        
    Returns:
        (成功创建的数量, 错误信息列表)
    """
    created = 0
    errors = []
    
    for dir_path in dirs:
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
            created += 1
        except Exception as e:
            errors.append(f"Failed to create {dir_path}: {e}")
    
    return created, errors


def create_workspace_marker() -> tuple[bool, Optional[str]]:
    """
    创建 .odp-workspace 标记文件
    
    Returns:
        (是否成功, 错误信息)
    """
    marker_path = ROOT_DIR / WORKSPACE_MARKER
    try:
        marker_path.touch(exist_ok=True)
        return True, None
    except Exception as e:
        return False, str(e)


def check_raw_data_status() -> dict:
    """
    检查原始数据目录状态
    
    Returns:
        包含状态信息的字典
    """
    status = {
        "exists": DATA_RAW_DIR.exists(),
        "is_empty": True,
        "contents": [],
    }
    
    if status["exists"]:
        try:
            contents = list(DATA_RAW_DIR.iterdir())
            # 过滤掉 .gitkeep 等隐藏文件
            visible_contents = [c for c in contents if not c.name.startswith(".")]
            status["is_empty"] = len(visible_contents) == 0
            status["contents"] = [c.name for c in visible_contents[:10]]  # 最多显示10个
        except Exception:
            pass
    
    return status


def show_environment_info() -> None:
    """显示环境信息"""
    from od_platform.common.system_utils import log_device_info
    from od_platform.common.logging_utils import get_logger
    
    logger = get_logger("odp-init")
    log_device_info(logger)


def initialize_project(
    skip_env_check: bool = False,
    verbose: bool = False,
) -> int:
    """
    初始化项目
    
    Args:
        skip_env_check: 是否跳过环境检查
        verbose: 是否显示详细信息
        
    Returns:
        退出码（0=成功，1=失败）
    """
    from od_platform.common.logging_utils import get_logger, setup_root_logger
    
    # 设置日志
    setup_root_logger()
    logger = get_logger("odp-init")
    
    logger.info("=" * 60)
    logger.info("ODPlatform 项目初始化")
    logger.info("=" * 60)
    
    # 1. 创建目录
    logger.info("Creating directories...")
    dirs_to_create = get_dirs_to_initialize()
    created, errors = create_directories(dirs_to_create)
    
    if errors:
        for error in errors:
            logger.error(error)
        return 1
    
    logger.info(f"Created {created} directories")
    
    # 2. 创建 workspace marker
    logger.info("Creating workspace marker...")
    marker_ok, marker_error = create_workspace_marker()
    
    if not marker_ok:
        logger.error(f"Failed to create workspace marker: {marker_error}")
        return 1
    
    logger.info(f"Workspace marker created at: {ROOT_DIR / WORKSPACE_MARKER}")
    
    # 3. 检查原始数据状态
    logger.info("Checking raw data status...")
    raw_status = check_raw_data_status()
    
    if raw_status["exists"]:
        if raw_status["is_empty"]:
            logger.info("Raw data directory exists but is empty")
        else:
            logger.info(f"Raw data directory contains: {raw_status['contents']}")
    else:
        logger.warning("Raw data directory does not exist")
    
    # 4. 显示环境信息
    if not skip_env_check:
        logger.info("Gathering environment info...")
        show_environment_info()
    
    # 5. 完成
    logger.info("=" * 60)
    logger.info("Project initialized successfully!")
    logger.info(f"Project root: {ROOT_DIR}")
    logger.info("=" * 60)
    
    return 0


def main() -> int:
    """CLI 入口"""
    parser = argparse.ArgumentParser(
        prog="odp-init",
        description="Initialize ODPlatform project",
    )
    
    parser.add_argument(
        "--skip-env-check",
        action="store_true",
        help="Skip environment information check",
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show verbose output",
    )
    
    args = parser.parse_args()
    
    try:
        return initialize_project(
            skip_env_check=args.skip_env_check,
            verbose=args.verbose,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 130
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
