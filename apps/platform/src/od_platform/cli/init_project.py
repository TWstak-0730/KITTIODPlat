"""
项目初始化 CLI 入口

负责：
1. 创建项目目录结构
2. 检查原始数据状态
3. 显示环境信息

退出码：
- 0: 成功
- 1: 失败
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

from od_platform.common.paths import (
    ROOT_DIR,
    RAW_DATA_DIR,
    get_dirs_to_initialize,
)
from od_platform.common.logging_utils import get_logger
from od_platform.common.performance_utils import time_it
from od_platform.common.system_utils import log_device_info
from od_platform.common.string_utils import format_table_row, format_table_separator

LINE_WIDTH: int = 60

# 业务模块标准写法
logger = logging.getLogger(__name__)


def _check_raw_data_status() -> List[str]:
    """检查 raw 数据目录的状态"""
    raw_status: List[str] = []
    rel_raw = RAW_DATA_DIR.relative_to(ROOT_DIR)

    if not RAW_DATA_DIR.exists():
        logger.warning(
            f"原始数据集根目录不存在: {RAW_DATA_DIR}\n"
            f"请在该目录下创建以「数据集名称」命名的文件夹。"
        )
        raw_status.append(f"{rel_raw} 不存在 → 请创建并放入数据集")
    elif not any(RAW_DATA_DIR.iterdir()):
        logger.warning(
            f"原始数据集根目录为空: {RAW_DATA_DIR}\n"
            f"预期结构:\n"
            f"  {rel_raw}/<数据集名>/\n"
            f"  ├── images/\n"
            f"  └── annotations/"
        )
        raw_status.append(f"{rel_raw} 为空 → 请放入至少一个数据集")
    else:
        sub_dirs = [p for p in RAW_DATA_DIR.iterdir() if p.is_dir()]
        logger.info(f"原始数据集根目录就绪,检测到 {len(sub_dirs)} 个数据集文件夹")
        raw_status.append(f"{rel_raw} 就绪(包含 {len(sub_dirs)} 个数据集)")
        for sub in sorted(sub_dirs):
            raw_status.append(f"  • {sub.name}")
    return raw_status


@time_it(iterations=1, name="项目初始化")
def initialize_project() -> None:
    """初始化项目核心目录 + 检查原始数据状态。

    本函数是 CLI 入口——负责装配根 logger 的 handler。
    装完之后, 整个进程里所有 getLogger(__name__) 都通过冒泡机制使用这套 handler。
    """
    # CLI 入口装配 handler (整个进程只装一次, get_logger 内部有幂等保护)
    get_logger(
        base_path=ROOT_DIR / "logging",
        log_type="init_project",
        temp_log=False,
    )

    logger.info("开始初始化项目核心目录".center(LINE_WIDTH, '='))
    logger.info(f"项目核心目录为: {ROOT_DIR}")

    # 1. 打印环境快照——log_device_info 默认会用 system_utils 自己的 logger,
    #    通过冒泡同样到根 logger 的 handler, 一切自然
    log_device_info()

    # 2. 创建项目核心目录
    logger.info("检查并创建项目核心目录".center(LINE_WIDTH, '='))

    created: List[Path] = []
    existed: List[Path] = []

    for d in get_dirs_to_initialize():
        rel = d.relative_to(ROOT_DIR)
        if not d.exists():
            try:
                d.mkdir(parents=True, exist_ok=True)
                logger.info(f"成功创建: {rel}")
                created.append(d)
            except OSError as e:
                logger.error(f"创建失败 {rel}: {e}")
                raise SystemExit(1) from e
        else:
            logger.info(f"目录已存在: {rel}")
            existed.append(d)

    # 3. 打印汇总表格
    widths = [30, 15]
    aligns = ['left', 'right']
    logger.info("初始化汇总".center(LINE_WIDTH, '='))
    logger.info(format_table_row(['目录', '状态'], widths, aligns))
    logger.info(format_table_separator(widths))
    for d in created:
        logger.info(format_table_row([str(d.relative_to(ROOT_DIR)), '新建'], widths, aligns))
    for d in existed:
        logger.info(format_table_row([str(d.relative_to(ROOT_DIR)), '已存在'], widths, aligns))
    logger.info("=" * LINE_WIDTH)

    # 4. 检查原始数据状态
    logger.info("检查原始数据状态".center(LINE_WIDTH, '='))
    _check_raw_data_status()
    logger.info("=" * LINE_WIDTH)

    # 5. 完成
    logger.info("项目初始化完成!".center(LINE_WIDTH, '='))
    logger.info(f"项目根目录: {ROOT_DIR}")
    logger.info("=" * LINE_WIDTH)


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
        initialize_project()
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 130
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
