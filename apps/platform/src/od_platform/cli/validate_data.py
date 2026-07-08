#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
数据质检 CLI 入口——检查数据集是否可以用于训练

用法:
  odp-validate --yaml configs/datasets/safety_helmet.yaml
  odp-validate --dataset safety_helmet
  odp-validate --yaml configs/datasets/safety_helmet.yaml --checks yaml_schema pair_existence

退出码:
  0: 所有检查通过
  1: 存在警告
  2: 存在错误
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from od_platform.common.logging_utils import get_logger
from od_platform.common.paths import DATASET_CONFIGS_DIR, LOGGING_DIR
from od_platform.validate_dataset.registry import list_check_names
from od_platform.validate_dataset.service import validate_dataset

logger = logging.getLogger(__name__)

# exit_code 语义: 0=通过, 1=警告, 2=错误
EXIT_OK = 0
EXIT_WARNING = 1
EXIT_ERROR = 2


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-validate",
        description="ODPlatform 数据质检工具——检查数据集是否可以用于训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  odp-validate --yaml configs/datasets/safety_helmet.yaml
  odp-validate --dataset safety_helmet
  odp-validate --yaml configs/datasets/safety_helmet.yaml --checks yaml_schema pair_existence

退出码:
  0 = 所有检查通过
  1 = 存在警告
  2 = 存在错误
        """,
    )

    # 数据源参数（二选一）
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--yaml",
        type=Path,
        help="data.yaml 文件路径",
    )
    source.add_argument(
        "--dataset",
        help="数据集名称（如 safety_helmet），自动查找 yaml 文件",
    )

    # 其他参数
    parser.add_argument(
        "--task",
        help="任务类型（可选，覆盖 YAML 中的设置）",
        choices=["detect", "segment"],
    )
    parser.add_argument(
        "--checks",
        nargs="+",
        help="只运行指定的检查项（默认全部）",
    )
    parser.add_argument(
        "--list-checks",
        action="store_true",
        help="列出所有可用的检查项",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """
    CLI 入口函数。

    Args:
        argv: 命令行参数列表（None 表示使用 sys.argv）

    Returns:
        exit_code: 0=通过, 1=警告, 2=错误
    """
    # 初始化日志
    get_logger(
        base_path=LOGGING_DIR,
        log_type="validate_data",
        temp_log=True,
    )

    parser = _build_parser()
    args = parser.parse_args(argv)

    # 列出检查项
    if args.list_checks:
        checks = list_check_names()
        print("可用的检查项:")
        for name in checks:
            print(f"  - {name}")
        return EXIT_OK

    # 确定 yaml 路径
    yaml_path = None
    if args.yaml:
        yaml_path = args.yaml.resolve()
    elif args.dataset:
        # 自动查找 yaml 文件
        yaml_path = DATASET_CONFIGS_DIR / f"{args.dataset}.yaml"
        if not yaml_path.exists():
            print(f"错误: 找不到数据集配置文件: {yaml_path}", file=sys.stderr)
            print(f"请先运行 odp-transform 生成配置文件", file=sys.stderr)
            return EXIT_ERROR

    if not yaml_path or not yaml_path.exists():
        print(f"错误: yaml 文件不存在: {yaml_path}", file=sys.stderr)
        return EXIT_ERROR

    # 执行验证
    try:
        from od_platform.validate_dataset import ValidationOptions
        
        options = ValidationOptions(
            check_images=False,
            profile=True,
        )
        
        report = validate_dataset(
            yaml_path=yaml_path,
            task_type=args.task,
            write_report=False,
            options=options,
        )
        return report.exit_code

    except Exception as e:
        logger.error("验证失败: %s", e)
        print(f"错误: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
