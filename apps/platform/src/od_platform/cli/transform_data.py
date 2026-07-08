#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
数据转换 CLI 入口——将原始标注转换为 YOLO 格式并划分

用法:
  odp-transform --dataset safety_helmet --format pascal_voc
  odp-transform --dataset safety_helmet --format pascal_voc --split-strategy stratified
  odp-transform --dataset safety_helmet --format pascal_voc --classes person helmet
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from od_platform.common.constants import AnnotationFormat, SplitStrategy, Task
from od_platform.common.logging_utils import get_logger
from od_platform.common.paths import LOGGING_DIR
from od_platform.data_pipeline.orchestrator import DatasetPipeline

logger = logging.getLogger(__name__)

# exit_code 语义: 0=成功, 1=数据错误, 2=用法错误
EXIT_OK = 0
EXIT_DATA_ERR = 1
EXIT_USAGE = 2


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-transform",
        description="ODPlatform 数据转换工具——将原始标注转换为 YOLO 格式并划分",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  odp-transform --dataset safety_helmet --format pascal_voc
  odp-transform --dataset safety_helmet --format pascal_voc --split-strategy stratified
  odp-transform --dataset safety_helmet --format pascal_voc --classes person helmet
        """,
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="数据集名称（如 safety_helmet）或完整路径",
    )
    parser.add_argument(
        "--format",
        "-f",
        required=True,
        choices=AnnotationFormat.all(),
        dest="fmt",
        help="输入标注格式",
    )
    parser.add_argument(
        "--task",
        "-t",
        default=Task.DETECT,
        choices=Task.all(),
        help="任务类型（默认: detect）",
    )
    parser.add_argument(
        "--split-strategy",
        default=SplitStrategy.RANDOM,
        choices=SplitStrategy.all(),
        dest="strategy",
        help="划分策略（默认: random）",
    )
    parser.add_argument(
        "--classes",
        "-c",
        nargs="+",
        default=None,
        help="类别白名单（默认: 自动发现）",
    )
    parser.add_argument(
        "--train-rate",
        type=float,
        default=0.8,
        help="训练集比例（默认: 0.8）",
    )
    parser.add_argument(
        "--val-rate",
        type=float,
        default=0.1,
        help="验证集比例（默认: 0.1）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1210,
        help="随机种子（默认: 1210）",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """
    CLI 入口函数。

    Args:
        argv: 命令行参数列表（None 表示使用 sys.argv）

    Returns:
        exit_code: 0=成功, 1=数据错误, 2=用法错误
    """
    # 初始化日志
    get_logger(
        base_path=LOGGING_DIR,
        log_type="transform_data",
        temp_log=False,
    )

    parser = _build_parser()
    args = parser.parse_args(argv)

    # 创建管道并执行
    try:
        pipe = DatasetPipeline(
            args.dataset,
            args.fmt,
            task=args.task,
            train_rate=args.train_rate,
            val_rate=args.val_rate,
            classes=args.classes,
            split_strategy=args.strategy,
            random_state=args.seed,
        )
        result = pipe.run()

        logger.info("处理完成:")
        logger.info("  统计: %s", result["counts"])
        logger.info("  YAML: %s", result["yaml"])

        return EXIT_OK

    except FileNotFoundError as e:
        logger.error("数据错误: %s", e)
        return EXIT_DATA_ERR

    except ValueError as e:
        logger.error("数据错误: %s", e)
        return EXIT_DATA_ERR

    except Exception as e:
        logger.error("未预期的错误: %s", e)
        return EXIT_DATA_ERR


if __name__ == "__main__":
    sys.exit(main())
