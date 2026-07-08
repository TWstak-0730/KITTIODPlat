"""
数据清洗 CLI 入口

基于验证报告执行可审计的数据清洗。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from od_platform.common.logging_utils import get_logger
from od_platform.common.paths import LOGGING_DIR

logger = logging.getLogger(__name__)

# exit_code 语义: 0=成功, 1=数据错误, 2=用法错误
EXIT_OK = 0
EXIT_DATA_ERR = 1
EXIT_USAGE = 2


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-clean",
        description="ODPlatform 数据清洗工具——基于验证报告执行数据清洗",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  odp-clean --report runs/data_validation/latest/report.json
  odp-clean --report runs/data_validation/latest/report.json --apply
  odp-clean --report runs/data_validation/latest/report.json --apply --no-backup

退出码:
  0 = 成功
  1 = 数据错误
  2 = 用法错误
        """,
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="验证报告JSON文件路径",
    )
    
    parser.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="真正执行清洗（默认为dry-run）",
    )
    
    parser.add_argument(
        "--no-backup",
        action="store_true",
        default=False,
        help="不备份原始文件",
    )
    
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["bbox", "geometry", "duplicate", "orphan"],
        default=["bbox", "geometry", "duplicate", "orphan"],
        help="清洗策略（默认全部）",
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
        log_type="clean_data",
        temp_log=False,
    )

    parser = _build_parser()
    args = parser.parse_args(argv)

    # 检查报告文件
    if not args.report.exists():
        logger.error(f"报告文件不存在: {args.report}")
        print(f"错误: 报告文件不存在: {args.report}", file=sys.stderr)
        return EXIT_DATA_ERR

    # 执行清洗
    try:
        from od_platform.data_cleaning import CleanOptions, clean_dataset
        
        options = CleanOptions(
            bbox="bbox" in args.strategies,
            geometry="geometry" in args.strategies,
            duplicate="duplicate" in args.strategies,
            orphan="orphan" in args.strategies,
            backup=not args.no_backup,
        )
        
        result = clean_dataset(
            report_path=args.report,
            options=options,
            dry_run=not args.apply,
        )
        
        # 输出结果
        print("=" * 60)
        print("数据清洗结果")
        print("=" * 60)
        print(f"模式: {'执行' if args.apply else '预览 (dry-run)'}")
        print(f"处理项目: {result.total_processed}")
        print(f"清洗项目: {result.total_cleaned}")
        print(f"  BBOX修复: {result.bbox_fixed}")
        print(f"  几何删除: {result.geometry_removed}")
        print(f"  重复删除: {result.duplicate_removed}")
        print(f"  孤儿删除: {result.orphan_removed}")
        print("=" * 60)
        
        if not args.apply:
            print("\n💡 这是 dry-run。要真正执行清洗，请加 --apply:")
            print("   odp-clean --report <报告路径> --apply")
        
        return EXIT_OK

    except Exception as e:
        logger.error("清洗失败: %s", e)
        print(f"错误: {e}", file=sys.stderr)
        return EXIT_DATA_ERR


if __name__ == "__main__":
    sys.exit(main())
