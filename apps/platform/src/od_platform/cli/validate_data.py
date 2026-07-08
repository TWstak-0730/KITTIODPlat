"""
数据验证 CLI 入口
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from od_platform.common import paths


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-validate",
        description="验证数据集质量",
    )
    
    # 互斥参数组
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--dataset",
        help="数据集名称",
    )
    group.add_argument(
        "--yaml",
        help="dataset.yaml 路径",
    )
    
    parser.add_argument(
        "--task",
        choices=["detect", "segment", "classify"],
        help="任务类型",
    )
    
    parser.add_argument(
        "--check-images",
        action="store_true",
        help="开启图像完整性检查",
    )
    
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="跳过画像",
    )
    
    parser.add_argument(
        "--operator",
        help="操作人",
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="详细输出",
    )
    
    return parser


def main() -> int:
    """CLI 入口"""
    parser = _build_parser()
    args = parser.parse_args()
    
    # 配置日志
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    
    try:
        # 解析 YAML 路径
        if args.yaml:
            yaml_path = Path(args.yaml)
        else:
            yaml_path = paths.dataset_yaml_path(args.dataset)
        
        if not yaml_path.exists():
            print(f"错误: YAML 文件不存在: {yaml_path}", file=sys.stderr)
            return 2
        
        # 导入验证模块
        from od_platform.validate_dataset import validate_dataset, ValidationOptions
        
        options = ValidationOptions(
            check_images=args.check_images,
            profile=not args.no_profile,
        )
        
        # 执行验证
        report = validate_dataset(
            yaml_path=yaml_path,
            task_type=args.task,
            options=options,
            operator=args.operator,
        )
        
        return report.exit_code
        
    except KeyboardInterrupt:
        print("\n用户取消", file=sys.stderr)
        return 3
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
