"""
数据转换 CLI 入口
"""

from __future__ import annotations

import argparse
import logging
import sys

from od_platform.common.constants import (
    FORMAT_ALIASES,
    STRATEGY_ALIASES,
    DEFAULT_TRAIN_RATE,
    DEFAULT_VAL_RATE,
    DEFAULT_RANDOM_SEED,
)

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-transform",
        description="将原始数据集转换为 YOLO 格式并划分",
    )
    
    parser.add_argument(
        "--dataset",
        required=True,
        help="数据集名称",
    )
    
    parser.add_argument(
        "--format", "-f",
        required=True,
        choices=list(FORMAT_ALIASES.keys()),
        help="标注格式",
    )
    
    parser.add_argument(
        "--task",
        default="detect",
        choices=["detect", "segment", "classify"],
        help="任务类型",
    )
    
    parser.add_argument(
        "--train-rate",
        type=float,
        default=DEFAULT_TRAIN_RATE,
        help=f"训练集比例 (默认: {DEFAULT_TRAIN_RATE})",
    )
    
    parser.add_argument(
        "--val-rate",
        type=float,
        default=DEFAULT_VAL_RATE,
        help=f"验证集比例 (默认: {DEFAULT_VAL_RATE})",
    )
    
    parser.add_argument(
        "--classes",
        nargs="+",
        help="类名列表（不指定则自动发现）",
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"随机种子 (默认: {DEFAULT_RANDOM_SEED})",
    )
    
    parser.add_argument(
        "--split-strategy",
        default="random",
        choices=list(STRATEGY_ALIASES.keys()),
        help="划分策略",
    )
    
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有输出",
    )
    
    parser.add_argument(
        "--coco-cls91to80",
        action="store_true",
        help="COCO 格式使用 91->80 类映射",
    )
    
    return parser


def main() -> int:
    """CLI 入口"""
    parser = _build_parser()
    args = parser.parse_args()
    
    try:
        from od_platform.data_pipeline.orchestrator import DatasetPipeline
        
        # 解析格式
        annotation_format = FORMAT_ALIASES[args.format]
        
        # 创建流水线
        pipeline = DatasetPipeline(
            dataset=args.dataset,
            annotation_format=annotation_format,
            task=args.task,
            train_rate=args.train_rate,
            val_rate=args.val_rate,
            classes=args.classes,
            random_state=args.seed,
            split_strategy=args.split_strategy,
            overwrite=args.overwrite,
            coco_cls91to80=args.coco_cls91to80,
        )
        
        # 执行
        result = pipeline.run()
        
        # 输出结果
        print()
        print("=" * 60)
        print("转换完成!")
        print(f"数据集: {result.dataset if hasattr(result, 'dataset') else args.dataset}")
        print(f"类名: {result.classes}")
        print(f"划分: train={result.counts.get('train', 0)}, val={result.counts.get('val', 0)}, test={result.counts.get('test', 0)}")
        print(f"输出目录: {result.processed_root}")
        print(f"配置文件: {result.yaml_path}")
        print("=" * 60)
        
        return 0
        
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
