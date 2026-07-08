"""
模型评估 CLI 入口
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-val",
        description="YOLO 模型评估",
    )
    
    # 配置文件
    parser.add_argument(
        "--yaml",
        type=Path,
        help="评估配置YAML文件路径",
    )
    
    # 核心参数
    parser.add_argument(
        "--model",
        help="模型权重路径",
    )
    
    parser.add_argument(
        "--data",
        help="数据集YAML路径",
    )
    
    parser.add_argument(
        "--task",
        choices=["detect", "segment"],
        help="任务类型",
    )
    
    parser.add_argument(
        "--conf",
        type=float,
        help="置信度阈值",
    )
    
    parser.add_argument(
        "--iou",
        type=float,
        help="NMS IoU阈值",
    )
    
    parser.add_argument(
        "--device",
        help="设备（0/cpu/mps）",
    )
    
    parser.add_argument(
        "--half",
        action="store_true",
        help="使用半精度评估",
    )
    
    parser.add_argument(
        "--plots",
        action="store_true",
        help="生成评估图表",
    )
    
    parser.add_argument(
        "--experiment-name",
        help="实验名称",
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="详细输出",
    )
    
    return parser


def main() -> int:
    """CLI入口"""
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
        from od_platform.common.logging_utils import get_logger
        from od_platform.common.paths import LOGGING_DIR
        
        # 初始化日志
        get_logger(
            base_path=LOGGING_DIR,
            log_type="val",
            temp_log=False,
            reset_handlers=True,
        )
        
        # 构建CLI参数
        cli_args = {}
        if args.model:
            cli_args["model"] = args.model
        if args.data:
            cli_args["data"] = args.data
        if args.task:
            cli_args["task"] = args.task
        if args.conf is not None:
            cli_args["conf"] = args.conf
        if args.iou is not None:
            cli_args["iou"] = args.iou
        if args.device:
            cli_args["device"] = args.device
        if args.half:
            cli_args["half"] = True
        if args.plots:
            cli_args["plots"] = True
        if args.experiment_name:
            cli_args["experiment_name"] = args.experiment_name
        
        # 执行评估
        from od_platform.evaluation import evaluate_yolo
        result = evaluate_yolo(
            yaml_path=args.yaml,
            cli_args=cli_args if cli_args else None,
        )
        
        if result.success:
            # 输出评估结果
            if result.metrics:
                print("\n" + "=" * 60)
                print("评估结果:")
                print("=" * 60)
                print(f"  mAP50:    {result.metrics.mAP50:.4f}")
                print(f"  mAP50-95: {result.metrics.mAP50_95:.4f}")
                print(f"  Precision: {result.metrics.precision:.4f}")
                print(f"  Recall:    {result.metrics.recall:.4f}")
                print("=" * 60)
            return 0
        else:
            print(f"评估失败: {result.error}", file=sys.stderr)
            return 1
            
    except KeyboardInterrupt:
        print("\n用户取消", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
