"""
模型推理 CLI 入口
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-infer",
        description="YOLO 模型推理",
    )
    
    # 配置文件
    parser.add_argument(
        "--yaml",
        type=Path,
        help="推理配置YAML文件路径",
    )
    
    # 核心参数
    parser.add_argument(
        "--model",
        help="模型权重路径",
    )
    
    parser.add_argument(
        "--source",
        help="推理输入源（图片/视频/目录/摄像头ID）",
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
        "--imgsz",
        type=int,
        help="输入图像尺寸",
    )
    
    parser.add_argument(
        "--device",
        help="设备（0/cpu/mps）",
    )
    
    parser.add_argument(
        "--task",
        choices=["detect", "segment"],
        help="任务类型",
    )
    
    # 输出控制
    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="保存结果图片",
    )
    
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="不保存结果图片",
    )
    
    parser.add_argument(
        "--show",
        action="store_true",
        help="显示推理结果",
    )
    
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="不显示推理结果",
    )
    
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        help="输出目录",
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
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="批量推理大小（默认16）",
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
            log_type="infer",
            temp_log=False,
            reset_handlers=True,
        )
        
        # 构建CLI参数
        cli_args = {}
        if args.model:
            cli_args["model"] = args.model
        if args.source:
            cli_args["source"] = args.source
        if args.conf is not None:
            cli_args["conf"] = args.conf
        if args.iou is not None:
            cli_args["iou"] = args.iou
        if args.imgsz is not None:
            cli_args["imgsz"] = args.imgsz
        if args.device:
            cli_args["device"] = args.device
        if args.task:
            cli_args["task"] = args.task
        if args.experiment_name:
            cli_args["experiment_name"] = args.experiment_name
        
        # 执行推理
        from od_platform.inference import infer_yolo
        result = infer_yolo(
            yaml_path=args.yaml,
            cli_args=cli_args if cli_args else None,
            save=not args.no_save,
            show=args.show,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
        )
        
        if result.success:
            return 0
        else:
            print(f"推理失败: {result.error}", file=sys.stderr)
            return 1
            
    except KeyboardInterrupt:
        print("\n用户取消", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
