"""
模型训练 CLI 入口
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-train",
        description="YOLO 模型训练",
    )
    
    # 配置文件
    parser.add_argument(
        "--config",
        type=Path,
        help="训练配置YAML文件路径",
    )
    
    # 核心参数
    parser.add_argument(
        "--model",
        help="模型权重或结构文件",
    )
    
    parser.add_argument(
        "--data",
        help="数据集名或dataset YAML路径",
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        help="训练轮数",
    )
    
    parser.add_argument(
        "--imgsz",
        type=int,
        help="输入图像尺寸",
    )
    
    parser.add_argument(
        "--batch",
        help="批大小（支持-1/0-1.0）",
    )
    
    parser.add_argument(
        "--device",
        help="训练设备（0/cpu/0,1）",
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        help="数据加载线程数",
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        help="随机种子",
    )
    
    # D6开关
    parser.add_argument(
        "--experiment-name",
        help="实验备注名",
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只输出配置，不训练",
    )
    
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="跳过训练前数据校验",
    )
    
    parser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="数据校验WARNING时阻塞训练",
    )
    
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="不归档权重到models/trained/",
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
            log_type="train",
            temp_log=False,
            reset_handlers=True,
        )
        
        # 构建配置
        cli_args = argparse.Namespace(
            model=args.model,
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            seed=args.seed,
            experiment_name=args.experiment_name,
        )
        
        # 执行训练
        from od_platform.training import train_yolo
        result = train_yolo(
            yaml_path=args.config,
            cli_args=cli_args,
            dry_run=args.dry_run,
            skip_validate=args.skip_validate,
            fail_on_warning=args.fail_on_warning,
            archive=not args.no_archive,
        )
        
        if result.success:
            if result.metrics:
                print("\n" + "=" * 60)
                print("训练结果:")
                print("=" * 60)
                print(f"  mAP50:    {result.metrics.mAP50:.4f}")
                print(f"  mAP50-95: {result.metrics.mAP50_95:.4f}")
                print(f"  Precision: {result.metrics.precision:.4f}")
                print(f"  Recall:    {result.metrics.recall:.4f}")
                print("=" * 60)
            return 0
        else:
            print(f"训练失败: {result.error}", file=sys.stderr)
            return 1
            
    except KeyboardInterrupt:
        print("\n用户取消", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
