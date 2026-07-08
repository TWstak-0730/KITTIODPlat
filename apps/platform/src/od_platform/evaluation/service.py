"""
模型评估服务

提供YOLO模型评估的完整编排功能。
"""

from __future__ import annotations

import json
import logging
import time
from argparse import Namespace
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from od_platform.common.config_log import log_effective_config
from od_platform.common.model_path import resolve_model_path
from od_platform.common.paths import (
    PRETRAINED_MODELS_DIR,
    ROOT_DIR,
    RUNS_DIR,
    TRAINED_MODELS_DIR,
)
from od_platform.common.result import TrainMetrics
from od_platform.common.system_utils import log_device_info
from od_platform.runtime_config import build_val_config

logger = logging.getLogger(__name__)

# 评估配置字段
VAL_KEYS: tuple[str, ...] = (
    "conf",
    "iou",
    "max_det",
    "half",
    "plots",
    "save_json",
    "save_hybrid",
    "device",
)


def _cli_args_to_namespace(cli_args: dict[str, Any] | Namespace | None) -> Namespace | None:
    """转换CLI参数"""
    if cli_args is None or isinstance(cli_args, Namespace):
        return cli_args
    return Namespace(**cli_args)


def _resolve_yaml_arg(yaml_path: str | Path | None) -> str | Path | None:
    """解析YAML路径"""
    from od_platform.common.paths import RUNTIME_CONFIGS_DIR
    
    if yaml_path is not None:
        path = Path(yaml_path)
        if path.is_absolute():
            return path
        if path.exists():
            return path.resolve(strict=False)
        return yaml_path
    default_path = RUNTIME_CONFIGS_DIR / "val.yaml"
    return "val.yaml" if default_path.exists() else None


@dataclass
class ValResult:
    """评估结果"""
    success: bool
    save_dir: Path | None = None
    metrics: TrainMetrics | None = None
    error: str | None = None
    audit_path: Path | None = None
    log_path: Path | None = None


class ValService:
    """YOLO评估服务编排器"""
    
    def evaluate(
        self,
        yaml_path: str | Path | None = None,
        cli_args: dict[str, Any] | Namespace | None = None,
    ) -> ValResult:
        """执行评估"""
        start = datetime.now()
        save_dir: Path | None = None
        
        try:
            # 1. 构建配置
            config, merger = build_val_config(
                yaml_path=_resolve_yaml_arg(yaml_path),
                cli_args=_cli_args_to_namespace(cli_args),
            )
            
            if config is None:
                raise RuntimeError("dry_run 评估配置不会执行评估")
            
            logger.info("=" * 60)
            logger.info("开始 YOLO 评估 (task=%s)", config.task)
            logger.info("=" * 60)
            
            # 2. 日志
            log_device_info(logger)
            log_effective_config(config, logger=logger)
            
            # 3. 解析模型路径（fail-fast，不下载）
            raw_model = config.model
            if raw_model is None:
                raise RuntimeError(
                    "未指定评估模型. 请在 val.yaml 写 model, 或用 "
                    "`odp-val --model <权重路径>` 传入."
                )
            
            model_path = resolve_model_path(
                raw_model,
                search_dirs=[TRAINED_MODELS_DIR, PRETRAINED_MODELS_DIR, ROOT_DIR],
            )
            
            if not model_path.exists():
                raise FileNotFoundError(
                    f"模型文件不存在: {model_path}\n"
                    f"请确认模型已训练完成并保存在 models/trained/ 目录下"
                )
            
            logger.info("模型: %s", model_path)
            
            # 4. 解析数据集路径
            raw_data = config.data
            if raw_data is None:
                raise RuntimeError(
                    "未指定评估数据集. 请在 val.yaml 写 data, 或用 "
                    "`odp-val --data <数据集yaml>` 传入."
                )
            
            logger.info("数据集: %s", raw_data)
            
            # 5. 加载模型
            from ultralytics import YOLO
            model = YOLO(str(model_path))
            
            # 6. 准备评估目录
            run_name = config.experiment_name or config.name or "val"
            save_dir = RUNS_DIR / "val" / run_name
            save_dir.mkdir(parents=True, exist_ok=True)
            logger.info("输出目录: %s", save_dir)
            
            # 7. 准备评估参数
            val_kwargs = {
                key: getattr(config, key)
                for key in VAL_KEYS
                if getattr(config, key, None) is not None
            }
            val_kwargs["verbose"] = True
            
            # 8. 执行评估
            logger.info("开始评估...")
            results = model.val(
                data=str(raw_data),
                project=str(RUNS_DIR / "val"),
                name=run_name,
                exist_ok=True,
                **val_kwargs,
            )
            
            # 9. 提取指标
            metrics = TrainMetrics(
                epoch=0,
                train_loss=0.0,
                val_loss=0.0,
                mAP50=results.box.map50,
                mAP50_95=results.box.map,
                precision=results.box.mp,
                recall=results.box.mr,
            )
            
            logger.info("=" * 60)
            logger.info("评估完成")
            logger.info("=" * 60)
            logger.info("mAP50: %.4f", metrics.mAP50)
            logger.info("mAP50-95: %.4f", metrics.mAP50_95)
            logger.info("Precision: %.4f", metrics.precision)
            logger.info("Recall: %.4f", metrics.recall)
            
            # 10. 写审计快照
            audit_path = save_dir / "odp_audit.json"
            try:
                audit_payload = {
                    "mode": "val",
                    "config": config.to_audit_snapshot(),
                    "merger": merger.to_audit_log(),
                    "metrics": {
                        "mAP50": metrics.mAP50,
                        "mAP50_95": metrics.mAP50_95,
                        "precision": metrics.precision,
                        "recall": metrics.recall,
                    },
                    "result_summary": {
                        "save_dir": str(save_dir),
                        "eval_time_sec": (datetime.now() - start).total_seconds(),
                    },
                }
                audit_path.write_text(
                    json.dumps(audit_payload, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
                logger.info("审计快照: %s", audit_path)
            except OSError as exc:
                logger.warning("写审计快照失败: %s", exc)
                audit_path = None
            
            eval_time = (datetime.now() - start).total_seconds()
            logger.info("=" * 60)
            logger.info("评估总耗时: %.2f 秒", eval_time)
            logger.info("输出目录: %s", save_dir)
            logger.info("=" * 60)
            
            return ValResult(
                success=True,
                save_dir=save_dir,
                metrics=metrics,
                audit_path=audit_path,
            )
            
        except Exception as exc:
            logger.error("评估失败: %s", exc, exc_info=True)
            return ValResult(
                success=False,
                save_dir=save_dir,
                error=str(exc),
            )


def evaluate_yolo(
    yaml_path: str | Path | None = None,
    cli_args: dict[str, Any] | Namespace | None = None,
) -> ValResult:
    """便捷评估函数"""
    return ValService().evaluate(
        yaml_path=yaml_path,
        cli_args=cli_args,
    )
