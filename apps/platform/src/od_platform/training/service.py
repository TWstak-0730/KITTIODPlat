"""
训练服务

提供YOLO模型训练的完整编排功能。
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from argparse import Namespace
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from od_platform.common.config_log import log_effective_config, log_override_chains
from od_platform.common.model_path import resolve_model_path
from od_platform.common.paths import (
    PRETRAINED_MODELS_DIR,
    ROOT_DIR,
    RUNS_DIR,
    TRAINED_MODELS_DIR,
    LOGGING_DIR,
)
from od_platform.common.result import TrainMetrics, TrainResult, log_train_metrics
from od_platform.common.system_utils import log_device_info
from od_platform.runtime_config import YOLOTrainConfig, build_train_config
from od_platform.runtime_config.merger import ConfigMerger
from od_platform.training.archive import archive_checkpoints

logger = logging.getLogger(__name__)


def _next_train_run_name(base_name: str = "train") -> str:
    """生成下一个训练运行名称（自动递增编号）"""
    runs_dir = RUNS_DIR / "training"
    if not runs_dir.exists():
        return f"{base_name}-1"
    
    existing = []
    for item in runs_dir.iterdir():
        if item.is_dir() and item.name.startswith(f"{base_name}-"):
            try:
                num = int(item.name.split("-")[-1])
                existing.append(num)
            except ValueError:
                pass
    
    next_num = max(existing, default=0) + 1
    return f"{base_name}-{next_num}"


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
    default_path = RUNTIME_CONFIGS_DIR / "train.yaml"
    return "train.yaml" if default_path.exists() else None


@dataclass
class TrainRunContext:
    """训练运行上下文"""
    run_name: str
    timestamp: str
    model_slug: str
    task: str
    project_dir: Path
    run_dir: Path
    log_file: Path | None = None


@dataclass
class TrainRunResult:
    """训练运行结果"""
    success: bool
    config: YOLOTrainConfig | None = None
    merger: ConfigMerger | None = None
    context: TrainRunContext | None = None
    metrics: TrainMetrics | None = None
    save_dir: Path | None = None
    best_weights: Path | None = None
    last_weights: Path | None = None
    archive_manifest: dict[str, Any] | None = None
    config_snapshot_path: Path | None = None
    error: str | None = None
    train_time: float | None = None


class TrainService:
    """训练服务编排器"""
    
    def train(
        self,
        yaml_path: str | Path | None = None,
        cli_args: dict[str, Any] | Namespace | None = None,
        *,
        dry_run: bool = False,
        skip_validate: bool = False,
        fail_on_warning: bool = False,
        archive: bool = True,
    ) -> TrainRunResult:
        """执行训练"""
        start = datetime.now()
        
        try:
            # 1. 构建配置
            config, merger = build_train_config(
                yaml_path=_resolve_yaml_arg(yaml_path),
                cli_args=_cli_args_to_namespace(cli_args),
            )
            
            if config is None:
                raise RuntimeError("dry_run 训练配置不会执行训练")
            
            # 2. 创建运行上下文
            run_name = _next_train_run_name()
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            model_slug = Path(config.model or "unknown").stem
            
            project_dir = RUNS_DIR / "training"
            run_dir = project_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            
            context = TrainRunContext(
                run_name=run_name,
                timestamp=timestamp,
                model_slug=model_slug,
                task=config.task,
                project_dir=project_dir,
                run_dir=run_dir,
            )
            
            # 3. 配置日志
            log_file = _setup_train_logger(context)
            context.log_file = log_file
            
            logger.info("=" * 60)
            logger.info("开始 YOLO 训练 (task=%s)", config.task)
            logger.info("=" * 60)
            
            # 4. 输出配置信息
            log_device_info(logger)
            log_effective_config(config, logger=logger)
            log_override_chains(config, merger, logger=logger)
            
            # 5. Dry-run模式
            if dry_run:
                logger.info("=" * 60)
                logger.info("Dry-run 模式，不执行训练")
                logger.info("=" * 60)
                return TrainRunResult(
                    success=True,
                    config=config,
                    merger=merger,
                    context=context,
                )
            
            # 6. 训练前数据集质检
            if not skip_validate:
                logger.info("=" * 60)
                logger.info("训练前数据集质检")
                logger.info("=" * 60)
                
                from od_platform.validate_dataset import validate_dataset, ValidationOptions
                
                dataset_path = Path(config.data) if config.data else None
                if dataset_path and dataset_path.exists():
                    report = validate_dataset(
                        yaml_path=dataset_path,
                        task_type=config.task,
                        options=ValidationOptions(check_images=False),
                    )
                    
                    if report.exit_code == 2:  # ERROR
                        logger.error("数据验证失败，训练中止")
                        return TrainRunResult(
                            success=False,
                            config=config,
                            merger=merger,
                            context=context,
                            error=f"数据验证失败: {report.overall_severity}",
                        )
                    
                    if fail_on_warning and report.exit_code == 1:  # WARNING
                        logger.error("数据验证有警告，fail_on_warning 模式下训练中止")
                        return TrainRunResult(
                            success=False,
                            config=config,
                            merger=merger,
                            context=context,
                            error=f"数据验证警告: {report.overall_severity}",
                        )
            
            # 7. 解析模型路径
            raw_model = config.model or "yolo11n.pt"
            model_path = resolve_model_path(
                raw_model,
                search_dirs=[TRAINED_MODELS_DIR, PRETRAINED_MODELS_DIR, ROOT_DIR],
            )
            logger.info("模型: %s", model_path)
            
            # 8. 执行训练
            logger.info("=" * 60)
            logger.info("开始训练")
            logger.info("=" * 60)
            
            from ultralytics import YOLO
            
            model = YOLO(str(model_path))
            
            # 准备训练参数
            train_kwargs = config.to_ultralytics_kwargs()
            train_kwargs["data"] = str(dataset_path) if dataset_path else None
            train_kwargs["project"] = str(project_dir)
            train_kwargs["name"] = run_name
            train_kwargs["exist_ok"] = True
            
            # 执行训练
            results = model.train(**train_kwargs)
            
            # 获取实际保存目录
            actual_save_dir = Path(results.save_dir) if hasattr(results, 'save_dir') else run_dir
            
            # 9. 提取指标
            metrics = TrainMetrics.from_ultralytics(results)
            log_train_metrics(metrics, logger)
            
            # 10. 归档权重
            best_weights = None
            last_weights = None
            archive_manifest = None
            
            if archive:
                logger.info("=" * 60)
                logger.info("归档权重")
                logger.info("=" * 60)
                
                archive_result = archive_checkpoints(
                    actual_save_dir,
                    run_name,
                    config=config,
                    metrics=metrics,
                )
                best_weights = archive_result.get("best_weights")
                last_weights = archive_result.get("last_weights")
                archive_manifest = archive_result.get("manifest")
            
            # 11. 生成训练曲线图
            logger.info("生成训练曲线图...")
            try:
                from od_platform.training.plot_training import plot_training_results
                
                results_csv = actual_save_dir / "results.csv"
                if results_csv.exists():
                    plot_result = plot_training_results(
                        results_csv=results_csv,
                        output_dir=actual_save_dir,
                    )
                    if plot_result.plot_generated:
                        logger.info("训练曲线图已保存: %s", plot_result.output_path)
            except Exception as e:
                logger.warning("生成训练曲线图失败: %s", e)
            
            # 12. 写审计快照
            config_snapshot_path = actual_save_dir / "odp_audit.json"
            try:
                audit_payload = {
                    "mode": "train",
                    "config": config.to_audit_snapshot(),
                    "merger": merger.to_audit_log() if merger else {},
                    "metrics": metrics.to_dict() if metrics else {},
                    "result_summary": {
                        "run_name": run_name,
                        "save_dir": str(actual_save_dir),
                        "best_weights": str(best_weights) if best_weights else None,
                        "last_weights": str(last_weights) if last_weights else None,
                        "train_time_sec": (datetime.now() - start).total_seconds(),
                    },
                }
                config_snapshot_path.write_text(
                    json.dumps(audit_payload, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
                logger.info("审计快照: %s", config_snapshot_path)
            except OSError as exc:
                logger.warning("写审计快照失败: %s", exc)
                config_snapshot_path = None
            
            train_time = (datetime.now() - start).total_seconds()
            logger.info("=" * 60)
            logger.info("训练完成")
            logger.info("=" * 60)
            logger.info("运行名称: %s", run_name)
            logger.info("训练耗时: %.2f 秒", train_time)
            logger.info("输出目录: %s", actual_save_dir)
            if best_weights:
                logger.info("最佳权重: %s", best_weights)
            if log_file:
                logger.info("训练日志: %s", log_file)
            logger.info("=" * 60)
            
            return TrainRunResult(
                success=True,
                config=config,
                merger=merger,
                context=context,
                metrics=metrics,
                save_dir=actual_save_dir,
                best_weights=best_weights,
                last_weights=last_weights,
                archive_manifest=archive_manifest,
                config_snapshot_path=config_snapshot_path,
                train_time=train_time,
            )
            
        except Exception as exc:
            logger.error("训练失败: %s", exc, exc_info=True)
            return TrainRunResult(
                success=False,
                error=str(exc),
                train_time=(datetime.now() - start).total_seconds(),
            )


def _setup_train_logger(context: TrainRunContext) -> Path:
    """设置专用训练日志"""
    from od_platform.common.logging_utils import get_logger
    
    log_file = context.run_dir / f"{context.run_name}.log"
    
    get_logger(
        base_path=context.project_dir,
        log_type=context.run_name,
        model_name=context.model_slug,
        temp_log=False,
        filename_stem=context.run_name,
        reset_handlers=True,
    )
    
    return log_file


def train_yolo(
    yaml_path: str | Path | None = None,
    cli_args: dict[str, Any] | Namespace | None = None,
    *,
    dry_run: bool = False,
    skip_validate: bool = False,
    fail_on_warning: bool = False,
    archive: bool = True,
) -> TrainRunResult:
    """便捷训练函数"""
    return TrainService().train(
        yaml_path=yaml_path,
        cli_args=cli_args,
        dry_run=dry_run,
        skip_validate=skip_validate,
        fail_on_warning=fail_on_warning,
        archive=archive,
    )
