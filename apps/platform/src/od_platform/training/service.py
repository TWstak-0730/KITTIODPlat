"""
训练服务

提供YOLO模型训练的完整编排功能。
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from od_platform.common.paths import RUNS_DIR, LOGGING_DIR
from od_platform.common.model_path import resolve_model_path
from od_platform.common.dataset_path import resolve_dataset_path
from od_platform.common.result import TrainResult, TrainMetrics, log_train_metrics
from od_platform.common.config_log import log_effective_config, log_override_chains
from od_platform.common.system_utils import log_device_info
from od_platform.runtime_config import YOLOTrainConfig, build_train_config
from od_platform.training.archive import archive_checkpoints

logger = logging.getLogger(__name__)


class TrainService:
    """训练服务编排器"""
    
    def __init__(self):
        """初始化训练服务"""
        pass
    
    def train(
        self,
        config: YOLOTrainConfig,
        *,
        skip_validate: bool = False,
        archive: bool = True,
    ) -> TrainResult:
        """
        执行训练
        
        Args:
            config: 训练配置
            skip_validate: 是否跳过数据验证
            archive: 是否归档权重
            
        Returns:
            训练结果
        """
        try:
            return self._train_impl(config, skip_validate, archive)
        except Exception as e:
            logger.error(f"训练异常: {e}", exc_info=True)
            return TrainResult(
                success=False,
                error=str(e),
            )
    
    def _train_impl(
        self,
        config: YOLOTrainConfig,
        skip_validate: bool = False,
        archive: bool = True,
    ) -> TrainResult:
        """训练实现"""
        # 阶段1: 配置日志
        logger.info("阶段1: 配置日志")
        log_effective_config(config, logger)
        log_device_info(logger)
        
        # 阶段2: 解析路径
        logger.info("阶段2: 解析路径")
        model_path = resolve_model_path(config.model)
        dataset_path = resolve_dataset_path(config.data)
        
        if not dataset_path.exists():
            return TrainResult(
                success=False,
                error=f"数据集配置不存在: {dataset_path}",
            )
        
        # 阶段3: 数据验证（可选）
        if not skip_validate:
            logger.info("阶段3: 数据验证")
            try:
                from od_platform.validate_dataset import validate_dataset, ValidationOptions
                report = validate_dataset(
                    yaml_path=dataset_path,
                    task_type=config.task,
                    options=ValidationOptions(check_images=False),
                )
                if report.exit_code == 2:  # ERROR
                    return TrainResult(
                        success=False,
                        error=f"数据验证失败: {report.overall_severity}",
                    )
            except Exception as e:
                logger.warning(f"数据验证跳过: {e}")
        
        # 阶段4: 准备训练目录
        logger.info("阶段4: 准备训练目录")
        run_name = config.name or f"train-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        save_dir = RUNS_DIR / "training" / run_name
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 阶段5: 执行训练
        logger.info("阶段5: 执行训练")
        try:
            from ultralytics import YOLO
            
            # 加载模型
            model = YOLO(str(model_path))
            
            # 准备训练参数
            train_args = config.to_ultralytics_kwargs()
            train_args['data'] = str(dataset_path)
            train_args['project'] = str(RUNS_DIR / "training")
            train_args['name'] = run_name
            train_args['exist_ok'] = True
            
            # 执行训练
            results = model.train(**train_args)
            
            # 获取实际保存目录
            actual_save_dir = Path(results.save_dir) if hasattr(results, 'save_dir') else save_dir
            
        except Exception as e:
            return TrainResult(
                success=False,
                error=f"训练执行失败: {e}",
            )
        
        # 阶段6: 提取指标
        logger.info("阶段6: 提取指标")
        metrics = TrainMetrics.from_ultralytics(results)
        log_train_metrics(metrics, logger)
        
        # 阶段7: 归档权重
        best_weights = None
        last_weights = None
        if archive:
            logger.info("阶段7: 归档权重")
            archive_result = archive_checkpoints(actual_save_dir, config.experiment_name)
            best_weights = archive_result.get("best_weights")
            last_weights = archive_result.get("last_weights")
        
        # 阶段8: 审计快照
        logger.info("阶段8: 审计快照")
        audit_data = {
            "timestamp": datetime.now().isoformat(),
            "config": config.to_audit_snapshot(),
            "result": {
                "success": True,
                "save_dir": str(actual_save_dir),
                "best_weights": str(best_weights) if best_weights else None,
                "last_weights": str(last_weights) if last_weights else None,
            },
        }
        
        audit_path = actual_save_dir / "odp_audit.json"
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(audit_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"审计快照已保存: {audit_path}")
        
        return TrainResult(
            success=True,
            save_dir=actual_save_dir,
            metrics=metrics,
            best_weights=best_weights,
            last_weights=last_weights,
            config_snapshot=config.to_audit_snapshot(),
        )


def train_yolo(
    yaml_path: str | Path | None = None,
    cli_args: Any = None,
    **kwargs,
) -> TrainResult:
    """
    便捷训练函数
    
    Args:
        yaml_path: YAML配置文件路径
        cli_args: CLI参数
        **kwargs: 额外配置参数
        
    Returns:
        训练结果
    """
    # 构建配置
    if yaml_path is not None:
        yaml_path = Path(yaml_path)
    else:
        yaml_path = None
    
    config, merger = build_train_config(yaml_path=yaml_path, cli_args=cli_args)
    
    # 应用额外参数
    for key, value in kwargs.items():
        if hasattr(config, key) and value is not None:
            setattr(config, key, value)
    
    # 执行训练
    service = TrainService()
    return service.train(config)
