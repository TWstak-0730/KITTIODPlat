"""
推理服务

提供YOLO模型推理的完整编排功能，支持多线程流水线加速。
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

import numpy as np

from od_platform.common.config_log import log_effective_config
from od_platform.common.model_path import resolve_model_path
from od_platform.common.paths import (
    PRETRAINED_MODELS_DIR,
    ROOT_DIR,
    RUNS_DIR,
    TRAINED_MODELS_DIR,
)
from od_platform.common.system_utils import log_device_info
from od_platform.inference.cancel import CancelToken
from od_platform.inference.hooks import InferHooks
from od_platform.inference.result import InferResult, InferStats
from od_platform.inference.sinks import LocalFileSink, NullSink
from od_platform.runtime_config import build_infer_config

logger = logging.getLogger(__name__)


def _auto_detect_device() -> str:
    """
    自动检测最优设备
    
    优先级：CUDA > MPS > CPU
    
    Returns:
        设备字符串
    """
    try:
        import torch
        if torch.cuda.is_available():
            return "0"  # 使用第一个CUDA设备
    except ImportError:
        pass
    
    try:
        import torch
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    
    return "cpu"


_PREDICT_KEYS: tuple[str, ...] = (
    "conf",
    "iou",
    "imgsz",
    "max_det",
    "classes",
    "agnostic_nms",
    "augment",
    "device",
)


def _resolve_output_dir(base: Path, name: str, *, exist_ok: bool) -> Path:
    """解析输出目录"""
    base.mkdir(parents=True, exist_ok=True)
    candidate = base / name
    if exist_ok or not candidate.exists():
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    
    index = 2
    while (base / f"{name}{index}").exists():
        index += 1
    output_dir = base / f"{name}{index}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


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
    default_path = RUNTIME_CONFIGS_DIR / "infer.yaml"
    return "infer.yaml" if default_path.exists() else None


def log_infer_stats(stats: InferStats) -> None:
    """记录推理统计信息"""
    logger.info("处理帧数:   %s", stats.frames)
    logger.info("检测总数:   %s", stats.detections)
    logger.info("平均延迟:   %.2f ms/帧", stats.avg_latency_ms)
    if hasattr(stats, 'capture_fps') and stats.capture_fps > 0:
        logger.info("FPS:        捕获 %.1f | 推理 %.1f | 渲染 %.1f | 循环 %.1f",
                    stats.capture_fps, stats.infer_fps, stats.render_fps, stats.loop_fps)
    if stats.per_class:
        logger.info("各类别检测数:")
        for name, count in sorted(stats.per_class.items(), key=lambda item: -item[1]):
            logger.info("    %-20s %s", name, count)


class _FrameProcessor:
    """帧处理器"""
    
    def __init__(self, model, predict_kwargs, class_names):
        self.model = model
        self.predict_kwargs = predict_kwargs
        self.class_names = class_names
    
    def infer_batch(self, images):
        """批量推理"""
        import time
        start = time.perf_counter()
        results = self.model(images, **self.predict_kwargs)
        batch_time = time.perf_counter() - start
        
        labels_list = []
        counts = []
        for result in results:
            boxes = result.boxes
            count = 0 if boxes is None else len(boxes)
            counts.append(count)
            if count:
                labels_list.append(
                    [self.class_names[int(cls)] for cls in boxes.cls.int().cpu().tolist()]
                )
            else:
                labels_list.append([])
        
        return results, labels_list, counts, batch_time
    
    def draw(self, image, result, labels, count):
        """绘制检测结果"""
        return result.plot()


class InferService:
    """YOLO推理服务编排器"""
    
    def predict(
        self,
        yaml_path: str | Path | None = None,
        cli_args: dict[str, Any] | Namespace | None = None,
        *,
        save: bool = True,
        show: bool = False,
        output_dir: Path | None = None,
        cancel_token: CancelToken | None = None,
        batch_size: int = 16,
        warmup_frames: int = 0,
    ) -> InferResult:
        """执行推理"""
        start = datetime.now()
        actual_output_dir: Path | None = output_dir
        
        try:
            # 1. 构建配置
            config, merger = build_infer_config(
                yaml_path=_resolve_yaml_arg(yaml_path),
                cli_args=_cli_args_to_namespace(cli_args),
            )
            
            if config is None:
                raise RuntimeError("dry_run 推理配置不会执行推理")
            
            # 自动检测设备（如果未指定）
            if config.device is None:
                config.device = _auto_detect_device()
                logger.info("自动检测设备: %s", config.device)
            
            logger.info("=" * 60)
            logger.info("开始 YOLO 推理 (task=%s)", config.task)
            logger.info("=" * 60)
            
            # 2. 日志
            log_device_info(logger)
            log_effective_config(config, logger=logger)
            
            # 3. 检查输入源
            raw_source = config.source
            if raw_source is None:
                raise RuntimeError(
                    "未指定推理输入源. 请在 infer.yaml 写 source, 或用 "
                    "`odp-infer --source <图/视频/目录/摄像头号>` 传入."
                )
            
            # 4. 解析模型路径
            raw_model = config.model or "yolo11n.pt"
            model_path = resolve_model_path(
                raw_model,
                search_dirs=[TRAINED_MODELS_DIR, PRETRAINED_MODELS_DIR, ROOT_DIR],
            )
            logger.info("模型: %s", model_path)
            
            # 5. 加载模型
            from ultralytics import YOLO
            model = YOLO(str(model_path))
            class_names: list[str] = [str(name) for name in model.names.values()]
            
            # 6. 判断是否为实时源（摄像头/视频）
            source_str = str(raw_source)
            is_live = source_str.isdigit() or source_str.startswith(("rtsp://", "http://"))
            is_video = source_str.endswith((".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"))
            
            # 摄像头输入默认不保存，只显示
            if is_live:
                save = False
                show = True
                logger.info("摄像头输入模式：实时显示，不保存图片")
            
            # 7. 准备输出目录（非摄像头模式）
            if not is_live:
                run_name = config.experiment_name or config.name or "predict"
                if actual_output_dir is None:
                    actual_output_dir = _resolve_output_dir(
                        RUNS_DIR / f"{config.task}_infer",
                        run_name,
                        exist_ok=bool(getattr(config, "exist_ok", False)),
                    )
                logger.info("输出目录: %s", actual_output_dir)
            
            # 8. 准备推理参数
            predict_kwargs = {
                key: getattr(config, key)
                for key in _PREDICT_KEYS
                if getattr(config, key, None) is not None
            }
            predict_kwargs["verbose"] = False
            
            # 9. 创建处理器
            processor = _FrameProcessor(model, predict_kwargs, class_names)
            
            # 10. 使用多线程流水线（视频/摄像头模式）
            if is_live or is_video:
                logger.info("使用多线程流水线推理")
                
                from od_platform.inference.pipeline import ThreadedPipeline
                from od_platform.frame_source import create_frame_source
                
                stats = InferStats()
                
                # 确定输出sink
                if save and actual_output_dir:
                    output_sink = LocalFileSink(actual_output_dir)
                else:
                    output_sink = NullSink()
                
                # 创建流水线
                pipeline = ThreadedPipeline(
                    processor=processor,
                    source=str(raw_source),
                    output_dir=actual_output_dir,
                    output_sink=output_sink,
                    batch_size=batch_size,
                    save=save,
                    show=show,
                    show_info=True,
                    window_name="ODPlatform - YOLO Inference",
                    warmup_frames=warmup_frames,
                    hooks=InferHooks(),
                    cancel_token=cancel_token,
                )
                
                # 运行流水线
                interrupted = pipeline.run(stats)
                
                if interrupted:
                    logger.warning("推理被提前结束")
                
                # 记录统计
                logger.info("=" * 60)
                logger.info("推理完成")
                logger.info("=" * 60)
                log_infer_stats(stats)
                
                # 写审计快照
                audit_path = None
                if actual_output_dir:
                    audit_path = actual_output_dir / "odp_audit.json"
                    try:
                        audit_payload = {
                            "mode": "infer",
                            "config": config.to_audit_snapshot(),
                            "stats": stats.to_dict(),
                            "result_summary": {
                                "output_dir": str(actual_output_dir),
                                "saved": save,
                                "infer_time_sec": (datetime.now() - start).total_seconds(),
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
                
                infer_time = (datetime.now() - start).total_seconds()
                logger.info("=" * 60)
                logger.info("推理总耗时: %.2f 秒", infer_time)
                if actual_output_dir:
                    logger.info("输出目录: %s", actual_output_dir)
                logger.info("=" * 60)
                
                return InferResult(
                    success=True,
                    output_dir=actual_output_dir,
                    stats=stats.to_dict(),
                    infer_time=infer_time,
                    saved=save,
                    audit_path=audit_path,
                )
            
            # 11. 图片模式：单线程批量推理
            else:
                logger.info("使用单线程批量推理")
                
                from od_platform.frame_source import create_frame_source
                import cv2
                
                stats = InferStats()
                source = create_frame_source(str(raw_source))
                
                with source:
                    all_images = []
                    
                    for frame in source:
                        if cancel_token and cancel_token.is_requested():
                            logger.warning("推理被取消")
                            break
                        
                        all_images.append(frame.image)
                        stats.frames += 1
                        
                        # 批量推理
                        if len(all_images) >= batch_size:
                            results, labels_list, counts, batch_time = processor.infer_batch(all_images)
                            stats.infer_time_sec += batch_time
                            
                            for i, (result, labels, count) in enumerate(zip(results, labels_list, counts)):
                                stats.detections += count
                                for label in labels:
                                    stats.per_class[label] = stats.per_class.get(label, 0) + 1
                                
                                # 保存结果
                                if save and actual_output_dir:
                                    save_path = actual_output_dir / f"result_{stats.frames - len(all_images) + i:06d}.jpg"
                                    annotated = result.plot()
                                    cv2.imwrite(str(save_path), annotated)
                            
                            all_images = []
                
                # 处理剩余图片
                if all_images:
                    results, labels_list, counts, batch_time = processor.infer_batch(all_images)
                    stats.infer_time_sec += batch_time
                    
                    for i, (result, labels, count) in enumerate(zip(results, labels_list, counts)):
                        stats.detections += count
                        for label in labels:
                            stats.per_class[label] = stats.per_class.get(label, 0) + 1
                        
                        if save and actual_output_dir:
                            save_path = actual_output_dir / f"result_{stats.frames - len(all_images) + i:06d}.jpg"
                            annotated = result.plot()
                            cv2.imwrite(str(save_path), annotated)
                
                # 记录统计
                logger.info("=" * 60)
                logger.info("推理完成")
                logger.info("=" * 60)
                log_infer_stats(stats)
                
                # 写审计快照
                audit_path = None
                if actual_output_dir:
                    audit_path = actual_output_dir / "odp_audit.json"
                    try:
                        audit_payload = {
                            "mode": "infer",
                            "config": config.to_audit_snapshot(),
                            "stats": stats.to_dict(),
                            "result_summary": {
                                "output_dir": str(actual_output_dir),
                                "saved": save,
                                "infer_time_sec": (datetime.now() - start).total_seconds(),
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
                
                infer_time = (datetime.now() - start).total_seconds()
                logger.info("=" * 60)
                logger.info("推理总耗时: %.2f 秒", infer_time)
                if actual_output_dir:
                    logger.info("输出目录: %s", actual_output_dir)
                logger.info("=" * 60)
                
                return InferResult(
                    success=True,
                    output_dir=actual_output_dir,
                    stats=stats.to_dict(),
                    infer_time=infer_time,
                    saved=save,
                    audit_path=audit_path,
                )
            
        except Exception as exc:
            logger.error("推理失败: %s", exc, exc_info=True)
            infer_time = (datetime.now() - start).total_seconds()
            
            # 关闭显示窗口
            try:
                import cv2
                cv2.destroyAllWindows()
            except:
                pass
            
            return InferResult(
                success=False,
                output_dir=actual_output_dir or Path("unknown"),
                stats={},
                infer_time=infer_time,
                error=str(exc),
            )


def infer_yolo(
    yaml_path: str | Path | None = None,
    cli_args: dict[str, Any] | Namespace | None = None,
    *,
    save: bool = True,
    show: bool = False,
    output_dir: Path | None = None,
    batch_size: int = 16,
) -> InferResult:
    """便捷推理函数"""
    return InferService().predict(
        yaml_path=yaml_path,
        cli_args=cli_args,
        save=save,
        show=show,
        output_dir=output_dir,
        batch_size=batch_size,
    )
