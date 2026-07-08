"""
模型归档

将训练产出的权重归档到models/trained目录。
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from od_platform.common.paths import TRAINED_MODELS_DIR


def _sha256_file(file_path: Path) -> str:
    """计算文件的SHA256哈希值"""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def archive_checkpoints(
    save_dir: Path,
    run_name: str,
    *,
    config: Any = None,
    metrics: Any = None,
) -> dict[str, Any]:
    """
    归档训练检查点
    
    Args:
        save_dir: 训练保存目录
        run_name: 运行名称
        config: 训练配置（可选）
        metrics: 训练指标（可选）
        
    Returns:
        归档结果字典
    """
    result: dict[str, Any] = {
        "best_weights": None,
        "last_weights": None,
        "manifest": None,
    }
    
    # 确保目标目录存在
    archive_dir = TRAINED_MODELS_DIR / run_name
    archive_dir.mkdir(parents=True, exist_ok=True)
    
    # 归档权重文件
    weights_dir = save_dir / "weights"
    
    # 归档 best weights
    best_src = weights_dir / "best.pt"
    if best_src.exists():
        best_dst = archive_dir / f"{run_name}-best.pt"
        shutil.copy2(best_src, best_dst)
        result["best_weights"] = best_dst
    
    # 归档 last weights
    last_src = weights_dir / "last.pt"
    if last_src.exists():
        last_dst = archive_dir / f"{run_name}-last.pt"
        shutil.copy2(last_src, last_dst)
        result["last_weights"] = last_dst
    
    # 生成 manifest.json
    manifest = _build_manifest(
        save_dir=save_dir,
        run_name=run_name,
        archive_dir=archive_dir,
        config=config,
        metrics=metrics,
        best_weights=result["best_weights"],
        last_weights=result["last_weights"],
    )
    
    manifest_path = archive_dir / "manifest.json"
    try:
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        result["manifest"] = manifest
    except OSError:
        pass
    
    return result


def _build_manifest(
    save_dir: Path,
    run_name: str,
    archive_dir: Path,
    config: Any,
    metrics: Any,
    best_weights: Path | None,
    last_weights: Path | None,
) -> dict[str, Any]:
    """构建归档清单"""
    import platform
    import getpass
    
    # 计算权重文件的SHA256
    weights_info = {}
    for name, path in [("best", best_weights), ("last", last_weights)]:
        if path and path.exists():
            weights_info[name] = {
                "path": str(path),
                "sha256": _sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    
    # 构建清单
    manifest = {
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(),
        "user": getpass.getuser(),
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "weights": weights_info,
        "config": config.to_audit_snapshot() if config and hasattr(config, 'to_audit_snapshot') else None,
        "metrics": metrics.to_dict() if metrics and hasattr(metrics, 'to_dict') else None,
    }
    
    return manifest
