"""
配置构建API

提供统一的配置构建入口。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from od_platform.runtime_config.train import YOLOTrainConfig
from od_platform.runtime_config.val import YOLOValConfig
from od_platform.runtime_config.infer import YOLOInferConfig
from od_platform.runtime_config.loaders import YAMLLoader, CLILoader
from od_platform.runtime_config.merger import ConfigMerger, ConfigSource


def _build_config(
    config_class: type,
    yaml_path: Path | None = None,
    cli_args: Any = None,
    dry_run: bool = False,
) -> tuple[Any, ConfigMerger]:
    """
    构建配置
    
    Args:
        config_class: 配置类
        yaml_path: YAML配置文件路径
        cli_args: CLI参数
        dry_run: 是否为预览模式
        
    Returns:
        (配置实例或None, 合并器)
    """
    merger = ConfigMerger()
    sources = []
    
    # 加载YAML配置
    if yaml_path is not None:
        try:
            yaml_dict = YAMLLoader.load(yaml_path)
            if yaml_dict:
                sources.append((ConfigSource.YAML, yaml_dict))
        except FileNotFoundError:
            pass  # YAML文件不存在时不报错，使用默认值
    
    # 加载CLI配置
    if cli_args is not None:
        cli_dict = CLILoader.load(cli_args)
        if cli_dict:
            sources.append((ConfigSource.CLI, cli_dict))
    
    if dry_run:
        # 预览模式：返回合并后的字典
        merged = merger.preview(config_class, sources)
        return None, merger
    
    # 正常模式：合并配置
    if sources:
        config, metadata = merger.merge(config_class, sources)
        return config, merger
    else:
        # 只使用默认值
        config = config_class()
        return config, merger


def build_train_config(
    yaml_path: Path | None = None,
    cli_args: Any = None,
    dry_run: bool = False,
) -> tuple[YOLOTrainConfig | None, ConfigMerger]:
    """构建训练配置"""
    return _build_config(YOLOTrainConfig, yaml_path, cli_args, dry_run)


def build_val_config(
    yaml_path: Path | None = None,
    cli_args: Any = None,
    dry_run: bool = False,
) -> tuple[YOLOValConfig | None, ConfigMerger]:
    """构建验证配置"""
    return _build_config(YOLOValConfig, yaml_path, cli_args, dry_run)


def build_infer_config(
    yaml_path: Path | None = None,
    cli_args: Any = None,
    dry_run: bool = False,
) -> tuple[YOLOInferConfig | None, ConfigMerger]:
    """构建推理配置"""
    return _build_config(YOLOInferConfig, yaml_path, cli_args, dry_run)
