"""
配置日志工具

提供配置参数信息的打印功能。
"""

from __future__ import annotations

from typing import Any

from od_platform.common.string_utils import format_table_row, format_table_separator


def log_effective_config(config: Any, logger: Any = None) -> None:
    """
    打印有效配置
    
    Args:
        config: 配置实例
        logger: logger实例
    """
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("有效配置:")
    logger.info("-" * 60)
    
    groups = config.get_field_groups()
    for group_name, field_names in groups.items():
        logger.info(f"  {group_name}:")
        for field_name in field_names:
            value = getattr(config, field_name, None)
            if value is not None:
                logger.info(f"    {field_name}: {value}")
    
    logger.info("=" * 60)


def log_override_chains(metadata: dict[str, Any], logger: Any = None) -> None:
    """
    打印配置覆盖链
    
    Args:
        metadata: 元数据字典
        logger: logger实例
    """
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    if not metadata:
        return
    
    logger.info("配置覆盖链:")
    logger.info("-" * 60)
    
    for key, meta in sorted(metadata.items()):
        if hasattr(meta, 'chain_str'):
            chain = meta.chain_str()
            if "(" in chain:  # 只显示有覆盖的字段
                logger.info(f"  {key}: {chain}")
    
    logger.info("-" * 60)
