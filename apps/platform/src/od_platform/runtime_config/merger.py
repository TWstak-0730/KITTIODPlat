"""
配置合并器

提供多源配置合并和溯源功能。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel


class ConfigSource(str, Enum):
    """配置来源"""
    DEFAULT = "DEFAULT"
    YAML = "YAML"
    CLI = "CLI"


@dataclass
class ConfigMetadata:
    """配置元数据（链表式溯源）"""
    key: str
    value: Any
    source: ConfigSource | str
    timestamp: datetime = field(default_factory=datetime.now)
    overridden_from: "ConfigMetadata | None" = None
    
    @property
    def source_label(self) -> str:
        """来源标签"""
        if isinstance(self.source, ConfigSource):
            return self.source.value
        return str(self.source)
    
    def chain(self) -> list["ConfigMetadata"]:
        """获取完整的覆盖链"""
        result = [self]
        current = self
        while current.overridden_from is not None:
            result.append(current.overridden_from)
            current = current.overridden_from
        return result
    
    def chain_str(self) -> str:
        """获取覆盖链字符串"""
        chain = self.chain()
        parts = [f"{item.value}({item.source_label})" for item in chain]
        return " ← ".join(parts)


class ConfigMerger:
    """配置合并器"""
    
    @staticmethod
    def merge(
        config_class: type[BaseModel],
        sources: list[tuple[ConfigSource, dict[str, Any]]],
    ) -> tuple[BaseModel, dict[str, ConfigMetadata]]:
        """
        合并多源配置
        
        Args:
            config_class: Pydantic配置类
            sources: 配置源列表，按优先级从低到高排列
            
        Returns:
            (配置实例, 元数据字典)
        """
        # 1. 提取默认值
        defaults = ConfigMerger._extract_defaults(config_class)
        
        # 2. 初始化元数据
        metadata: dict[str, ConfigMetadata] = {}
        
        # 3. 记录默认值来源
        for key, value in defaults.items():
            metadata[key] = ConfigMetadata(
                key=key,
                value=value,
                source=ConfigSource.DEFAULT,
            )
        
        # 4. 合并各层配置
        merged = dict(defaults)
        
        for source, config_dict in sources:
            for key, value in config_dict.items():
                if value is None:
                    continue  # None不覆盖
                
                # 记录覆盖链
                old_metadata = metadata.get(key)
                if old_metadata is not None:
                    old_metadata.overridden_from = ConfigMetadata(
                        key=key,
                        value=merged.get(key),
                        source=old_metadata.source,
                    )
                
                # 更新值
                merged[key] = value
                metadata[key] = ConfigMetadata(
                    key=key,
                    value=value,
                    source=source,
                )
        
        # 5. 创建配置实例
        try:
            config = config_class(**merged)
        except Exception as e:
            raise ValueError(f"配置验证失败: {e}")
        
        return config, metadata
    
    @staticmethod
    def _extract_defaults(config_class: type[BaseModel]) -> dict[str, Any]:
        """从Pydantic字段反射提取默认值"""
        defaults = {}
        for field_name, field_info in config_class.model_fields.items():
            if field_info.default is not None and not callable(field_info.default):
                defaults[field_name] = field_info.default
        return defaults
