"""
配置合并器

提供多源配置合并和溯源功能。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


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
    """配置合并器（有状态实例）"""
    
    def __init__(self):
        """初始化合并器"""
        self._metadata: dict[str, ConfigMetadata] = {}
        self._last_config_class: type | None = None
        self._overridden_keys: set[str] = set()
    
    def preview(
        self,
        config_class: type[BaseModel],
        sources: list[tuple[ConfigSource, dict[str, Any]]],
    ) -> dict[str, Any]:
        """
        预览合并结果（不构建实例）
        
        Args:
            config_class: Pydantic配置类
            sources: 配置源列表
            
        Returns:
            合并后的字典
        """
        defaults = self._extract_defaults(config_class)
        merged = dict(defaults)
        
        for source, config_dict in sources:
            for key, value in config_dict.items():
                if value is not None:
                    merged[key] = value
        
        return merged
    
    def merge(
        self,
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
        defaults = self._extract_defaults(config_class)
        
        # 2. 初始化元数据
        self._metadata = {}
        self._last_config_class = config_class
        self._overridden_keys = set()
        
        # 3. 记录默认值来源
        for key, value in defaults.items():
            self._metadata[key] = ConfigMetadata(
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
                old_metadata = self._metadata.get(key)
                if old_metadata is not None:
                    old_metadata.overridden_from = ConfigMetadata(
                        key=key,
                        value=merged.get(key),
                        source=old_metadata.source,
                    )
                
                # 更新值
                merged[key] = value
                self._metadata[key] = ConfigMetadata(
                    key=key,
                    value=value,
                    source=source,
                )
                self._overridden_keys.add(key)
        
        # 5. 创建配置实例
        try:
            config = config_class(**merged)
        except Exception as e:
            raise ValueError(f"配置验证失败: {e}")
        
        return config, self._metadata
    
    def get_metadata(self, key: str) -> ConfigMetadata | None:
        """获取指定字段的元数据"""
        return self._metadata.get(key)
    
    def get_source_report(self) -> str:
        """获取来源报告"""
        lines = ["字段来源报告:"]
        lines.append("-" * 50)
        
        for key, meta in sorted(self._metadata.items()):
            source = meta.source_label
            value = meta.value
            lines.append(f"  {key}: {value} ({source})")
        
        return "\n".join(lines)
    
    def get_override_report(self) -> str:
        """获取覆盖报告"""
        lines = ["字段覆盖报告:"]
        lines.append("-" * 50)
        
        for key in sorted(self._overridden_keys):
            meta = self._metadata.get(key)
            if meta:
                chain = meta.chain_str()
                lines.append(f"  {key}: {chain}")
        
        return "\n".join(lines)
    
    def to_audit_log(self) -> dict[str, Any]:
        """生成审计日志"""
        return {
            "timestamp": datetime.now().isoformat(),
            "config_class": self._last_config_class.__name__ if self._last_config_class else None,
            "overridden_keys": list(self._overridden_keys),
            "metadata": {
                key: {
                    "value": meta.value,
                    "source": meta.source_label,
                    "chain": meta.chain_str(),
                }
                for key, meta in self._metadata.items()
            },
        }
    
    @staticmethod
    def _extract_defaults(config_class: type[BaseModel]) -> dict[str, Any]:
        """从Pydantic字段反射提取默认值"""
        defaults = {}
        for field_name, field_info in config_class.model_fields.items():
            if field_info.is_required():
                continue
            if field_info.default is not None and not callable(field_info.default):
                defaults[field_name] = field_info.default
        return defaults
