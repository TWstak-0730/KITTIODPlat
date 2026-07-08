"""
运行配置基类

提供所有配置类共享的字段和验证。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class BaseConfig(BaseModel):
    """基础配置类"""
    
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )
    
    # 框架内部字段（不传递给ultralytics）
    FRAMEWORK_ONLY_FIELDS: ClassVar[set[str]] = {"verbose"}
    
    # 核心参数
    model: str | None = None
    data: str | None = None
    
    # 输入配置
    batch: int | float = 16
    imgsz: int = 640
    workers: int = 8
    cache: bool | str = False
    rect: bool = False
    
    # 设备配置
    device: int | str | list | None = None
    amp: bool = True
    
    # 输出配置
    project: str | None = None
    name: str | None = None
    exist_ok: bool = False
    save: bool = True
    
    # 基础设置
    verbose: bool = True
    seed: int = 0
    deterministic: bool = True
    
    @field_validator("batch", mode="before")
    @classmethod
    def _validate_batch(cls, v: Any) -> int | float:
        """验证batch参数"""
        if isinstance(v, bool):
            raise ValueError("batch 不能是 bool 类型")
        if isinstance(v, (int, float)):
            if v <= 0:
                raise ValueError(f"batch 必须大于 0，当前: {v}")
            return v
        raise ValueError(f"batch 必须是数字，当前: {type(v)}")
    
    @field_validator("imgsz", mode="before")
    @classmethod
    def _validate_imgsz(cls, v: Any) -> int:
        """验证imgsz参数"""
        if isinstance(v, bool):
            raise ValueError("imgsz 不能是 bool 类型")
        if isinstance(v, int):
            if v < 32:
                raise ValueError(f"imgsz 必须 >= 32，当前: {v}")
            return v
        raise ValueError(f"imgsz 必须是整数，当前: {type(v)}")
    
    @field_validator("workers", mode="before")
    @classmethod
    def _validate_workers(cls, v: Any) -> int:
        """验证workers参数"""
        if isinstance(v, bool):
            raise ValueError("workers 不能是 bool 类型")
        if isinstance(v, int):
            if v < 0:
                raise ValueError(f"workers 必须 >= 0，当前: {v}")
            return v
        raise ValueError(f"workers 必须是整数，当前: {type(v)}")
    
    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, v: Any) -> int:
        """验证seed参数"""
        if isinstance(v, bool):
            raise ValueError("seed 不能是 bool 类型")
        if isinstance(v, int):
            if v < 0:
                raise ValueError(f"seed 必须 >= 0，当前: {v}")
            return v
        raise ValueError(f"seed 必须是整数，当前: {type(v)}")
    
    def to_ultralytics_kwargs(self) -> dict[str, Any]:
        """转换为ultralytics兼容的参数字典"""
        kwargs = {}
        for field_name, field_value in self.model_dump().items():
            if field_name in self.FRAMEWORK_ONLY_FIELDS:
                continue
            if field_value is not None:
                kwargs[field_name] = field_value
        return kwargs
    
    def to_audit_snapshot(self) -> dict[str, Any]:
        """生成审计快照"""
        return {
            "config_class": self.__class__.__name__,
            "timestamp": datetime.now().isoformat(),
            "values": self.model_dump(),
        }
    
    @classmethod
    def from_audit_snapshot(cls, snapshot: dict[str, Any]) -> "BaseConfig":
        """从审计快照恢复配置"""
        return cls(**snapshot["values"])
    
    def mask_sensitive_dump(self) -> dict[str, Any]:
        """导出配置时掩码敏感字段"""
        result = {}
        for field_name, field_value in self.model_dump().items():
            if field_name in ("data", "project"):
                result[field_name] = "***" if field_value else None
            else:
                result[field_name] = field_value
        return result
    
    def get_field_groups(self) -> dict[str, list[str]]:
        """获取字段分组"""
        return {
            "核心参数": ["model", "data"],
            "输入配置": ["batch", "imgsz", "workers", "cache", "rect"],
            "设备配置": ["device", "amp"],
            "输出配置": ["project", "name", "exist_ok", "save"],
            "基础设置": ["verbose", "seed", "deterministic"],
        }
    
    def get_field_metadata(self, field_name: str) -> dict[str, Any]:
        """获取字段元数据"""
        field_info = self.model_fields.get(field_name)
        if field_info is None:
            return {}
        
        json_schema_extra = field_info.json_schema_extra or {}
        return {
            "group": json_schema_extra.get("group", ""),
            "examples": json_schema_extra.get("examples", []),
            "tips": json_schema_extra.get("tips", []),
            "yaml_comment": json_schema_extra.get("yaml_comment", ""),
        }
