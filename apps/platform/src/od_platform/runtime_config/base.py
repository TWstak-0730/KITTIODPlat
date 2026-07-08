"""
运行配置基类

提供所有配置类共享的字段和验证。
"""

from __future__ import annotations

import warnings
from datetime import datetime
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator


class BaseConfig(BaseModel):
    """基础配置类"""
    
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )
    
    # 框架内部字段（不传递给ultralytics）
    FRAMEWORK_ONLY_FIELDS: ClassVar[set[str]] = {"verbose"}
    
    # 敏感字段标记
    SENSITIVE_FIELDS: ClassVar[set[str]] = set()
    
    # 核心参数
    model: str | None = Field(
        default=None,
        description="模型路径",
        json_schema_extra={
            "group": "核心参数",
            "yaml_comment": "模型路径（.pt文件）",
        },
    )
    
    data: str | None = Field(
        default=None,
        description="数据集配置路径",
        json_schema_extra={
            "group": "核心参数",
            "yaml_comment": "数据集配置路径（.yaml文件）",
            "sensitive": True,
        },
    )
    
    # 输入配置
    batch: int | float = Field(
        default=16,
        description="批大小",
        json_schema_extra={
            "group": "输入配置",
            "yaml_comment": "批大小（-1为自动批，0-1为显存利用率）",
            "examples": ["16", "-1", "0.5"],
        },
    )
    
    imgsz: int = Field(
        default=640,
        description="输入图像尺寸",
        ge=32,
        json_schema_extra={
            "group": "输入配置",
            "yaml_comment": "输入图像尺寸（必须>=32）",
            "examples": ["640", "1280"],
        },
    )
    
    workers: int = Field(
        default=8,
        description="数据加载线程数",
        ge=0,
        json_schema_extra={
            "group": "输入配置",
            "yaml_comment": "数据加载线程数",
        },
    )
    
    cache: bool | str = Field(
        default=False,
        description="缓存选项",
        json_schema_extra={
            "group": "输入配置",
            "yaml_comment": "缓存选项（true/false/ram/disk）",
            "examples": ["true", "ram", "disk"],
        },
    )
    
    rect: bool = Field(
        default=False,
        description="矩形训练",
        json_schema_extra={
            "group": "输入配置",
            "yaml_comment": "矩形训练（减少填充）",
        },
    )
    
    # 设备配置
    device: int | str | list | None = Field(
        default=None,
        description="设备",
        json_schema_extra={
            "group": "设备配置",
            "yaml_comment": "设备（cpu/0/0,1/cuda）",
            "examples": ["cpu", "0", "0,1"],
        },
    )
    
    amp: bool = Field(
        default=True,
        description="自动混合精度",
        json_schema_extra={
            "group": "设备配置",
            "yaml_comment": "自动混合精度训练",
        },
    )
    
    # 输出配置
    project: str | None = Field(
        default=None,
        description="项目目录",
        json_schema_extra={
            "group": "输出配置",
            "yaml_comment": "项目目录",
            "sensitive": True,
        },
    )
    
    name: str | None = Field(
        default=None,
        description="实验名称",
        json_schema_extra={
            "group": "输出配置",
            "yaml_comment": "实验名称",
        },
    )
    
    exist_ok: bool = Field(
        default=False,
        description="覆盖已有实验",
        json_schema_extra={
            "group": "输出配置",
            "yaml_comment": "覆盖已有实验目录",
        },
    )
    
    save: bool = Field(
        default=True,
        description="保存训练结果",
        json_schema_extra={
            "group": "输出配置",
            "yaml_comment": "保存训练结果",
        },
    )
    
    # 基础设置
    verbose: bool = Field(
        default=True,
        description="详细输出",
        json_schema_extra={
            "group": "基础设置",
            "yaml_comment": "详细输出",
        },
    )
    
    seed: int = Field(
        default=0,
        description="随机种子",
        ge=0,
        json_schema_extra={
            "group": "基础设置",
            "yaml_comment": "随机种子（0为随机）",
        },
    )
    
    deterministic: bool = Field(
        default=True,
        description="确定性训练",
        json_schema_extra={
            "group": "基础设置",
            "yaml_comment": "确定性训练（可复现）",
        },
    )
    
    @field_validator("batch", mode="before")
    @classmethod
    def _validate_batch(cls, v: Any) -> int | float:
        """验证batch参数"""
        if isinstance(v, bool):
            raise TypeError("batch 不能是 bool 类型")
        
        if isinstance(v, (int, float)):
            # -1 表示自动批
            if v == -1:
                return v
            # int 必须 >= 1
            if isinstance(v, int) and v < 1:
                raise ValueError(f"batch(int) 必须 >= 1 或 == -1，当前: {v}")
            # float 必须在 (0, 1] 范围
            if isinstance(v, float) and not (0 < v <= 1):
                raise ValueError(f"batch(float) 必须在 (0, 1] 范围，当前: {v}")
            return v
        
        raise ValueError(f"batch 必须是数字，当前: {type(v)}")
    
    @field_validator("imgsz", mode="before")
    @classmethod
    def _validate_imgsz(cls, v: Any) -> int:
        """验证imgsz参数"""
        if isinstance(v, bool):
            raise TypeError("imgsz 不能是 bool 类型")
        if isinstance(v, int):
            if v < 32:
                raise ValueError(f"imgsz 必须 >= 32，当前: {v}")
            if v % 32 != 0:
                warnings.warn(
                    f"imgsz={v} 不是 32 的倍数，可能导致性能下降",
                    UserWarning,
                    stacklevel=2,
                )
            return v
        raise ValueError(f"imgsz 必须是整数，当前: {type(v)}")
    
    @field_validator("cache", mode="before")
    @classmethod
    def _validate_cache(cls, v: Any) -> bool | str:
        """验证cache参数"""
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            v_lower = v.strip().lower()
            if v_lower in ("ram", "disk"):
                return v_lower
            raise ValueError(f"cache 字符串必须是 'ram' 或 'disk'，当前: {v}")
        raise ValueError(f"cache 必须是 bool 或 str，当前: {type(v)}")
    
    @field_validator("device", mode="before")
    @classmethod
    def _validate_device(cls, v: Any) -> int | str | list | None:
        """验证device参数"""
        if v is None:
            return v
        if isinstance(v, (int, str)):
            if isinstance(v, str):
                v = v.strip()
            return v
        if isinstance(v, list):
            return [str(item).strip() if isinstance(item, str) else item for item in v]
        raise ValueError(f"device 类型无效，当前: {type(v)}")
    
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
            "config_module": self.__class__.__module__,
            "frozen_at": datetime.now().isoformat(timespec="seconds"),
            "values": self.model_dump(),
        }
    
    @classmethod
    def from_audit_snapshot(cls, snapshot: dict[str, Any]) -> "BaseConfig":
        """从审计快照恢复配置"""
        if snapshot.get("config_class") != cls.__name__:
            raise ValueError(
                f"快照配置类 {snapshot.get('config_class')} 与当前类 {cls.__name__} 不匹配。"
                f"请使用 {snapshot.get('config_class')}.from_audit_snapshot()"
            )
        return cls(**snapshot["values"])
    
    @classmethod
    def sensitive_field_names(cls) -> set[str]:
        """获取敏感字段名"""
        sensitive = set()
        for field_name, field_info in cls.model_fields.items():
            json_schema_extra = field_info.json_schema_extra or {}
            if json_schema_extra.get("sensitive", False):
                sensitive.add(field_name)
        return sensitive
    
    def mask_sensitive_dump(self) -> dict[str, Any]:
        """导出配置时掩码敏感字段"""
        sensitive_fields = self.sensitive_field_names()
        result = {}
        for field_name, field_value in self.model_dump().items():
            if field_name in sensitive_fields and field_value is not None:
                result[field_name] = "***"
            else:
                result[field_name] = field_value
        return result
    
    def get_field_groups(self) -> dict[str, list[str]]:
        """获取字段分组（从json_schema_extra动态反射）"""
        groups: dict[str, list[str]] = {}
        for field_name, field_info in self.model_fields.items():
            json_schema_extra = field_info.json_schema_extra or {}
            group = json_schema_extra.get("group", "其他")
            if group not in groups:
                groups[group] = []
            groups[group].append(field_name)
        return groups
    
    def get_field_metadata(self, field_name: str) -> dict[str, Any]:
        """获取字段元数据"""
        field_info = self.model_fields.get(field_name)
        if field_info is None:
            raise ValueError(f"未知字段: {field_name}")
        
        json_schema_extra = field_info.json_schema_extra or {}
        return {
            "group": json_schema_extra.get("group", ""),
            "description": field_info.description or "",
            "default": field_info.default,
            "examples": json_schema_extra.get("examples", []),
            "tips": json_schema_extra.get("tips", []),
            "yaml_comment": json_schema_extra.get("yaml_comment", ""),
            "sensitive": json_schema_extra.get("sensitive", False),
        }
