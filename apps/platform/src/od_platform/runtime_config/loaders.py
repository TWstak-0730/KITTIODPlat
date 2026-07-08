"""
配置加载器

提供YAML和CLI配置加载功能。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def drop_none(d: dict[str, Any]) -> dict[str, Any]:
    """移除值为None的键"""
    return {k: v for k, v in d.items() if v is not None}


class YAMLLoader:
    """YAML配置加载器"""
    
    @staticmethod
    def load(yaml_path: Path | str) -> dict[str, Any]:
        """
        加载YAML配置文件
        
        Args:
            yaml_path: YAML文件路径
            
        Returns:
            配置字典
            
        Raises:
            FileNotFoundError: 文件不存在
            yaml.YAMLError: YAML格式错误
        """
        if isinstance(yaml_path, str):
            yaml_path = Path(yaml_path)
        
        if not yaml_path.exists():
            raise FileNotFoundError(
                f"YAML 配置文件不存在: {yaml_path}\n"
                f"请使用 odp-gen-config 命令生成配置文件"
            )
        
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"YAML 格式错误: {e}")
        
        if data is None:
            return {}
        
        if not isinstance(data, dict):
            raise ValueError(f"YAML 根节点必须是字典，当前: {type(data)}")
        
        return drop_none(data)


class CLILoader:
    """CLI参数加载器"""
    
    @staticmethod
    def load(namespace: Any) -> dict[str, Any]:
        """
        从argparse Namespace加载配置
        
        Args:
            namespace: argparse.Namespace对象
            
        Returns:
            配置字典
        """
        if namespace is None:
            return {}
        
        # 转换为字典
        if hasattr(namespace, "__dict__"):
            d = vars(namespace)
        else:
            d = dict(namespace)
        
        return drop_none(d)
