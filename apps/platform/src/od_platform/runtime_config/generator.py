"""
YAML模板生成器

从Pydantic字段反射生成自解释YAML模板。
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from od_platform.runtime_config.registry import get_config_entry


def _format_value(value: Any) -> str:
    """格式化值为YAML格式"""
    if value is None:
        return ""
    elif isinstance(value, bool):
        return "true" if value else "false"
    elif isinstance(value, str):
        return f'"{value}"'
    elif isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        return str(list(value))
    else:
        return str(value)


class ConfigGenerator:
    """配置生成器"""
    
    def __init__(self, config_class: type):
        """
        初始化生成器
        
        Args:
            config_class: Pydantic配置类
        """
        self.config_class = config_class
    
    def generate(
        self,
        output_path: Path,
        overwrite: bool = False,
        backup: bool = True,
    ) -> Path:
        """
        生成YAML模板
        
        Args:
            output_path: 输出路径
            overwrite: 是否覆盖已有文件
            backup: 覆盖时是否备份
            
        Returns:
            生成的文件路径
        """
        # 检查文件是否存在
        if output_path.exists() and not overwrite:
            print(f"文件已存在，跳过生成: {output_path}")
            return output_path
        
        # 备份已有文件
        if output_path.exists() and backup:
            backup_path = output_path.with_suffix(f".yaml.{datetime.now().strftime('%Y%m%d%H%M%S')}.bak")
            shutil.copy2(output_path, backup_path)
            print(f"已备份: {backup_path}")
        
        # 确保目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 生成YAML内容
        content = self._generate_content()
        
        # 写入文件
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        
        print(f"已生成配置模板: {output_path}")
        return output_path
    
    def _generate_content(self) -> str:
        """生成YAML内容"""
        lines = []
        
        # 添加文件头
        lines.append(f"# {self.config_class.__name__} 配置文件")
        lines.append(f"# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("# 使用 odp-gen-config 命令重新生成")
        lines.append("")
        
        # 获取字段分组
        temp_instance = self.config_class()
        field_groups = temp_instance.get_field_groups()
        
        # 按分组生成
        for group_name, field_names in field_groups.items():
            lines.append(f"# {group_name}")
            lines.append("")
            
            for field_name in field_names:
                field_info = self.config_class.model_fields.get(field_name)
                if field_info is None:
                    continue
                
                # 获取字段元数据
                json_schema_extra = field_info.json_schema_extra or {}
                yaml_comment = json_schema_extra.get("yaml_comment", "")
                examples = json_schema_extra.get("examples", [])
                tips = json_schema_extra.get("tips", [])
                
                # 添加注释
                if yaml_comment:
                    lines.append(f"# {yaml_comment}")
                
                if examples:
                    for example in examples:
                        lines.append(f"# 示例: {example}")
                
                if tips:
                    for tip in tips:
                        lines.append(f"# 提示: {tip}")
                
                # 添加字段
                value = _format_value(field_info.default)
                if value:
                    lines.append(f"{field_name}: {value}")
                else:
                    lines.append(f"{field_name}:")
                
                lines.append("")
        
        return "\n".join(lines)


def main() -> int:
    """CLI入口"""
    parser = argparse.ArgumentParser(
        prog="odp-gen-config",
        description="生成运行配置YAML模板",
    )
    
    parser.add_argument(
        "config_type",
        choices=["train", "val", "infer"],
        help="配置类型",
    )
    
    parser.add_argument(
        "-o", "--output",
        help="输出路径（默认: configs/runtime/{config_type}.yaml）",
    )
    
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有文件",
    )
    
    args = parser.parse_args()
    
    try:
        # 获取配置类
        config_class, description = get_config_entry(args.config_type)
        
        # 确定输出路径
        if args.output:
            output_path = Path(args.output)
        else:
            # 使用默认路径
            from od_platform.common.paths import RUNTIME_CONFIGS_DIR
            output_path = RUNTIME_CONFIGS_DIR / f"{args.config_type}.yaml"
        
        # 生成配置
        generator = ConfigGenerator(config_class)
        generator.generate(output_path, overwrite=args.overwrite)
        
        return 0
        
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
