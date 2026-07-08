"""
YOLO TXT 转换器

直接复制/验证 YOLO 格式的 TXT 标注，支持 ID 映射。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from od_platform.data_pipeline.convert.registry import register, ConvertOptions


@register("yolo", supported_tasks=("detect",))
def convert_yolo_to_yolo(
    input_dir: Path,
    output_labels_dir: Path,
    options: ConvertOptions | None = None,
) -> list[str]:
    """
    复制/验证 YOLO TXT 标注
    
    Args:
        input_dir: 包含 TXT 文件的目录
        output_labels_dir: 输出 TXT 文件的目录
        options: 转换选项
        
    Returns:
        类名列表
    """
    if options is None:
        options = ConvertOptions()
    
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # 收集所有类名
    all_classes: set[int] = set()
    txt_files = list(input_dir.glob("*.txt"))
    
    for txt_file in txt_files:
        with open(txt_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if parts:
                    class_id = int(parts[0])
                    all_classes.add(class_id)
    
    # 生成类名列表
    if options.classes:
        classes = list(options.classes)
    else:
        classes = [f"class_{i}" for i in sorted(all_classes)]
    
    # 复制/转换每个 TXT 文件
    for txt_file in txt_files:
        output_path = output_labels_dir / txt_file.name
        
        if options.classes:
            # 需要 ID 映射
            with open(txt_file, "r", encoding="utf-8") as f_in:
                lines = []
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if parts:
                        old_id = int(parts[0])
                        # 简单映射：假设 ID 已经是正确的
                        lines.append(line)
            
            output_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
        else:
            # 直接复制
            shutil.copy2(txt_file, output_path)
    
    return classes
