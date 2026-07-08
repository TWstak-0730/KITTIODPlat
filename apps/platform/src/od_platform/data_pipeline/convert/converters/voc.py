"""
Pascal VOC XML 转换器

将 Pascal VOC 格式的 XML 标注转换为 YOLO 格式的 TXT 标注。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from od_platform.data_pipeline.convert.registry import register, ConvertOptions


def _parse_voc_xml(xml_path: Path) -> dict:
    """解析 VOC XML 文件"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)
    
    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        
        # 转换为 YOLO 格式 (center_x, center_y, width, height) 归一化
        x_center = (xmin + xmax) / 2.0 / width
        y_center = (ymin + ymax) / 2.0 / height
        w = (xmax - xmin) / width
        h = (ymax - ymin) / height
        
        objects.append({
            "name": name,
            "bbox": [x_center, y_center, w, h],
        })
    
    return {
        "width": width,
        "height": height,
        "objects": objects,
    }


@register("pascal_voc", supported_tasks=("detect",))
@register("voc", supported_tasks=("detect",))
@register("xml", supported_tasks=("detect",))
def convert_voc_to_yolo(
    input_dir: Path,
    output_labels_dir: Path,
    options: ConvertOptions | None = None,
) -> list[str]:
    """
    将 Pascal VOC XML 标注转换为 YOLO TXT 标注
    
    Args:
        input_dir: 包含 XML 文件的目录
        output_labels_dir: 输出 TXT 文件的目录
        options: 转换选项
        
    Returns:
        类名列表
    """
    if options is None:
        options = ConvertOptions()
    
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # 收集所有类名
    all_classes: set[str] = set()
    xml_files = list(input_dir.glob("*.xml"))
    
    for xml_file in xml_files:
        data = _parse_voc_xml(xml_file)
        for obj in data["objects"]:
            all_classes.add(obj["name"])
    
    # 排序类名以保证跨机一致
    classes = sorted(all_classes) if not options.classes else list(options.classes)
    class_to_id = {cls: i for i, cls in enumerate(classes)}
    
    # 转换每个 XML 文件
    for xml_file in xml_files:
        data = _parse_voc_xml(xml_file)
        
        # 生成对应的 TXT 文件名
        txt_name = xml_file.stem + ".txt"
        txt_path = output_labels_dir / txt_name
        
        lines = []
        for obj in data["objects"]:
            class_id = class_to_id.get(obj["name"])
            if class_id is None:
                if options.classes:
                    # 白名单模式：跳过不在白名单中的类
                    continue
                else:
                    # 自动发现模式：添加新类
                    class_id = len(class_to_id)
                    class_to_id[obj["name"]] = class_id
                    classes.append(obj["name"])
            
            bbox = obj["bbox"]
            lines.append(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}")
        
        # 写入 TXT 文件
        txt_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    
    return classes
