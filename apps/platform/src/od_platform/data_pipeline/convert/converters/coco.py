"""
COCO JSON 转换器

将 COCO 格式的 JSON 标注转换为 YOLO 格式的 TXT 标注。
"""

from __future__ import annotations

import json
from pathlib import Path

from od_platform.data_pipeline.convert.registry import register, ConvertOptions


# COCO 91类到80类的映射
COCO_cls91to80 = {
    1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9,
    11: 10, 12: 11, 13: 12, 14: 13, 15: 14, 16: 15, 17: 16, 18: 17,
    19: 18, 20: 19, 21: 20, 22: 21, 23: 22, 24: 23, 25: 24, 26: 25,
    27: 26, 28: 27, 29: 28, 30: 29, 31: 30, 32: 31, 33: 32, 34: 33,
    35: 34, 36: 35, 37: 36, 38: 37, 39: 38, 40: 39, 41: 40, 42: 41,
    43: 42, 44: 43, 45: 44, 46: 45, 47: 46, 48: 47, 49: 48, 50: 49,
    51: 50, 52: 51, 53: 52, 54: 53, 55: 54, 56: 55, 57: 56, 58: 57,
    59: 58, 60: 59, 61: 60, 62: 61, 63: 62, 64: 63, 65: 64, 66: 65,
    67: 66, 68: 67, 69: 68, 70: 69, 71: 70, 72: 71, 73: 72, 74: 73,
    75: 74, 76: 75, 77: 76, 78: 77, 79: 78, 80: 79, 81: 80, 82: 81,
    83: 82, 84: 83, 85: 84, 86: 85, 87: 86, 88: 87, 89: 88, 90: 89,
    91: 90,
}


def _load_coco_json(json_path: Path) -> dict:
    """加载 COCO JSON 文件"""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


@register("coco", supported_tasks=("detect",))
def convert_coco_to_yolo(
    input_dir: Path,
    output_labels_dir: Path,
    options: ConvertOptions | None = None,
) -> list[str]:
    """
    将 COCO JSON 标注转换为 YOLO TXT 标注
    
    Args:
        input_dir: 包含 JSON 文件的目录
        output_labels_dir: 输出 TXT 文件的目录
        options: 转换选项
        
    Returns:
        类名列表
    """
    if options is None:
        options = ConvertOptions()
    
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找 JSON 文件
    json_files = list(input_dir.glob("*.json"))
    if not json_files:
        return []
    
    # 使用第一个 JSON 文件（COCO 通常只有一个）
    coco_data = _load_coco_json(json_files[0])
    
    # 构建类别映射
    categories = {cat["id"]: cat["name"] for cat in coco_data.get("categories", [])}
    
    if options.coco_cls91to80:
        # 使用 91->80 映射
        class_to_id = {}
        for orig_id, name in categories.items():
            new_id = COCO_cls91to80.get(orig_id, orig_id)
            class_to_id[name] = new_id
        classes = [name for _, name in sorted(class_to_id.items(), key=lambda x: x[1])]
    else:
        # 直接使用原始 ID
        classes = [categories[cat_id] for cat_id in sorted(categories.keys())]
        class_to_id = {name: i for i, name in enumerate(classes)}
    
    # 如果指定了类名白名单，过滤
    if options.classes:
        class_to_id = {name: i for i, name in enumerate(options.classes) if name in class_to_id}
        classes = options.classes
    
    # 构建图片 ID 到文件名的映射
    images = {img["id"]: img["file_name"] for img in coco_data.get("images", [])}
    
    # 按图片分组标注
    annotations_by_image: dict[int, list] = {}
    for ann in coco_data.get("annotations", []):
        img_id = ann["image_id"]
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)
    
    # 转换每个图片的标注
    for img_id, file_name in images.items():
        txt_name = Path(file_name).stem + ".txt"
        txt_path = output_labels_dir / txt_name
        
        lines = []
        for ann in annotations_by_image.get(img_id, []):
            category_id = ann["category_id"]
            category_name = categories.get(category_id)
            
            if category_name not in class_to_id:
                continue
            
            class_id = class_to_id[category_name]
            
            # COCO 格式: [x, y, width, height]
            x, y, w, h = ann["bbox"]
            
            # 转换为 YOLO 格式: [center_x, center_y, width, height] 归一化
            img_info = coco_data["images"][next(i for i, img in enumerate(coco_data["images"]) if img["id"] == img_id)]
            img_w = img_info["width"]
            img_h = img_info["height"]
            
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            norm_w = w / img_w
            norm_h = h / img_h
            
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
        
        txt_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    
    return classes
