"""
行人过马路检测模块

基于YOLO检测结果，检测行人是否在斑马线区域或正在过马路。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# 行人类别ID（支持KITTI和COCO数据集）
# KITTI: 3=Pedestrian, 4=Person_sitting, 5=Cyclist
# COCO: 0=person
PEDESTRIAN_CLASSES = {
    # KITTI数据集
    3: "Pedestrian", 4: "Person_sitting", 5: "Cyclist",
    # COCO数据集
    0: "person",
}

# 过马路检测参数（优化后更敏感）
CROSSING_ZONE_Y_MIN = 0.3  # 斑马线区域Y坐标下限（归一化）- 扩大检测范围
CROSSING_ZONE_Y_MAX = 0.85  # 斑马线区域Y坐标上限（归一化）
CROSSING_SPEED_THRESHOLD = 0.01  # 速度阈值（归一化坐标/帧）- 降低以检测慢速行人
CROSSING_AREA_THRESHOLD = 0.02  # 行人面积阈值（归一化）- 降低以检测远处行人


@dataclass
class PedestrianDetection:
    """行人检测结果"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]  # cx, cy
    area: float
    is_moving: bool = False
    direction: str = ""  # "left", "right", "towards", "away"


@dataclass
class CrossingAlert:
    """过马路警报"""
    pedestrian: PedestrianDetection
    is_in_crossing_zone: bool
    risk_level: str  # "high", "medium", "low"
    message: str
    estimated_crossing_time: float  # 预计过马路时间（秒）


def detect_pedestrians(boxes, class_ids, confidences, class_names) -> List[PedestrianDetection]:
    """从检测结果中提取行人"""
    pedestrians = []
    
    for i, (box, cls_id, conf) in enumerate(zip(boxes, class_ids, confidences)):
        # 支持KITTI和COCO类别
        cls_id_int = int(cls_id)
        cls_name = class_names.get(cls_id_int, "Unknown") if isinstance(class_names, dict) else str(cls_id)
        
        # 检查是否是行人类别
        is_pedestrian = cls_id_int in PEDESTRIAN_CLASSES or cls_name.lower() in ["person", "pedestrian", "cyclist"]
        
        if is_pedestrian:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            area = (x2 - x1) * (y2 - y1)
            
            pedestrian = PedestrianDetection(
                class_id=cls_id_int,
                class_name=cls_name,
                confidence=float(conf),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                center=(float(cx), float(cy)),
                area=float(area),
            )
            pedestrians.append(pedestrian)
    
    return pedestrians


def detect_crossing(pedestrians: List[PedestrianDetection]) -> list[CrossingAlert]:
    """检测行人过马路"""
    alerts = []
    
    for ped in pedestrians:
        cy = ped.center[1]
        cx = ped.center[0]
        
        # 判断是否在斑马线区域
        is_in_crossing_zone = CROSSING_ZONE_Y_MIN <= cy <= CROSSING_ZONE_Y_MAX
        
        # 判断是否在道路中央（X轴中间区域）
        is_in_road_center = 0.2 <= cx <= 0.8
        
        # 计算行人大小（用于判断距离）
        is_large_pedestrian = ped.area > CROSSING_AREA_THRESHOLD
        
        # 判断风险级别（更敏感）
        if is_in_crossing_zone and is_in_road_center:
            if is_large_pedestrian:
                risk_level = "high"
                message = "行人在道路中央，距离较近"
                estimated_time = 3.0
            else:
                risk_level = "high"
                message = "行人在道路中央"
                estimated_time = 5.0
        elif is_in_crossing_zone:
            if is_large_pedestrian:
                risk_level = "medium"
                message = "行人在斑马线区域，距离较近"
                estimated_time = 5.0
            else:
                risk_level = "medium"
                message = "行人在斑马线区域"
                estimated_time = 8.0
        elif is_in_road_center:
            risk_level = "medium"
            message = "行人在道路中央"
            estimated_time = 5.0
        elif is_large_pedestrian:
            risk_level = "low"
            message = "行人距离较近"
            estimated_time = 10.0
        else:
            risk_level = "low"
            message = "检测到行人"
            estimated_time = 15.0
        
        alert = CrossingAlert(
            pedestrian=ped,
            is_in_crossing_zone=is_in_crossing_zone,
            risk_level=risk_level,
            message=message,
            estimated_crossing_time=estimated_time,
        )
        alerts.append(alert)
    
    # 按风险级别排序
    risk_order = {"high": 0, "medium": 1, "low": 2}
    alerts.sort(key=lambda x: risk_order.get(x.risk_level, 3))
    
    return alerts


def draw_crossing_alerts(image: np.ndarray,
                        alerts: List[CrossingAlert],
                        pedestrians: List[PedestrianDetection]) -> np.ndarray:
    """在图像上绘制过马路警报"""
    import cv2
    
    result = image.copy()
    h, w = result.shape[:2]
    
    # 绘制斑马线区域（半透明）
    y_min = int(CROSSING_ZONE_Y_MIN * h)
    y_max = int(CROSSING_ZONE_Y_MAX * h)
    overlay = result.copy()
    cv2.rectangle(overlay, (0, y_min), (w, y_max), (0, 255, 255), -1)
    cv2.addWeighted(overlay, 0.15, result, 0.85, 0, result)
    
    # 绘制道路中央区域
    x_min = int(0.2 * w)
    x_max = int(0.8 * w)
    overlay2 = result.copy()
    cv2.rectangle(overlay2, (x_min, y_min), (x_max, y_max), (255, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.1, result, 0.9, 0, result)
    
    # 绘制区域标签
    cv2.putText(result, "Crossing Zone", (10, y_min + 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(result, "Road Center", (x_min + 10, y_min + 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    # 绘制行人检测框
    for ped in pedestrians:
        x1, y1, x2, y2 = [int(c) for c in ped.bbox]
        color = (0, 255, 0)  # 绿色
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签
        label = f"{ped.class_name} {ped.confidence:.2f}"
        cv2.putText(result, label, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # 绘制过马路警报
    for alert in alerts:
        ped = alert.pedestrian
        cx, cy = [int(c) for c in ped.center]
        
        # 根据风险级别选择颜色和大小
        if alert.risk_level == "high":
            color = (0, 0, 255)  # 红色
            radius = 25
            thickness = 3
        elif alert.risk_level == "medium":
            color = (0, 165, 255)  # 橙色
            radius = 20
            thickness = 2
        else:
            color = (0, 255, 0)  # 绿色
            radius = 15
            thickness = 1
        
        # 绘制风险标记圆圈
        cv2.circle(result, (cx, cy), radius, color, thickness)
        
        # 添加风险级别标签
        label = f"{alert.risk_level.upper()}"
        cv2.putText(result, label, (cx - 15, cy - radius - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # 如果是高风险，添加警告图标
        if alert.risk_level == "high":
            cv2.putText(result, "⚠️", (cx + radius + 5, cy - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return result
