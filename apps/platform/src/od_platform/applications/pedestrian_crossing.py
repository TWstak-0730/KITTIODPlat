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

# 行人类别ID（根据KITTI数据集）
PEDESTRIAN_CLASSES = {3: "Pedestrian", 4: "Person_sitting", 5: "Cyclist"}

# 过马路检测参数
CROSSING_ZONE_Y_MIN = 0.4  # 斑马线区域Y坐标下限（归一化）
CROSSING_ZONE_Y_MAX = 0.9  # 斑马线区域Y坐标上限（归一化）
CROSSING_SPEED_THRESHOLD = 0.02  # 速度阈值（归一化坐标/帧）


@dataclass
class PedestrianDetection:
    """行人检测结果"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]  # cx, cy
    area: float


@dataclass
class CrossingAlert:
    """过马路警报"""
    pedestrian: PedestrianDetection
    is_in_crossing_zone: bool
    risk_level: str  # "high", "medium", "low"
    message: str


def detect_pedestrians(boxes, class_ids, confidences, class_names) -> List[PedestrianDetection]:
    """从检测结果中提取行人"""
    pedestrians = []
    
    for i, (box, cls_id, conf) in enumerate(zip(boxes, class_ids, confidences)):
        if int(cls_id) in PEDESTRIAN_CLASSES:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            area = (x2 - x1) * (y2 - y1)
            
            pedestrian = PedestrianDetection(
                class_id=int(cls_id),
                class_name=PEDESTRIAN_CLASSES.get(int(cls_id), "Unknown"),
                confidence=float(conf),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                center=(float(cx), float(cy)),
                area=float(area),
            )
            pedestrians.append(pedestrian)
    
    return pedestrians


def detect_crossing(pedestrians: List[PedestrianDetection]) -> List[CrossingAlert]:
    """检测行人过马路"""
    alerts = []
    
    for ped in pedestrians:
        cy = ped.center[1]
        
        # 判断是否在斑马线区域
        is_in_crossing_zone = CROSSING_ZONE_Y_MIN <= cy <= CROSSING_ZONE_Y_MAX
        
        # 判断风险级别
        if is_in_crossing_zone and ped.area > 0.05:
            risk_level = "high"
            message = f"行人在斑马线区域，面积较大"
        elif is_in_crossing_zone:
            risk_level = "medium"
            message = f"行人在斑马线区域"
        elif ped.area > 0.05:
            risk_level = "low"
            message = f"行人面积较大，可能在路边"
        else:
            risk_level = "low"
            message = f"行人不在斑马线区域"
        
        alert = CrossingAlert(
            pedestrian=ped,
            is_in_crossing_zone=is_in_crossing_zone,
            risk_level=risk_level,
            message=message,
        )
        alerts.append(alert)
    
    return alerts


def draw_crossing_alerts(image: np.ndarray,
                        alerts: List[CrossingAlert],
                        pedestrians: List[PedestrianDetection]) -> np.ndarray:
    """在图像上绘制过马路警报"""
    import cv2
    
    result = image.copy()
    h, w = result.shape[:2]
    
    # 绘制斑马线区域
    y_min = int(CROSSING_ZONE_Y_MIN * h)
    y_max = int(CROSSING_ZONE_Y_MAX * h)
    overlay = result.copy()
    cv2.rectangle(overlay, (0, y_min), (w, y_max), (0, 255, 255), -1)
    cv2.addWeighted(overlay, 0.2, result, 0.8, 0, result)
    cv2.putText(result, "Crossing Zone", (10, y_min + 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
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
        
        # 根据风险级别选择颜色
        if alert.risk_level == "high":
            color = (0, 0, 255)  # 红色
        elif alert.risk_level == "medium":
            color = (0, 165, 255)  # 橙色
        else:
            color = (0, 255, 0)  # 绿色
        
        # 绘制风险标记
        cv2.circle(result, (cx, cy), 20, color, 3)
        cv2.putText(result, alert.risk_level.upper(), (cx - 10, cy - 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return result
