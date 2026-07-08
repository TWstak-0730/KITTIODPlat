"""
车辆碰撞检测模块

基于YOLO检测结果，计算车辆之间的距离和碰撞风险。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# 车辆类别ID（根据KITTI数据集）
VEHICLE_CLASSES = {0: "Car", 1: "Van", 2: "Truck", 6: "Tram"}

# 碰撞风险阈值
COLLISION_DISTANCE_THRESHOLD = 0.15  # 边界框中心距离阈值（归一化坐标）
COLLISION_IOU_THRESHOLD = 0.3  # IoU阈值


@dataclass
class VehicleDetection:
    """车辆检测结果"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]  # cx, cy
    area: float


@dataclass
class CollisionAlert:
    """碰撞警报"""
    vehicle1: VehicleDetection
    vehicle2: VehicleDetection
    distance: float
    iou: float
    risk_level: str  # "high", "medium", "low"


def _calculate_iou(box1: Tuple[float, float, float, float], 
                   box2: Tuple[float, float, float, float]) -> float:
    """计算两个边界框的IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def _calculate_distance(center1: Tuple[float, float], 
                       center2: Tuple[float, float]) -> float:
    """计算两个中心点的距离"""
    return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)


def detect_vehicles(boxes, class_ids, confidences, class_names) -> List[VehicleDetection]:
    """从检测结果中提取车辆"""
    vehicles = []
    
    for i, (box, cls_id, conf) in enumerate(zip(boxes, class_ids, confidences)):
        if int(cls_id) in VEHICLE_CLASSES:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            area = (x2 - x1) * (y2 - y1)
            
            vehicle = VehicleDetection(
                class_id=int(cls_id),
                class_name=VEHICLE_CLASSES.get(int(cls_id), "Unknown"),
                confidence=float(conf),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                center=(float(cx), float(cy)),
                area=float(area),
            )
            vehicles.append(vehicle)
    
    return vehicles


def detect_collisions(vehicles: List[VehicleDetection]) -> List[CollisionAlert]:
    """检测车辆碰撞风险"""
    alerts = []
    
    for i in range(len(vehicles)):
        for j in range(i + 1, len(vehicles)):
            v1 = vehicles[i]
            v2 = vehicles[j]
            
            distance = _calculate_distance(v1.center, v2.center)
            iou = _calculate_iou(v1.bbox, v2.bbox)
            
            # 判断风险级别
            if iou > COLLISION_IOU_THRESHOLD:
                risk_level = "high"
            elif distance < COLLISION_DISTANCE_THRESHOLD:
                risk_level = "medium"
            else:
                risk_level = "low"
            
            if risk_level in ("high", "medium"):
                alert = CollisionAlert(
                    vehicle1=v1,
                    vehicle2=v2,
                    distance=distance,
                    iou=iou,
                    risk_level=risk_level,
                )
                alerts.append(alert)
    
    return alerts


def draw_collision_alerts(image: np.ndarray, 
                         alerts: List[CollisionAlert],
                         vehicles: List[VehicleDetection]) -> np.ndarray:
    """在图像上绘制碰撞警报"""
    import cv2
    
    result = image.copy()
    
    # 绘制车辆检测框
    for vehicle in vehicles:
        x1, y1, x2, y2 = [int(c) for c in vehicle.bbox]
        color = (0, 255, 0)  # 绿色
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签
        label = f"{vehicle.class_name} {vehicle.confidence:.2f}"
        cv2.putText(result, label, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # 绘制碰撞警报
    for alert in alerts:
        v1 = alert.vehicle1
        v2 = alert.vehicle2
        
        # 用红色标记碰撞风险
        color = (0, 0, 255) if alert.risk_level == "high" else (0, 165, 255)
        
        # 绘制两个车辆之间的连线
        pt1 = (int(v1.center[0]), int(v1.center[1]))
        pt2 = (int(v2.center[0]), int(v2.center[1]))
        cv2.line(result, pt1, pt2, color, 2)
        
        # 绘制风险级别标签
        mid_x = (pt1[0] + pt2[0]) // 2
        mid_y = (pt1[1] + pt2[1]) // 2
        label = f"Risk: {alert.risk_level.upper()}"
        cv2.putText(result, label, (mid_x, mid_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return result
