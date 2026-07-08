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

# 车辆类别ID（支持KITTI和COCO数据集）
# KITTI: 0=Car, 1=Van, 2=Truck, 6=Tram
# COCO: 2=car, 5=bus, 7=truck
VEHICLE_CLASSES = {
    # KITTI数据集
    0: "Car", 1: "Van", 2: "Truck", 6: "Tram",
    # COCO数据集
    2: "car", 5: "bus", 7: "truck",
}

# 碰撞风险阈值（优化后更敏感）
COLLISION_DISTANCE_THRESHOLD = 0.25  # 边界框中心距离阈值（归一化坐标）- 增大检测范围
COLLISION_IOU_THRESHOLD = 0.15  # IoU阈值 - 降低以更早发现碰撞风险
COLLISION_EDGE_THRESHOLD = 0.10  # 边界框边缘距离阈值


@dataclass
class VehicleDetection:
    """车辆检测结果"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]  # cx, cy
    area: float
    velocity: Tuple[float, float] = (0.0, 0.0)  # 速度向量


@dataclass
class CollisionAlert:
    """碰撞警报"""
    vehicle1: VehicleDetection
    vehicle2: VehicleDetection
    distance: float
    iou: float
    edge_distance: float
    risk_level: str  # "high", "medium", "low"
    time_to_collision: float  # 预计碰撞时间（秒）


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


def _calculate_edge_distance(box1: Tuple[float, float, float, float],
                            box2: Tuple[float, float, float, float]) -> float:
    """计算两个边界框边缘的最小距离"""
    # 计算两个框的中心
    cx1 = (box1[0] + box1[2]) / 2
    cy1 = (box1[1] + box1[3]) / 2
    cx2 = (box2[0] + box2[2]) / 2
    cy2 = (box2[1] + box2[3]) / 2
    
    # 计算半宽和半高
    w1 = (box1[2] - box1[0]) / 2
    h1 = (box1[3] - box1[1]) / 2
    w2 = (box2[2] - box2[0]) / 2
    h2 = (box2[3] - box2[1]) / 2
    
    # 计算边缘距离
    dx = max(0, abs(cx1 - cx2) - w1 - w2)
    dy = max(0, abs(cy1 - cy2) - h1 - h2)
    
    return np.sqrt(dx**2 + dy**2)


def detect_vehicles(boxes, class_ids, confidences, class_names) -> List[VehicleDetection]:
    """从检测结果中提取车辆"""
    vehicles = []
    
    for i, (box, cls_id, conf) in enumerate(zip(boxes, class_ids, confidences)):
        # 支持KITTI和COCO类别
        cls_id_int = int(cls_id)
        cls_name = class_names.get(cls_id_int, "Unknown") if isinstance(class_names, dict) else str(cls_id)
        
        # 检查是否是车辆类别
        is_vehicle = cls_id_int in VEHICLE_CLASSES or cls_name.lower() in ["car", "van", "truck", "bus", "tram", "motorcycle"]
        
        if is_vehicle:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            area = (x2 - x1) * (y2 - y1)
            
            vehicle = VehicleDetection(
                class_id=cls_id_int,
                class_name=cls_name,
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
            edge_distance = _calculate_edge_distance(v1.bbox, v2.bbox)
            
            # 计算相对速度（简化：基于中心点移动）
            relative_speed = np.sqrt((v1.velocity[0] - v2.velocity[0])**2 + 
                                   (v1.velocity[1] - v2.velocity[1])**2)
            
            # 计算预计碰撞时间
            if relative_speed > 0:
                time_to_collision = edge_distance / relative_speed
            else:
                time_to_collision = float('inf')
            
            # 判断风险级别（更敏感的判断）
            if iou > COLLISION_IOU_THRESHOLD or edge_distance < COLLISION_EDGE_THRESHOLD:
                risk_level = "high"
            elif distance < COLLISION_DISTANCE_THRESHOLD:
                risk_level = "medium"
            elif edge_distance < COLLISION_DISTANCE_THRESHOLD * 2:
                risk_level = "low"
            else:
                risk_level = "none"
            
            # 只报告有风险的情况
            if risk_level in ("high", "medium", "low"):
                alert = CollisionAlert(
                    vehicle1=v1,
                    vehicle2=v2,
                    distance=distance,
                    iou=iou,
                    edge_distance=edge_distance,
                    risk_level=risk_level,
                    time_to_collision=time_to_collision,
                )
                alerts.append(alert)
    
    # 按风险级别排序（高风险在前）
    risk_order = {"high": 0, "medium": 1, "low": 2}
    alerts.sort(key=lambda x: risk_order.get(x.risk_level, 3))
    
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
        
        # 根据风险级别选择颜色
        if alert.risk_level == "high":
            color = (0, 0, 255)  # 红色
            thickness = 3
        elif alert.risk_level == "medium":
            color = (0, 165, 255)  # 橙色
            thickness = 2
        else:
            color = (0, 255, 255)  # 黄色
            thickness = 1
        
        # 绘制两个车辆之间的连线
        pt1 = (int(v1.center[0]), int(v1.center[1]))
        pt2 = (int(v2.center[0]), int(v2.center[1]))
        cv2.line(result, pt1, pt2, color, thickness)
        
        # 绘制风险级别标签
        mid_x = (pt1[0] + pt2[0]) // 2
        mid_y = (pt1[1] + pt2[1]) // 2
        
        # 添加背景
        label = f"Risk: {alert.risk_level.upper()}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(result, (mid_x - 5, mid_y - h - 5), (mid_x + w + 5, mid_y + 5), (0, 0, 0), -1)
        cv2.putText(result, label, (mid_x, mid_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 如果是高风险，添加警告图标
        if alert.risk_level == "high":
            cv2.putText(result, "⚠️", (mid_x - 20, mid_y - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    return result
