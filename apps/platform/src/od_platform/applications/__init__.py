"""
应用场景模块

基于YOLO检测结果，实现车辆碰撞检测和行人过马路检测。
"""

from od_platform.applications.vehicle_collision import (
    VehicleDetection,
    CollisionAlert,
    detect_vehicles,
    detect_collisions,
    draw_collision_alerts,
)

from od_platform.applications.pedestrian_crossing import (
    PedestrianDetection,
    CrossingAlert,
    detect_pedestrians,
    detect_crossing,
    draw_crossing_alerts,
)

__all__ = [
    # 车辆碰撞检测
    "VehicleDetection",
    "CollisionAlert",
    "detect_vehicles",
    "detect_collisions",
    "draw_collision_alerts",
    # 行人过马路检测
    "PedestrianDetection",
    "CrossingAlert",
    "detect_pedestrians",
    "detect_crossing",
    "draw_crossing_alerts",
]
