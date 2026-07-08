"""
应用场景 CLI 入口

基于YOLO检测结果，实现车辆碰撞检测和行人过马路检测。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-detect",
        description="ODPlatform 应用检测——车辆碰撞检测和行人过马路检测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  odp-detect --model yolo11n.pt --source image.jpg --mode collision
  odp-detect --model yolo11n.pt --source video.mp4 --mode crossing
  odp-detect --model yolo11n.pt --source 0 --mode collision --show
        """,
    )

    parser.add_argument(
        "--model",
        required=True,
        help="YOLO模型路径",
    )
    
    parser.add_argument(
        "--source",
        required=True,
        help="输入源（图片/视频/摄像头ID）",
    )
    
    parser.add_argument(
        "--mode",
        required=True,
        choices=["collision", "crossing"],
        help="检测模式：collision=车辆碰撞，crossing=行人过马路",
    )
    
    parser.add_argument(
        "--conf",
        type=float,
        default=0.15,
        help="置信度阈值（默认0.15，更低=更敏感）",
    )
    
    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="保存结果",
    )
    
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="不保存结果",
    )
    
    parser.add_argument(
        "--show",
        action="store_true",
        help="显示结果",
    )
    
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        help="输出目录",
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="详细输出",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """
    CLI 入口函数。

    Args:
        argv: 命令行参数列表（None 表示使用 sys.argv）

    Returns:
        exit_code: 0=成功, 1=错误
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    # 配置日志
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        from ultralytics import YOLO
        import cv2
        from od_platform.applications import (
            detect_vehicles, detect_collisions, draw_collision_alerts,
            detect_pedestrians, detect_crossing, draw_crossing_alerts,
        )

        # 加载模型
        logger.info(f"加载模型: {args.model}")
        model = YOLO(args.model)
        class_names = model.names
        logger.info(f"模型类别: {len(class_names)} 个")

        # 处理输入
        source = args.source
        is_camera = source.isdigit()
        
        if is_camera:
            cap = cv2.VideoCapture(int(source))
            logger.info(f"打开摄像头: {source}")
        else:
            cap = cv2.VideoCapture(source)
            logger.info(f"打开视频: {source}")

        if not cap.isOpened():
            print(f"错误: 无法打开输入源: {source}", file=sys.stderr)
            return 1

        # 获取视频信息
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"视频信息: {width}x{height} @ {fps}fps")

        # 创建输出目录
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)

        # 创建视频写入器
        writer = None
        if args.save and not args.no_save and args.output_dir:
            output_path = args.output_dir / f"{args.mode}_result.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            logger.info(f"输出视频: {output_path}")

        frame_count = 0
        alert_count = 0

        print(f"\n{'='*60}")
        print(f"开始{args.mode}检测")
        print(f"{'='*60}")
        print(f"模型: {args.model}")
        print(f"输入: {source}")
        print(f"置信度阈值: {args.conf}")
        print(f"按 'q' 键退出")
        print(f"{'='*60}\n")

        import sys as sys_module
        if sys_module.platform == "darwin":
            # macOS: 使用主线程显示
            window_name = f"ODPlatform - {args.mode.title()} Detection"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 800, 600)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # 执行检测（低置信度阈值以捕获更多目标）
            results = model(frame, conf=args.conf, verbose=False)
            result = results[0]

            # 提取检测结果
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            # 根据模式执行检测
            if args.mode == "collision":
                # 车辆碰撞检测
                vehicles = detect_vehicles(boxes, class_ids, confidences, class_names)
                alerts = detect_collisions(vehicles)
                annotated = draw_collision_alerts(frame, alerts, vehicles)
                
                if alerts:
                    alert_count += len(alerts)
                    for alert in alerts:
                        logger.warning(f"⚠️ 碰撞风险: {alert.vehicle1.class_name} - {alert.vehicle2.class_name} ({alert.risk_level})")

            elif args.mode == "crossing":
                # 行人过马路检测
                pedestrians = detect_pedestrians(boxes, class_ids, confidences, class_names)
                alerts = detect_crossing(pedestrians)
                annotated = draw_crossing_alerts(frame, alerts, pedestrians)
                
                if alerts:
                    alert_count += len(alerts)
                    for alert in alerts:
                        logger.warning(f"⚠️ 过马路检测: {alert.pedestrian.class_name} - {alert.message}")

            # 保存到视频
            if writer:
                writer.write(annotated)

            # 显示结果
            if args.show:
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("用户按 'q' 键退出")
                    break

            # 每100帧输出进度
            if frame_count % 100 == 0:
                logger.info(f"已处理 {frame_count} 帧，{alert_count} 个警报")

        # 清理
        cap.release()
        if writer:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

        # 输出统计
        print(f"\n{'='*60}")
        print("检测完成")
        print(f"{'='*60}")
        print(f"处理帧数: {frame_count}")
        print(f"警报数量: {alert_count}")
        if writer:
            print(f"输出视频: {output_path}")
        print(f"{'='*60}")

        return 0

    except KeyboardInterrupt:
        print("\n用户取消", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
