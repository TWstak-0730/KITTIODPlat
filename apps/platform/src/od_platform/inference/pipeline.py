"""
多线程推理流水线

四级流水线：Reader → Infer → Renderer → Display
"""

from __future__ import annotations

import logging
import time
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from typing import Any

from od_platform.frame_source import create_frame_source
from od_platform.inference.cancel import CancelToken
from od_platform.inference.hooks import FrameEvent, InferHooks, ProgressEvent
from od_platform.inference.overlay import FPSCounter, Metrics, draw_hud, draw_pause
from od_platform.inference.sinks import NullSink, OutputSink

logger = logging.getLogger(__name__)

_SENTINEL = object()


def _put_latest(queue: Queue, item: Any) -> None:
    """放入最新项，丢弃最旧的"""
    try:
        queue.put_nowait(item)
        return
    except Full:
        pass
    try:
        queue.get_nowait()
    except Empty:
        pass
    try:
        queue.put_nowait(item)
    except Full:
        pass


def _put_block(queue: Queue, item: Any) -> None:
    """阻塞放入"""
    while True:
        try:
            queue.put(item, timeout=1.0)
            return
        except Full:
            continue


class _Controller:
    """暂停控制器"""

    def __init__(self) -> None:
        self._paused = Event()

    def toggle(self) -> None:
        if self._paused.is_set():
            self._paused.clear()
        else:
            self._paused.set()

    def is_paused(self) -> bool:
        return self._paused.is_set()


class _Reader(Thread):
    """帧读取线程"""

    def __init__(
        self,
        source: str,
        *,
        live: bool,
        capacity: int,
        capture_fps: FPSCounter,
    ) -> None:
        super().__init__(daemon=True)
        self._source = source
        self._live = live
        self._capture_fps = capture_fps
        self.q: Queue = Queue(maxsize=1 if live else capacity)
        self._stop_event = Event()
        self.source_type = None
        self.error: Exception | None = None

    def run(self) -> None:
        try:
            with create_frame_source(self._source) as source:
                self.source_type = source.get_source_type()
                previous = time.perf_counter()
                for frame in source:
                    if self._stop_event.is_set():
                        break
                    now = time.perf_counter()
                    self._capture_fps.update()
                    previous = now
                    if self._live:
                        _put_latest(self.q, frame)
                    else:
                        _put_block(self.q, frame)
        except Exception as exc:
            self.error = exc
        finally:
            if self._live:
                _put_latest(self.q, _SENTINEL)
            else:
                _put_block(self.q, _SENTINEL)

    def get(self, timeout: float) -> Any:
        try:
            return self.q.get(timeout=timeout)
        except Empty:
            return None

    def get_nowait(self) -> Any:
        try:
            return self.q.get_nowait()
        except Empty:
            return None

    def stop(self) -> None:
        self._stop_event.set()


class _Renderer(Thread):
    """渲染线程"""

    def __init__(
        self,
        processor,
        in_queue: Queue,
        out_queue: Queue,
        *,
        drop: bool,
        output_sink: OutputSink,
        show: bool,
        show_info: bool,
        metrics: Metrics,
        hooks: InferHooks,
    ) -> None:
        super().__init__(daemon=True)
        self._processor = processor
        self._in = in_queue
        self._out = out_queue
        self._drop = drop
        self._sink = output_sink
        self._show = show
        self._show_info = show_info
        self._metrics = metrics
        self._hooks = hooks
        self._stop_event = Event()
        self._frame_idx = 0

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._in.get(timeout=0.1)
            except Empty:
                continue

            if item is _SENTINEL:
                _put_latest(self._out, _SENTINEL)
                break

            frame, result, labels, count = item
            start = time.perf_counter()
            try:
                annotated = self._processor.draw(frame.image, result, labels, count)
            except Exception as exc:
                logger.warning("渲染单帧失败, 跳过: %s", exc)
                continue
            self._metrics.render.update()

            self._sink.write(frame, annotated)

            if self._hooks.on_frame is not None:
                self._hooks.fire_frame(
                    FrameEvent(
                        frame_idx=self._frame_idx,
                        image=frame.image,
                        annotated=annotated,
                        n_detections=count,
                        detections=None,
                    )
                )
            self._frame_idx += 1

            if self._show:
                display_frame = annotated.copy()
                draw_hud(
                    display_frame,
                    self._metrics,
                    n_dets=count,
                    show_info=self._show_info,
                )
                if self._drop:
                    _put_latest(self._out, display_frame)
                else:
                    _put_block(self._out, display_frame)


class _Display(Thread):
    """显示线程"""

    def __init__(self, out_queue: Queue, window_name: str, controller: _Controller) -> None:
        super().__init__(daemon=True)
        self._out = out_queue
        self._window_name = window_name
        self._controller = controller
        self._stop_event = Event()
        self._key_lock = Lock()
        self._key = -1
        self._last = None

    def stop(self) -> None:
        self._stop_event.set()

    def get_key(self) -> int:
        with self._key_lock:
            key = self._key
            self._key = -1
            return key

    def run(self) -> None:
        import cv2

        poll = cv2.pollKey if hasattr(cv2, "pollKey") else (lambda: cv2.waitKey(1))
        while not self._stop_event.is_set():
            frame = None
            try:
                item = self._out.get(timeout=0.03)
                if item is not _SENTINEL:
                    frame = item
                    self._last = frame
            except Empty:
                if self._controller.is_paused() and self._last is not None:
                    frame = self._last.copy()
                    draw_pause(frame)

            if frame is not None:
                cv2.imshow(self._window_name, frame)

            key = poll() & 0xFF
            if key != 255:
                with self._key_lock:
                    self._key = key

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


class ThreadedPipeline:
    """多线程推理流水线"""

    def __init__(
        self,
        *,
        processor,
        source: str,
        output_dir,
        output_sink: OutputSink,
        batch_size: int,
        save: bool,
        show: bool,
        show_info: bool,
        window_name: str,
        warmup_frames: int,
        hooks: InferHooks | None = None,
        cancel_token: CancelToken | None = None,
    ) -> None:
        self.processor = processor
        self.source = str(source)
        self.output_dir = output_dir
        self.sink = output_sink
        self.batch_size = max(1, int(batch_size))
        self.save = save
        self.show = show
        self.show_info = show_info
        self.window_name = window_name
        self.warmup_frames = max(0, int(warmup_frames))
        self.hooks = hooks if hooks is not None else InferHooks()
        self.cancel_token = cancel_token

    def _is_cancelled(self) -> bool:
        return self.cancel_token is not None and self.cancel_token.is_requested()

    def run(self, stats) -> bool:
        metrics = Metrics()
        source_lower = self.source.lower()
        live = self.source.isdigit() or source_lower.startswith(("rtsp://", "rtmp://"))
        effective_batch = 1 if live else self.batch_size
        render_drop = not self.save

        reader = _Reader(
            self.source,
            live=live,
            capacity=max(effective_batch * 2, 8),
            capture_fps=metrics.capture,
        )
        in_queue: Queue = Queue(maxsize=max(effective_batch * 2, 4))
        out_queue: Queue = Queue(maxsize=2)
        controller = _Controller()

        renderer = None
        display = None
        interrupted = False
        warmed = 0
        last_batch_end = None
        start_time = time.perf_counter()
        sink_opened = False

        reader.start()

        try:
            while True:
                if controller.is_paused():
                    if self._is_cancelled():
                        logger.info("收到取消信号 (暂停状态), 退出.")
                        interrupted = True
                        break
                    if self._handle_key(display, controller):
                        interrupted = True
                        break
                    time.sleep(0.02)
                    continue

                if self._is_cancelled():
                    logger.info("收到取消信号, 退出主循环.")
                    interrupted = True
                    break

                first = reader.get(timeout=2.0)
                if first is None:
                    if reader.error is not None:
                        raise reader.error
                    continue
                if first is _SENTINEL:
                    break

                batch = [first]
                ended = False
                for _ in range(effective_batch - 1):
                    item = reader.get_nowait()
                    if item is None:
                        break
                    if item is _SENTINEL:
                        ended = True
                        break
                    batch.append(item)

                if warmed < self.warmup_frames:
                    warmed += len(batch)
                    if ended:
                        break
                    continue

                if renderer is None:
                    try:
                        self.sink.open(self.output_dir, reader.source_type)
                        sink_opened = True
                    except Exception as exc:
                        logger.error("sink.open 失败, 退化用 NullSink: %s", exc)
                        self.sink = NullSink()
                        self.sink.open(self.output_dir, reader.source_type)
                        sink_opened = True

                    renderer = _Renderer(
                        self.processor,
                        in_queue,
                        out_queue,
                        drop=render_drop,
                        output_sink=self.sink,
                        show=self.show,
                        show_info=self.show_info,
                        metrics=metrics,
                        hooks=self.hooks,
                    )
                    renderer.start()

                    if self.show:
                        # macOS不支持非主线程调用cv2.imshow
                        import sys
                        if sys.platform == "darwin":
                            pass  # macOS: 在主循环中显示，不创建Display线程
                        else:
                            display = _Display(out_queue, self.window_name, controller)
                            display.start()

                images = [frame.image for frame in batch]
                results, labels_list, counts, batch_dt = self.processor.infer_batch(images)
                stats.infer_time_sec += batch_dt

                import sys
                is_macos = sys.platform == "darwin"

                for frame, result, labels, count in zip(batch, results, labels_list, counts):
                    stats.frames += 1
                    stats.detections += count
                    for label in labels:
                        stats.per_class[label] = stats.per_class.get(label, 0) + 1
                    metrics.infer.update()

                    # macOS: 主线程直接渲染和显示
                    if is_macos and self.show:
                        import cv2
                        annotated = self.processor.draw(frame.image, result, labels, count)
                        metrics.render.update()
                        
                        draw_hud(annotated, metrics, n_dets=count, show_info=self.show_info)
                        cv2.imshow(self.window_name, annotated)
                        
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            logger.info("用户请求退出 (q/Esc).")
                            interrupted = True
                            break
                        elif key == ord(" "):
                            controller.toggle()
                            logger.info("已暂停" if controller.is_paused() else "已恢复")
                        
                        # 暂停循环
                        while controller.is_paused():
                            if self._is_cancelled():
                                break
                            key = cv2.waitKey(50) & 0xFF
                            if key == ord(" "):
                                controller.toggle()
                                logger.info("已恢复")
                            elif key in (ord("q"), 27):
                                interrupted = True
                                break
                        
                        if interrupted:
                            break
                        
                        # 保存（非摄像头模式）
                        if self.save:
                            self.sink.write(frame, annotated)
                        continue

                    # 非macOS: 发送到渲染线程
                    item = (frame, result, labels, count)
                    if render_drop:
                        _put_latest(in_queue, item)
                    else:
                        _put_block(in_queue, item)

                    if (
                        self.hooks.on_progress is not None
                        and stats.frames % 10 == 0
                    ):
                        self.hooks.fire_progress(
                            ProgressEvent(
                                frame_idx=stats.frames,
                                total_frames=None,
                                elapsed_sec=time.perf_counter() - start_time,
                            )
                        )

                # 检查是否需要退出外层循环
                if interrupted:
                    break

                batch_end = time.perf_counter()
                if last_batch_end is not None:
                    per_frame_ms = (batch_end - last_batch_end) * 1000 / len(batch)
                    for _ in batch:
                        metrics.loop.update()
                last_batch_end = batch_end

                if self._is_cancelled():
                    logger.info("收到取消信号 (派发后), 退出.")
                    interrupted = True
                    break

                if self._handle_key(display, controller):
                    interrupted = True
                    break
                if ended:
                    break
        finally:
            reader.stop()
            _put_block(in_queue, _SENTINEL)
            if renderer is not None:
                renderer.join(timeout=3.0)
                renderer.stop()
            if display is not None:
                time.sleep(0.05)
                display.stop()
                display.join(timeout=1.0)
            if sink_opened:
                try:
                    self.sink.close()
                except Exception as exc:
                    logger.warning("sink.close 异常 (已吞): %s", exc)

        _write_fps(stats, metrics)
        logger.info(
            "流水线收尾: 捕获 %.1f | 推理 %.1f | 渲染 %.1f | loop %.1f FPS",
            metrics.capture.fps,
            metrics.infer.fps,
            metrics.render.fps,
            metrics.loop.fps,
        )
        return interrupted

    def _handle_key(self, display, controller: _Controller) -> bool:
        if display is None:
            return False
        key = display.get_key()
        if key in (ord("q"), 27):
            logger.info("用户请求退出 (q/Esc).")
            return True
        if key == ord(" "):
            controller.toggle()
            logger.info("已暂停 (空格恢复)" if controller.is_paused() else "已恢复")
        return False


def _write_fps(stats, metrics: Metrics) -> None:
    snapshot = metrics.snapshot()
    stats.capture_fps = snapshot["capture_fps"]
    stats.infer_fps = snapshot["infer_fps"]
    stats.render_fps = snapshot["render_fps"]
    stats.loop_fps = snapshot["loop_fps"]
    stats.current_fps = snapshot["current_fps"]
    stats.speed_ms = snapshot["speed_ms"]
