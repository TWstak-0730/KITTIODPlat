"""
inference 模块单元测试

测试内容：
1. CancelToken取消令牌
2. InferHooks钩子系统
3. InferResult/InferStats数据结构
4. OutputSink输出适配器
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 添加测试路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from od_platform.inference.cancel import CancelToken
from od_platform.inference.hooks import InferHooks, FrameEvent, ProgressEvent
from od_platform.inference.result import InferResult, InferStats
from od_platform.inference.sinks import NullSink


class TestCancelToken:
    """测试CancelToken"""
    
    def test_initial_state(self):
        """测试初始状态"""
        token = CancelToken()
        assert not token.is_requested()
    
    def test_request(self):
        """测试请求取消"""
        token = CancelToken()
        token.request()
        assert token.is_requested()
    
    def test_reset(self):
        """测试重置"""
        token = CancelToken()
        token.request()
        assert token.is_requested()
        token.reset()
        assert not token.is_requested()


class TestInferHooks:
    """测试InferHooks"""
    
    def test_initial_state(self):
        """测试初始状态"""
        hooks = InferHooks()
        assert hooks.on_frame is None
        assert hooks.on_progress is None
        assert hooks.on_complete is None
        assert hooks.on_error is None
    
    def test_fire_frame(self):
        """测试触发帧事件"""
        hooks = InferHooks()
        called = []
        
        def on_frame(event):
            called.append(event)
        
        hooks.on_frame = on_frame
        
        import numpy as np
        event = FrameEvent(
            frame_idx=0,
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            n_detections=5,
        )
        hooks.fire_frame(event)
        
        assert len(called) == 1
        assert called[0].frame_idx == 0
        assert called[0].n_detections == 5
    
    def test_fire_complete(self):
        """测试触发完成事件"""
        hooks = InferHooks()
        called = []
        
        def on_complete(result):
            called.append(result)
        
        hooks.on_complete = on_complete
        hooks.fire_complete({"success": True})
        
        assert len(called) == 1
        assert called[0]["success"] is True
    
    def test_fire_error(self):
        """测试触发错误事件"""
        hooks = InferHooks()
        called = []
        
        def on_error(error):
            called.append(error)
        
        hooks.on_error = on_error
        hooks.fire_error(ValueError("test error"))
        
        assert len(called) == 1
        assert str(called[0]) == "test error"


class TestInferStats:
    """测试InferStats"""
    
    def test_initial_state(self):
        """测试初始状态"""
        stats = InferStats()
        assert stats.frames == 0
        assert stats.detections == 0
        assert stats.infer_time_sec == 0.0
    
    def test_avg_fps(self):
        """测试平均FPS计算"""
        stats = InferStats(frames=100, infer_time_sec=2.0)
        assert stats.avg_fps == 50.0
    
    def test_avg_latency(self):
        """测试平均延迟计算"""
        stats = InferStats(frames=100, infer_time_sec=1.0)
        assert stats.avg_latency_ms == 10.0
    
    def test_to_dict(self):
        """测试转换为字典"""
        stats = InferStats(
            frames=100,
            detections=50,
            infer_time_sec=1.0,
        )
        d = stats.to_dict()
        assert d["frames"] == 100
        assert d["detections"] == 50
        assert d["avg_fps"] == 100.0
        assert d["avg_latency_ms"] == 10.0


class TestInferResult:
    """测试InferResult"""
    
    def test_success_result(self):
        """测试成功结果"""
        result = InferResult(
            success=True,
            output_dir=Path("/tmp/test"),
            infer_time=1.0,
        )
        assert result.success is True
        assert result.output_dir == Path("/tmp/test")
        assert result.error is None
    
    def test_failure_result(self):
        """测试失败结果"""
        result = InferResult(
            success=False,
            error="test error",
        )
        assert result.success is False
        assert result.error == "test error"


class TestNullSink:
    """测试NullSink"""
    
    def test_write(self):
        """测试写入（应该什么都不做）"""
        sink = NullSink()
        import numpy as np
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        sink.write(None, frame)  # 应该不报错
    
    def test_close(self):
        """测试关闭"""
        sink = NullSink()
        sink.close()  # 应该不报错
