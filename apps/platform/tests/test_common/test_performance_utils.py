"""
performance_utils 模块单元测试

测试内容：
1. time_it 装饰器
2. measure_time 装饰器
3. Timer 上下文管理器
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# 添加测试路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from od_platform.common.performance_utils import (
    time_it,
    measure_time,
    Timer,
)


class TestTimeIt:
    """测试 time_it 装饰器"""
    
    def test_basic_usage(self):
        """测试基本用法"""
        @time_it()
        def slow_function():
            time.sleep(0.01)
            return "done"
        
        result = slow_function()
        assert result == "done"
    
    def test_with_name(self):
        """测试自定义名称"""
        @time_it(name="自定义名称")
        def slow_function():
            time.sleep(0.01)
        
        slow_function()
    
    def test_with_iterations(self):
        """测试多次迭代"""
        @time_it(iterations=3)
        def slow_function():
            time.sleep(0.01)
        
        slow_function()
    
    def test_with_logger(self):
        """测试自定义 logger"""
        logs = []
        
        def mock_logger(msg):
            logs.append(msg)
        
        @time_it(logger=mock_logger)
        def slow_function():
            time.sleep(0.01)
        
        slow_function()
        assert len(logs) > 0
        assert "[Timer]" in logs[0]


class TestMeasureTime:
    """测试 measure_time 装饰器"""
    
    def test_basic_usage(self):
        """测试基本用法"""
        @measure_time
        def slow_function():
            time.sleep(0.01)
            return "done"
        
        result = slow_function()
        assert result == "done"


class TestTimer:
    """测试 Timer 上下文管理器"""
    
    def test_basic_usage(self):
        """测试基本用法"""
        with Timer("测试操作"):
            time.sleep(0.01)
    
    def test_elapsed_time(self):
        """测试 elapsed 时间"""
        with Timer("测试操作") as timer:
            time.sleep(0.01)
        
        assert timer.elapsed > 0
        assert timer.elapsed < 1  # 应该小于1秒
    
    def test_with_logger(self):
        """测试自定义 logger"""
        logs = []
        
        def mock_logger(msg):
            logs.append(msg)
        
        with Timer("测试操作", logger=mock_logger):
            time.sleep(0.01)
        
        assert len(logs) > 0
        assert "[Timer]" in logs[0]
