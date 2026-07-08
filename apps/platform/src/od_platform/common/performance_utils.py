"""
性能工具模块 - 通用计时装饰器

负责：
1. 提供函数执行时间计时
2. 支持多次迭代计时
3. 支持自定义日志输出

设计原则：
- 装饰器模式，易于使用
- 支持同步和异步函数
- 计时结果可选输出到 logger 或 print
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable, Optional, TypeVar

# 函数类型变量
F = TypeVar("F", bound=Callable[..., Any])


def time_it(
    iterations: int = 1,
    name: Optional[str] = None,
    logger: Any = None,
    average: bool = True,
) -> Callable[[F], F]:
    """
    计时装饰器
    
    测量函数执行时间，支持多次迭代取平均值。
    
    Args:
        iterations: 迭代次数（>1 时取平均值）
        name: 显示名称，默认使用函数名
        logger: logger 实例，如果为 None 则使用 print
        average: 是否显示平均时间（仅 iterations > 1 时有效）
        
    Returns:
        装饰后的函数
        
    Example:
        >>> @time_it()
        ... def slow_function():
        ...     time.sleep(1)
        
        >>> @time_it(iterations=10, name="训练")
        ... def train():
        ...     ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            display_name = name or func.__name__
            
            if iterations <= 1:
                # 单次执行
                start = time.perf_counter()
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                
                _log_timing(display_name, elapsed, logger)
                return result
            else:
                # 多次迭代
                times = []
                for i in range(iterations):
                    start = time.perf_counter()
                    result = func(*args, **kwargs)
                    elapsed = time.perf_counter() - start
                    times.append(elapsed)
                
                if average:
                    avg_time = sum(times) / len(times)
                    _log_timing(f"{display_name} (avg of {iterations})", avg_time, logger)
                else:
                    for i, t in enumerate(times):
                        _log_timing(f"{display_name} [{i+1}/{iterations}]", t, logger)
                
                return result
        
        # 支持异步函数
        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            display_name = name or func.__name__
            
            if iterations <= 1:
                # 单次执行
                start = time.perf_counter()
                result = await func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                
                _log_timing(display_name, elapsed, logger)
                return result
            else:
                # 多次迭代
                times = []
                for i in range(iterations):
                    start = time.perf_counter()
                    result = await func(*args, **kwargs)
                    elapsed = time.perf_counter() - start
                    times.append(elapsed)
                
                if average:
                    avg_time = sum(times) / len(times)
                    _log_timing(f"{display_name} (avg of {iterations})", avg_time, logger)
                else:
                    for i, t in enumerate(times):
                        _log_timing(f"{display_name} [{i+1}/{iterations}]", t, logger)
                
                return result
        
        # 根据函数类型选择包装器
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper  # type: ignore
        else:
            return wrapper  # type: ignore
    
    return decorator


def _log_timing(name: str, elapsed: float, logger: Any = None) -> None:
    """
    记录计时结果
    
    Args:
        name: 函数名称
        elapsed: 执行时间（秒）
        logger: logger 实例
    """
    if elapsed < 0.001:
        time_str = f"{elapsed * 1_000_000:.1f} µs"
    elif elapsed < 1:
        time_str = f"{elapsed * 1_000:.2f} ms"
    elif elapsed < 60:
        time_str = f"{elapsed:.3f} s"
    else:
        minutes = int(elapsed // 60)
        seconds = elapsed % 60
        time_str = f"{minutes}m {seconds:.1f}s"
    
    message = f"[Timer] {name}: {time_str}"
    
    if logger is not None:
        if hasattr(logger, "info"):
            logger.info(message)
        else:
            logger(message)
    else:
        print(message)


def measure_time(func: F) -> F:
    """
    简单计时装饰器（无参数版本）
    
    Example:
        >>> @measure_time
        ... def slow_function():
        ...     time.sleep(1)
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        _log_timing(func.__name__, elapsed)
        return result
    
    @functools.wraps(func)
    async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = await func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        _log_timing(func.__name__, elapsed)
        return result
    
    import asyncio
    if asyncio.iscoroutinefunction(func):
        return async_wrapper  # type: ignore
    else:
        return wrapper  # type: ignore


class Timer:
    """
    上下文管理器计时器
    
    Example:
        >>> with Timer("训练"):
        ...     train_model()
        [Timer] 训练: 12.345 s
    """
    
    def __init__(self, name: str = "Operation", logger: Any = None):
        """
        初始化计时器
        
        Args:
            name: 操作名称
            logger: logger 实例
        """
        self.name = name
        self.logger = logger
        self.start_time: float = 0
        self.elapsed: float = 0
    
    def __enter__(self) -> Timer:
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.elapsed = time.perf_counter() - self.start_time
        _log_timing(self.name, self.elapsed, self.logger)
