"""
取消令牌

支持优雅取消推理过程。
"""

from __future__ import annotations

from threading import Event


class CancelToken:
    """可取消令牌"""
    
    def __init__(self):
        self._event = Event()
    
    def request(self) -> None:
        """请求取消"""
        self._event.set()
    
    def is_requested(self) -> bool:
        """是否已请求取消"""
        return self._event.is_set()
    
    def reset(self) -> None:
        """重置取消状态"""
        self._event.clear()
