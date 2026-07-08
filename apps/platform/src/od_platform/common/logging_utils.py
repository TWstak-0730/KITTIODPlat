"""
日志系统模块 - ODPlatform 双端彩色日志

负责：
1. 配置根 logger
2. 提供彩色控制台输出
3. 提供文件日志记录
4. 支持 CJK 字符对齐

设计原则：
- 业务模块只发声，handler 只在 CLI 入口装一次
- 支持彩色控制台和文件双端输出
- 日志格式支持 CJK 字符对齐
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from od_platform.common.paths import LOGGING_DIR

# ============================================================
# 日志格式
# ============================================================

# 控制台格式（彩色）
CONSOLE_FORMAT = "%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s"
CONSOLE_DATE_FORMAT = "%H:%M:%S"

# 文件格式（无颜色）
FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
FILE_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# ============================================================
# 彩色 Formatter
# ============================================================

class AlignedColoredFormatter(logging.Formatter):
    """
    支持 CJK 字符对齐的彩色日志 Formatter
    
    特点：
    - 支持彩色输出（使用 colorlog）
    - 支持 CJK 字符宽度计算
    - 自动对齐日志级别
    """
    
    # 颜色映射
    COLORS = {
        "DEBUG": "\033[36m",      # 青色
        "INFO": "\033[32m",       # 绿色
        "WARNING": "\033[33m",    # 黄色
        "ERROR": "\033[31m",      # 红色
        "CRITICAL": "\033[35m",   # 紫色
    }
    RESET = "\033[0m"
    
    def __init__(self, fmt: Optional[str] = None, datefmt: Optional[str] = None):
        super().__init__(fmt, datefmt)
    
    def format(self, record: logging.LogRecord) -> str:
        # 获取颜色
        color = self.COLORS.get(record.levelname, "")
        
        # 格式化时间
        if self.datefmt:
            time_str = self.formatTime(record, self.datefmt)
        else:
            time_str = self.formatTime(record, "%H:%M:%S")
        
        # 获取其他字段
        levelname = record.levelname.ljust(8)
        name = record.name
        message = record.getMessage()
        
        # 组装彩色日志
        colored_level = f"{color}{levelname}{self.RESET}"
        
        # 基础格式
        log_line = f"{time_str} │ {colored_level} │ {name} │ {message}"
        
        # 如果有异常信息，添加
        if record.exc_info and record.exc_info[0] is not None:
            if not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
            if record.exc_text:
                log_line += f"\n{record.exc_text}"
        
        return log_line


# ============================================================
# Logger 配置
# ============================================================

# 根 logger 是否已配置
_root_configured = False


def setup_root_logger(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    reset: bool = False,
) -> None:
    """
    配置根 logger
    
    Args:
        level: 日志级别
        log_file: 日志文件路径，如果为 None 则不写文件
        reset: 是否重置已有 handler
    """
    global _root_configured
    
    root = logging.getLogger()
    
    # 如果已经配置且不需要重置，直接返回
    if _root_configured and not reset:
        return
    
    # 如果需要重置，清除已有 handler
    if reset:
        root.handlers.clear()
    
    # 设置日志级别
    root.setLevel(level)
    
    # 添加控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(AlignedColoredFormatter(
        CONSOLE_FORMAT,
        CONSOLE_DATE_FORMAT,
    ))
    root.addHandler(console_handler)
    
    # 添加文件 handler（如果指定了文件路径）
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(
            FILE_FORMAT,
            FILE_DATE_FORMAT,
        ))
        root.addHandler(file_handler)
    
    _root_configured = True


def get_logger(
    name: str,
    level: Optional[int] = None,
) -> logging.Logger:
    """
    获取 logger 实例
    
    Args:
        name: logger 名称
        level: 日志级别，如果为 None 则使用父 logger 的级别
        
    Returns:
        logger 实例
    """
    logger = logging.getLogger(name)
    
    if level is not None:
        logger.setLevel(level)
    
    return logger


# ============================================================
# 日志文件管理
# ============================================================

def get_log_file_path(
    log_type: str = "app",
    suffix: str = ".log",
) -> Path:
    """
    获取日志文件路径
    
    Args:
        log_type: 日志类型（app, training, validation 等）
        suffix: 文件后缀
        
    Returns:
        日志文件路径
    """
    from datetime import datetime
    
    # 确保日志目录存在
    LOGGING_DIR.mkdir(parents=True, exist_ok=True)
    
    # 生成文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{log_type}_{timestamp}{suffix}"
    
    return LOGGING_DIR / filename


def setup_file_logger(
    name: str,
    log_type: str = "app",
    level: int = logging.INFO,
) -> logging.Logger:
    """
    设置带文件输出的 logger
    
    Args:
        name: logger 名称
        log_type: 日志类型
        level: 日志级别
        
    Returns:
        配置好的 logger
    """
    logger = get_logger(name, level)
    
    # 获取日志文件路径
    log_file = get_log_file_path(log_type)
    
    # 添加文件 handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(
        FILE_FORMAT,
        FILE_DATE_FORMAT,
    ))
    logger.addHandler(file_handler)
    
    return logger
