"""
日志系统模块 - ODPlatform 命名 Logger 架构

设计哲学:
- 业务模块: 顶部一行 logger = logging.getLogger(__name__), 不配 handler
- 本模块: 提供 get_logger(), 把 handler 挂到根 logger "od_platform" 上
- CLI 入口: 调用一次 get_logger() 完成 handler 装配,
            之后所有 getLogger(__name__) 通过冒泡机制自动继承

负责：
1. 配置项目根 logger（命名 logger 架构）
2. 提供彩色控制台输出（colorlog）
3. 提供文件日志记录
4. 支持 CJK 字符对齐
"""

from __future__ import annotations

import logging
import os
import platform
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Optional

from colorlog import ColoredFormatter

from od_platform.common.string_utils import pad_to_width

# ============================================================
# 常量
# ============================================================

# 项目根 logger 名 = 顶层 Python 包名
# 业务模块写 getLogger("od_platform.xxx.yyy") 会通过冒泡找到这里挂的 handler
ROOT_LOGGER_NAME: str = "od_platform"
LEVEL_WIDTH: int = 8
FILENAME_WIDTH: int = 25
LINENO_WIDTH: int = 4


# ============================================================
# 彩色 Formatter（支持 CJK 对齐）
# ============================================================

class AlignedColoredFormatter(ColoredFormatter):
    """支持 CJK 显示宽度的彩色日志 Formatter。"""

    def format(self, record: logging.LogRecord) -> str:
        record.levelname_aligned = pad_to_width(record.levelname, LEVEL_WIDTH)
        record.filename_aligned = pad_to_width(record.filename, FILENAME_WIDTH)
        record.lineno_aligned = pad_to_width(str(record.lineno), LINENO_WIDTH)
        return super().format(record)


# ============================================================
# Logger 配置
# ============================================================

def get_logger(
    base_path: Path,
    log_type: str = "general",
    model_name: Optional[str] = None,
    log_level: int = logging.INFO,
    temp_log: bool = False,
    encoding: str = "utf-8",
    logger_name: str = ROOT_LOGGER_NAME,
    prelude_lines: Optional[Sequence[str]] = None,
    include_pid: bool = False,
    reset_handlers: bool = False,
    filename_stem: Optional[str] = None,
) -> logging.Logger:
    """
    配置项目【根 logger】, 挂上 console + file handler。
    
    Args:
        base_path: 日志根目录(通常是 paths.LOGGING_DIR)
        log_type: 日志类型,如 "init_project" / "train" / "val"
        model_name: 模型名(如 "yolo11n"),会拼到日志文件名里
        log_level: 日志级别(默认 INFO)
        temp_log: 是否标记为临时日志(文件名前缀变成 "temp")
        encoding: 文件编码(默认 utf-8)
        logger_name: 要配置的 logger 名(默认是根 logger "od_platform")
        prelude_lines: 写在标准日志前面的原始文本行,用于审计上下文等场景
        include_pid: 是否在日志文件名末尾追加当前进程 PID
        reset_handlers: 是否先移除并关闭已有 handler,用于同进程多次独立审计日志
        filename_stem: 显式指定日志文件名(不含 .log),用于训练运行号等精确命名
        
    Returns:
        配置好的 logger 实例
    """
    # ============================================================
    # 1. 获取/复用命名 Logger
    # ============================================================
    logger = logging.getLogger(logger_name)
    # 幂等保护: getLogger 是 singleton——同一个 logger_name 多次调用拿到同一对象。
    # 第一次配好 handler 后, 后续调用直接返回, 避免重复挂(否则同一条日志被打 N 遍)。
    if reset_handlers and logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
    if logger.handlers:
        return logger

    logger.setLevel(log_level)
    logger.propagate = False  # 根 logger 不再向上冒泡(避免与 Python 默认 root 重复输出)

    # ============================================================
    # 2. 准备日志目录
    # ============================================================
    log_dir: Path = base_path / log_type
    log_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 3. 构造日志文件名: 默认 <prefix>_<timestamp>[_<model>].log
    #    调用方也可传 filename_stem 来精确控制文件名。
    # ============================================================
    if filename_stem:
        safe_stem = _safe_filename_part(filename_stem)
        log_file: Path = log_dir / f"{safe_stem}.log"
    else:
        timestamp: str = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:21]
        prefix = "temp" if temp_log else log_type.replace("_", "-")

        filename_parts = [prefix, timestamp]
        if model_name:
            filename_parts.append(_safe_filename_part(model_name))
        if include_pid:
            filename_parts.append(str(os.getpid()))
        log_file = log_dir / ("_".join(filename_parts) + ".log")

    # ============================================================
    # 4. 文件 Handler(完整格式, 含 logger 名 / 行号 / 函数名)
    # ============================================================
    # %(name)s 会输出 logger 名, 比如 "od_platform.cli.init_project"
    # ——这正是 getLogger(__name__) 设计带来的福利:一眼看出日志来源模块
    file_formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)-8s - "
            "%(filename)s:%(lineno)d - %(funcName)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_file, encoding=encoding)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    if prelude_lines:
        if file_handler.stream is None:
            raise RuntimeError(f"日志文件流未打开: {log_file}")
        for line in prelude_lines:
            file_handler.stream.write(f"{line}\n")
        file_handler.flush()

    # ============================================================
    # 5. 控制台 Handler(彩色 + 紧凑格式)
    # ============================================================
    console_formatter = AlignedColoredFormatter(
        "%(log_color)s%(asctime)s%(reset)s "
        "%(log_color)s[%(levelname_aligned)s]%(reset)s "
        "%(cyan)s%(filename_aligned)s%(reset)s:"
        "%(blue)s%(lineno_aligned)s%(reset)s "
        "%(log_color)s│ %(message)s%(reset)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        log_colors={
            "DEBUG":    "white",
            "INFO":     "green",
            "WARNING":  "yellow",
            "ERROR":    "red",
            "CRITICAL": "bold_red,bg_white",
        },
        style='%'
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # ============================================================
    # 6. 初始化信息
    # ============================================================
    logger.info('=' * 60)
    logger.info("日志系统初始化完成")
    logger.info(f"运行环境: {platform.system()} {platform.release()}")
    logger.info(f"阶段类型: {log_type}")
    logger.info(f"日志文件: {log_file}")
    logger.info(f"日志级别: {logging.getLevelName(log_level)}")
    logger.info(f"模型名称: {model_name or '无'}")
    logger.info('=' * 60)

    return logger


def _safe_filename_part(value: str) -> str:
    """
    过滤非法字符，生成安全的文件名部分
    
    Args:
        value: 原始字符串
        
    Returns:
        安全的文件名部分
    """
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in value.strip())
    return safe.strip("_-") or "log"


if __name__ == "__main__":
    # 模块自测——演示"基础设施装 handler + 业务模块发声"的标准用法
    from od_platform.common.paths import LOGGING_DIR

    # 第一步: 装配根 logger 的 handler(这是 CLI 入口该做的事, 这里只是自测演示)
    get_logger(base_path=LOGGING_DIR, log_type="test", temp_log=True)

    # 第二步: 业务代码就这样写——拿一个 __name__ logger, 直接发声
    test_logger = logging.getLogger(__name__)
    test_logger.debug("这是 DEBUG (默认 INFO 级别看不到)")
    test_logger.info("这是 INFO")
    test_logger.warning("这是 WARNING")
    test_logger.error("这是 ERROR")
