"""
日志文件重命名

训练后把日志文件名跟save_dir对齐。
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path

from od_platform.common.paths import LOGGING_DIR

logger = logging.getLogger(__name__)


def rename_log_to_save_dir(
    save_dir: Path,
    model_stem: str,
    log_dir: Path | None = None,
) -> Path | None:
    """
    重命名日志文件，使其与save_dir对齐
    
    三步走：
    1. 找到当前日志文件的handler
    2. 物理重命名文件
    3. 更新handler指向新文件
    
    Args:
        save_dir: 训练保存目录
        model_stem: 模型文件名（不含扩展名）
        log_dir: 日志目录（默认使用LOGGING_DIR）
        
    Returns:
        新的日志文件路径，失败返回None
    """
    if log_dir is None:
        log_dir = LOGGING_DIR
    
    try:
        # 1. 找到当前日志文件
        root_logger = logging.getLogger("od_platform")
        current_log_path = None
        
        for handler in root_logger.handlers:
            if isinstance(handler, logging.FileHandler) and hasattr(handler, "baseFilename"):
                current_log_path = Path(handler.baseFilename)
                break
        
        if current_log_path is None or not current_log_path.exists():
            logger.warning("未找到日志文件")
            return None
        
        # 2. 构造新文件名
        # 从原文件名中提取时间戳
        original_name = current_log_path.stem
        # 格式: train_20260708-185235-08714
        parts = original_name.split("_", 1)
        if len(parts) > 1:
            timestamp_part = parts[1]
        else:
            timestamp_part = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:21]
        
        # 新文件名: train_<timestamp>_<model_stem>.log
        new_filename = f"train_{timestamp_part}_{model_stem}.log"
        new_log_path = current_log_path.parent / new_filename
        
        # 3. 物理重命名
        shutil.move(str(current_log_path), str(new_log_path))
        logger.info(f"日志文件已重命名: {current_log_path.name} -> {new_filename}")
        
        # 4. 更新handler指向新文件
        for handler in root_logger.handlers:
            if isinstance(handler, logging.FileHandler) and hasattr(handler, "baseFilename"):
                if Path(handler.baseFilename) == new_log_path:
                    # 关闭旧handler，创建新handler
                    old_stream = handler.stream
                    if old_stream:
                        old_stream.close()
                    
                    # 更新baseFilename
                    handler.baseFilename = str(new_log_path)
                    
                    # 重新打开文件
                    import io
                    handler.stream = io.open(
                        str(new_log_path),
                        mode=handler.mode,
                        encoding=handler.encoding,
                    )
                    break
        
        return new_log_path
        
    except Exception as e:
        logger.warning(f"日志重命名失败: {e}")
        return None
