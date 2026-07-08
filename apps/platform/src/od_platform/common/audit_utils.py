"""
审计上下文采集模块

负责：
1. 采集执行环境信息（用户、主机、OS、Python、git commit）
2. 结构化审计日志落盘
3. 与业务日志隔离（写入 META_LOGGING_DIR）

设计原则：
- 审计日志独立于业务日志
- 采集时机：任何破坏性动作之前
- 降级处理：git不可用时返回 "unknown"
"""

from __future__ import annotations

import getpass
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _safe_get_user() -> str:
    """
    安全获取当前用户名
    
    Returns:
        用户名字符串，失败时返回 "unknown"
    """
    try:
        return getpass.getuser()
    except Exception:
        return "unknown"


def _git_commit(repo_dir: Path | None = None) -> str:
    """
    获取当前git commit hash
    
    Args:
        repo_dir: git仓库目录，默认为当前文件所在目录
        
    Returns:
        commit hash字符串，失败时返回 "unknown"
    """
    if repo_dir is None:
        repo_dir = Path(__file__).resolve().parent.parent.parent
    
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
    
    return "unknown"


def _audit_context() -> dict[str, Any]:
    """
    采集结构化审计上下文
    
    Returns:
        包含11个字段的字典：
        - timestamp: UTC ISO格式时间戳
        - tool_name: 工具名称
        - tool_version: 工具版本
        - user: 当前用户名
        - hostname: 主机名
        - cwd: 当前工作目录
        - root_dir: 项目根目录
        - argv: 命令行参数
        - os_info: 操作系统信息
        - python_version: Python版本
        - git_commit: git commit hash
    """
    from od_platform.common.paths import ROOT_DIR
    from od_platform._version import __version__
    
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool_name": "reset_project",
        "tool_version": __version__,
        "user": _safe_get_user(),
        "hostname": socket.gethostname(),
        "cwd": str(Path.cwd()),
        "root_dir": str(ROOT_DIR),
        "argv": list(sys.argv),
        "os_info": platform.platform(),
        "python_version": platform.python_version(),
        "git_commit": _git_commit(ROOT_DIR),
    }


def write_audit_log(
    audit_data: dict[str, Any],
    log_dir: Path,
    action: str = "reset",
) -> Path:
    """
    写入审计日志文件
    
    Args:
        audit_data: 审计上下文数据
        log_dir: 日志目录（应为 META_LOGGING_DIR）
        action: 操作类型
        
    Returns:
        审计日志文件路径
    """
    import json
    
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_file = log_dir / f"audit_{action}_{timestamp}.log"
    
    content = {
        "AUDIT": True,
        "action": action,
        **audit_data,
    }
    
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"[AUDIT] {json.dumps(content, ensure_ascii=False, indent=2)}\n")
    
    return log_file
