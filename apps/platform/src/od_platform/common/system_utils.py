"""
系统信息模块 - 环境快照采集

负责：
1. 采集操作系统信息
2. 采集 Python 环境信息
3. 采集 GPU 信息
4. 采集内存信息
5. 采集 PyTorch/Ultralytics 版本

设计原则：
- 软依赖：torch/ultralytics/cv2 可选，缺失时优雅降级
- 一次采集，多次复用
- 支持审计快照
"""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class SystemInfo:
    """
    系统信息快照
    
    Attributes:
        os_name: 操作系统名称
        os_version: 操作系统版本
        python_version: Python 版本
        python_path: Python 解释器路径
        hostname: 主机名
        cpu_count: CPU 核心数
        gpu_available: GPU 是否可用
        gpu_count: GPU 数量
        gpu_names: GPU 名称列表
        torch_version: PyTorch 版本
        ultralytics_version: Ultralytics 版本
        memory_total_gb: 总内存（GB）
        memory_available_gb: 可用内存（GB）
    """
    os_name: str
    os_version: str
    python_version: str
    python_path: str
    hostname: str
    cpu_count: int
    gpu_available: bool
    gpu_count: int
    gpu_names: list[str]
    torch_version: Optional[str]
    ultralytics_version: Optional[str]
    memory_total_gb: float
    memory_available_gb: float


def _get_os_info() -> tuple[str, str]:
    """获取操作系统信息"""
    return platform.system(), platform.version()


def _get_python_info() -> tuple[str, str]:
    """获取 Python 信息"""
    return sys.version, sys.executable


def _get_hostname() -> str:
    """获取主机名"""
    return platform.node()


def _get_cpu_count() -> int:
    """获取 CPU 核心数"""
    import os
    return os.cpu_count() or 1


def _format_size(bytes_size: int | float | None) -> str:
    """简洁的字节单位格式化"""
    if bytes_size is None or not isinstance(bytes_size, (int, float)):
        return "N/A"
    if bytes_size >= 1024 ** 3:
        return f"{bytes_size / (1024 ** 3):.2f} GB"
    if bytes_size >= 1024 ** 2:
        return f"{bytes_size / (1024 ** 2):.2f} MB"
    if bytes_size >= 1024:
        return f"{bytes_size / 1024:.2f} KB"
    return f"{bytes_size} B"


def _get_gpu_info() -> tuple[bool, int, list[str]]:
    """
    获取 GPU 信息
    
    Returns:
        (是否可用, GPU 数量, GPU 名称列表)
    """
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
            return True, gpu_count, gpu_names
    except ImportError:
        pass
    
    return False, 0, []


def _get_torch_version() -> Optional[str]:
    """获取 PyTorch 版本"""
    try:
        import torch
        return torch.__version__
    except ImportError:
        return None


def _get_ultralytics_version() -> Optional[str]:
    """获取 Ultralytics 版本"""
    try:
        import ultralytics
        return ultralytics.__version__
    except ImportError:
        return None


def _get_memory_info() -> tuple[float, float]:
    """
    获取内存信息
    
    Returns:
        (总内存 GB, 可用内存 GB)
    """
    try:
        import psutil
        mem = psutil.virtual_memory()
        return mem.total / (1024**3), mem.available / (1024**3)
    except ImportError:
        # 如果没有 psutil，尝试其他方法
        try:
            import os
            if platform.system() == "Linux":
                with open("/proc/meminfo", "r") as f:
                    lines = f.readlines()
                    mem_total = 0
                    mem_available = 0
                    for line in lines:
                        if line.startswith("MemTotal:"):
                            mem_total = int(line.split()[1]) / (1024**2)
                        elif line.startswith("MemAvailable:"):
                            mem_available = int(line.split()[1]) / (1024**2)
                    return mem_total, mem_available
            elif platform.system() == "Darwin":
                # macOS
                import subprocess
                result = subprocess.run(
                    ["sysctl", "-n", "hw.memsize"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                mem_total = int(result.stdout.strip()) / (1024**3)
                # macOS 没有简单的方法获取可用内存，返回总内存的 50% 作为估算
                return mem_total, mem_total * 0.5
        except Exception:
            pass
    
    return 0.0, 0.0


def get_basic_device_info() -> SystemInfo:
    """
    获取基本设备信息
    
    Returns:
        SystemInfo 实例
    """
    os_name, os_version = _get_os_info()
    python_version, python_path = _get_python_info()
    hostname = _get_hostname()
    cpu_count = _get_cpu_count()
    gpu_available, gpu_count, gpu_names = _get_gpu_info()
    torch_version = _get_torch_version()
    ultralytics_version = _get_ultralytics_version()
    memory_total_gb, memory_available_gb = _get_memory_info()
    
    return SystemInfo(
        os_name=os_name,
        os_version=os_version,
        python_version=python_version.split()[0],  # 只取版本号
        python_path=python_path,
        hostname=hostname,
        cpu_count=cpu_count,
        gpu_available=gpu_available,
        gpu_count=gpu_count,
        gpu_names=gpu_names,
        torch_version=torch_version,
        ultralytics_version=ultralytics_version,
        memory_total_gb=round(memory_total_gb, 2),
        memory_available_gb=round(memory_available_gb, 2),
    )


def get_device_info_dict() -> Dict[str, Any]:
    """
    获取设备信息字典（用于审计快照）
    
    Returns:
        设备信息字典
    """
    info = get_basic_device_info()
    return {
        "os": f"{info.os_name} {info.os_version}",
        "python": info.python_version,
        "hostname": info.hostname,
        "cpu_count": info.cpu_count,
        "gpu": {
            "available": info.gpu_available,
            "count": info.gpu_count,
            "names": info.gpu_names,
        },
        "torch_version": info.torch_version,
        "ultralytics_version": info.ultralytics_version,
        "memory": {
            "total_gb": info.memory_total_gb,
            "available_gb": info.memory_available_gb,
        },
    }


def log_device_info(logger: Any = None) -> None:
    """
    打印设备信息
    
    Args:
        logger: logger 实例，如果为 None 则使用 print
    """
    info = get_basic_device_info()
    
    output_func = logger.info if logger else print
    
    output_func("=" * 60)
    output_func("System Information")
    output_func("=" * 60)
    output_func(f"OS:             {info.os_name} {info.os_version}")
    output_func(f"Python:         {info.python_version}")
    output_func(f"Hostname:       {info.hostname}")
    output_func(f"CPU Cores:      {info.cpu_count}")
    output_func(f"Memory:         {info.memory_available_gb:.2f} GB / {info.memory_total_gb:.2f} GB")
    
    if info.gpu_available:
        output_func(f"GPU:            {info.gpu_count} device(s)")
        for i, name in enumerate(info.gpu_names):
            output_func(f"  GPU {i}:       {name}")
    else:
        output_func("GPU:            Not available")
    
    if info.torch_version:
        output_func(f"PyTorch:        {info.torch_version}")
    else:
        output_func("PyTorch:        Not installed")
    
    if info.ultralytics_version:
        output_func(f"Ultralytics:    {info.ultralytics_version}")
    else:
        output_func("Ultralytics:    Not installed")
    
    output_func("=" * 60)
