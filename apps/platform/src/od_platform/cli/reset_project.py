"""
项目重置 CLI 入口

负责：
1. 安全清理运行时产物
2. 双层防护（Allowlist + Denylist）
3. 审计日志记录
4. 交互式确认

退出码：
- 0: dry-run完成 / 用户取消 / 删除全部成功
- 1: 删除部分失败
- 2: 删除全部失败 / 参数错误 / 双层防护拦截
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from od_platform.common.paths import (
    ROOT_DIR,
    META_LOGGING_DIR,
    get_dirs_to_reset,
    is_protected,
)
from od_platform.common.audit_utils import _audit_context, write_audit_log
from od_platform.common.string_utils import format_table_row, format_table_separator

# ============================================================
# 常量
# ============================================================

LINE_WIDTH: int = 70
LARGE_DIR_BYTES: int = 1024**3  # 1 GiB
RESET_LOGGER_NAME: str = "od_platform.cli.reset_project"


# ============================================================
# 数据类
# ============================================================

@dataclass(frozen=True)
class DirScan:
    """目录扫描结果"""
    path: Path
    file_count: int | None
    total_bytes: int | None
    warning: str | None = None


@dataclass(frozen=True)
class DeleteFailure:
    """删除失败记录"""
    path: Path
    error: str


# ============================================================
# 辅助函数
# ============================================================

def _relative(path: Path) -> str:
    """返回相对于ROOT_DIR的路径字符串"""
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def _scan_dir(path: Path) -> DirScan:
    """
    扫描目录，统计文件数和字节数
    
    Args:
        path: 要扫描的目录
        
    Returns:
        DirScan结果
    """
    if not path.exists():
        return DirScan(path=path, file_count=0, total_bytes=0)
    
    if not path.is_dir():
        return DirScan(path=path, file_count=None, total_bytes=None, warning="不是目录")
    
    file_count = 0
    total_bytes = 0
    
    try:
        for item in path.rglob("*"):
            if item.is_file():
                file_count += 1
                try:
                    total_bytes += item.stat().st_size
                except OSError:
                    pass
    except OSError as e:
        return DirScan(path=path, file_count=None, total_bytes=None, warning=str(e))
    
    warning = None
    if total_bytes >= LARGE_DIR_BYTES:
        size_gb = total_bytes / (1024**3)
        warning = f"大目录预警: {size_gb:.2f} GiB"
    
    return DirScan(path=path, file_count=file_count, total_bytes=total_bytes, warning=warning)


def _has_deletable_content(scan: DirScan) -> bool:
    """检查是否有可删除的内容"""
    return scan.file_count is not None and scan.file_count > 0


def _format_size(size_bytes: int | None) -> str:
    """格式化文件大小"""
    if size_bytes is None:
        return "N/A"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / (1024**2):.1f} MB"
    else:
        return f"{size_bytes / (1024**3):.2f} GB"


def _print_plan(scans: Iterable[DirScan], dry_run: bool) -> None:
    """
    打印删除计划
    
    Args:
        scans: 目录扫描结果列表
        dry_run: 是否为dry-run模式
    """
    scan_list = list(scans)
    
    print()
    if dry_run:
        print("=" * LINE_WIDTH)
        print("删除计划预览 (dry-run)".center(LINE_WIDTH))
        print("=" * LINE_WIDTH)
    else:
        print("=" * LINE_WIDTH)
        print("删除计划".center(LINE_WIDTH))
        print("=" * LINE_WIDTH)
    
    # 表头
    widths = [35, 10, 12, 13]
    aligns = ['left', 'right', 'right', 'right']
    print(format_table_row(['目录', '文件数', '大小', '状态'], widths, aligns))
    print(format_table_separator(widths))
    
    for scan in scan_list:
        rel_path = _relative(scan.path)
        file_count = str(scan.file_count) if scan.file_count is not None else "N/A"
        size_str = _format_size(scan.total_bytes)
        
        if scan.warning:
            status = "⚠️ 警告"
        elif scan.file_count == 0:
            status = "空"
        else:
            status = "待删除"
        
        print(format_table_row([rel_path, file_count, size_str, status], widths, aligns))
        
        if scan.warning:
            print(f"  ⚠️ {scan.warning}")
    
    print("=" * LINE_WIDTH)
    print()


def _confirm(target_count: int) -> bool:
    """
    交互式二次确认
    
    Args:
        target_count: 待删除目录数量
        
    Returns:
        True确认删除，False取消
    """
    print()
    print("⚠️ " * 20)
    print(f"即将删除 {target_count} 个目录中的所有文件！")
    print("此操作不可逆！")
    print("⚠️ " * 20)
    print()
    
    try:
        user_input = input("请输入大写 RESET 确认删除（其他任意输入取消）: ")
        return user_input == "RESET"
    except (EOFError, KeyboardInterrupt):
        print("\n用户取消")
        return False


def _on_rm_error(func, path, exc_info):
    """
    删除错误回调（处理Windows只读文件）
    
    Args:
        func: 删除函数
        path: 文件路径
        exc_info: 异常信息
    """
    exc_type = exc_info[0]
    if exc_type is PermissionError or (hasattr(exc_info[1], 'winerror') and exc_info[1].winerror == 5):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except Exception:
            pass


def _delete_runtime_path(path: Path) -> tuple[bool, str]:
    """
    删除单个运行时路径
    
    Args:
        path: 要删除的路径
        
    Returns:
        (是否成功, 错误信息)
    """
    if not path.exists():
        return True, ""
    
    try:
        if path.is_dir():
            shutil.rmtree(path, onerror=_on_rm_error)
        else:
            path.unlink()
        return True, ""
    except Exception as e:
        return False, str(e)


def _execute_deletion(scans: Iterable[DirScan]) -> tuple[list[Path], list[DeleteFailure]]:
    """
    执行删除操作
    
    Args:
        scans: 目录扫描结果列表
        
    Returns:
        (成功删除的路径列表, 失败记录列表)
    """
    scan_list = list(scans)
    total = len(scan_list)
    success = []
    failures = []
    
    print()
    print("执行删除".center(LINE_WIDTH, '='))
    
    for i, scan in enumerate(scan_list, 1):
        rel_path = _relative(scan.path)
        print(f"[{i}/{total}] 删除: {rel_path}...", end=" ")
        
        if not _has_deletable_content(scan):
            print("跳过（空目录）")
            continue
        
        ok, error = _delete_runtime_path(scan.path)
        if ok:
            print("✓")
            success.append(scan.path)
        else:
            print(f"✗ 失败: {error}")
            failures.append(DeleteFailure(path=scan.path, error=error))
    
    print("=" * LINE_WIDTH)
    return success, failures


def _validate_targets(targets: Iterable[Path]) -> list[Path]:
    """
    验证目标目录（双层防护第二层）
    
    Args:
        targets: 待验证的目标目录
        
    Returns:
        验证通过的目录列表
        
    Raises:
        SystemExit: 发现受保护目录时终止
    """
    validated = []
    
    for target in targets:
        if is_protected(target):
            print(f"🚫 安全拦截: {_relative(target)} 是受保护目录，整体中止！")
            raise SystemExit(2)
        validated.append(target)
    
    return validated


def _print_summary(success: list[Path], failures: list[DeleteFailure]) -> None:
    """
    打印执行汇总
    
    Args:
        success: 成功删除的路径列表
        failures: 失败记录列表
    """
    print()
    print("执行汇总".center(LINE_WIDTH, '='))
    print(f"成功删除: {len(success)} 个目录")
    
    if failures:
        print(f"删除失败: {len(failures)} 个目录")
        for f in failures:
            print(f"  - {_relative(f.path)}: {f.error}")
    else:
        print("删除失败: 0 个目录")
    
    print("=" * LINE_WIDTH)


def _setup_reset_logger():
    """配置重置专用日志器（写入 META_LOGGING_DIR）"""
    import logging
    from od_platform.common.logging_utils import get_logger
    
    get_logger(
        base_path=META_LOGGING_DIR,
        log_type="reset",
        temp_log=False,
        reset_handlers=True,
    )


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-reset",
        description="安全清理ODPlatform运行时产物",
    )
    
    parser.add_argument(
        "--yes",
        action="store_true",
        help="真正执行删除（默认为dry-run）",
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="跳过交互确认（仅--yes时有效）",
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="显式dry-run模式",
    )
    
    return parser


# ============================================================
# 主业务函数
# ============================================================

def reset_project(
    yes: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> int:
    """
    项目重置主流程
    
    Args:
        yes: 是否真正执行删除
        force: 是否跳过交互确认
        dry_run: 是否为dry-run模式
        
    Returns:
        退出码
    """
    # 参数冲突处理：dry-run优先
    if dry_run and yes:
        print("⚠️ 警告: --dry-run 和 --yes 同时指定，以 --dry-run 为准")
        yes = False
    
    # 如果未指定--yes，默认为dry-run
    if not yes:
        dry_run = True
    
    # 配置日志
    _setup_reset_logger()
    
    # 采集审计上下文（在任何破坏性动作之前）
    audit_data = _audit_context()
    
    print()
    print("=" * LINE_WIDTH)
    print("ODPlatform 项目重置".center(LINE_WIDTH))
    print("=" * LINE_WIDTH)
    print(f"项目根目录: {ROOT_DIR}")
    print(f"模式: {'dry-run（预览）' if dry_run else '真实删除'}")
    print("=" * LINE_WIDTH)
    
    # 1. 获取待重置目录列表
    targets = get_dirs_to_reset()
    
    # 2. 双层防护第二层验证
    try:
        validated_targets = _validate_targets(targets)
    except SystemExit:
        # 记录审计日志
        write_audit_log(audit_data, META_LOGGING_DIR, action="reset_blocked")
        raise
    
    # 3. 扫描目录
    scans = [_scan_dir(t) for t in validated_targets]
    
    # 4. 打印删除计划
    _print_plan(scans, dry_run)
    
    # 5. 如果是dry-run，到此结束
    if dry_run:
        print("💡 这是 dry-run（默认行为）。要真正执行删除，请加 --yes")
        write_audit_log(audit_data, META_LOGGING_DIR, action="reset_dryrun")
        return 0
    
    # 6. 交互式确认
    if not force:
        deletable_count = sum(1 for s in scans if _has_deletable_content(s))
        if deletable_count > 0 and not _confirm(deletable_count):
            print("用户取消")
            write_audit_log(audit_data, META_LOGGING_DIR, action="reset_cancelled")
            return 0
    
    # 7. 执行删除
    success, failures = _execute_deletion(scans)
    
    # 8. 打印汇总
    _print_summary(success, failures)
    
    # 9. 记录审计日志
    audit_data["deleted"] = [_relative(s) for s in success]
    audit_data["failures"] = [{"path": _relative(f.path), "error": f.error} for f in failures]
    write_audit_log(audit_data, META_LOGGING_DIR, action="reset")
    
    # 10. 返回退出码
    if failures:
        if len(failures) == len(scans):
            return 2  # 全部失败
        return 1  # 部分失败
    return 0  # 全部成功


# ============================================================
# CLI 入口
# ============================================================

def main() -> int:
    """CLI 入口"""
    parser = _build_parser()
    args = parser.parse_args()
    
    try:
        return reset_project(
            yes=args.yes,
            force=args.force,
            dry_run=args.dry_run,
        )
    except KeyboardInterrupt:
        print("\n用户取消")
        return 0
    except SystemExit as e:
        return e.code
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
