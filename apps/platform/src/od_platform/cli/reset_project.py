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
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from od_platform.common import paths
from od_platform.common.audit_utils import _audit_context
from od_platform.common.logging_utils import get_logger
from od_platform.common.string_utils import format_table_row, format_table_separator
from od_platform.common.system_utils import _format_size

# ============================================================
# 常量
# ============================================================

LINE_WIDTH: int = 70
LARGE_DIR_BYTES: int = 1024**3  # 1 GiB
RESET_LOGGER_NAME: str = "od_platform.cli.reset_project"

logger = logging.getLogger(RESET_LOGGER_NAME)


# ============================================================
# 数据类
# ============================================================

@dataclass(frozen=True)
class DirScan:
    """单个待清理目录的扫描结果。"""
    path: Path
    file_count: int | None
    total_bytes: int | None
    warning: str | None = None

    @property
    def exists(self) -> bool:
        return self.path.exists()


@dataclass(frozen=True)
class DeleteFailure:
    """单个目录删除失败的明细。"""
    path: Path
    error: str


# ============================================================
# 辅助函数
# ============================================================

def _configure_stdio() -> None:
    """尽量让 Windows 旧代码页也能稳定输出 UTF-8 文本。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass


def _relative(path: Path) -> str:
    """返回相对于ROOT_DIR的路径字符串"""
    try:
        return str(path.relative_to(paths.ROOT_DIR))
    except ValueError:
        return str(path)


def _tracked_files_under(path: Path) -> set[Path]:
    """返回目标目录下 git 已追踪文件,git 不可用时返回空集合。"""
    try:
        rel = path.relative_to(paths.ROOT_DIR)
    except ValueError:
        return set()

    try:
        result = subprocess.run(
            ["git", "ls-files", "--", str(rel)],
            cwd=paths.ROOT_DIR,
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
    except Exception:
        return set()

    if result.returncode != 0:
        return set()

    tracked: set[Path] = set()
    for line in result.stdout.splitlines():
        if line.strip():
            tracked.add((paths.ROOT_DIR / line.strip()).resolve(strict=False))
    return tracked


def _scan_dir(path: Path) -> DirScan:
    """递归统计实际会被 reset 删除的文件数和字节数。"""
    if not path.exists():
        return DirScan(path=path, file_count=0, total_bytes=0)

    tracked_files = _tracked_files_under(path)
    if path.is_file():
        if path.resolve(strict=False) in tracked_files:
            return DirScan(path=path, file_count=0, total_bytes=0)
        try:
            return DirScan(path=path, file_count=1, total_bytes=path.stat().st_size)
        except OSError as exc:
            logger.warning("扫描失败 %s: %s", _relative(path), exc)
            return DirScan(
                path=path,
                file_count=None,
                total_bytes=None,
                warning=str(exc),
            )

    file_count = 0
    total_bytes = 0
    try:
        for item in path.rglob("*"):
            try:
                if (
                    item.is_file()
                    and item.resolve(strict=False) not in tracked_files
                ):
                    file_count += 1
                    total_bytes += item.stat().st_size
            except OSError as exc:
                logger.warning("扫描条目失败 %s: %s", _relative(item), exc)
                return DirScan(
                    path=path,
                    file_count=None,
                    total_bytes=None,
                    warning=str(exc),
                )
    except OSError as exc:
        logger.warning("扫描目录失败 %s: %s", _relative(path), exc)
        return DirScan(path=path, file_count=None, total_bytes=None, warning=str(exc))

    return DirScan(path=path, file_count=file_count, total_bytes=total_bytes)


def _has_deletable_content(scan: DirScan) -> bool:
    """判断扫描结果中是否存在需要展示/删除的有效内容。"""
    if scan.file_count is None or scan.total_bytes is None:
        return True
    return scan.file_count > 0 or scan.total_bytes > 0


def _format_scan_size(scan: DirScan) -> str:
    if scan.total_bytes is None:
        return "?"
    if scan.total_bytes == 0:
        return "0 B"
    return _format_size(scan.total_bytes)


def _format_file_count(scan: DirScan) -> str:
    if scan.file_count is None:
        return "?"
    return str(scan.file_count)


def _log_protected_dirs_summary() -> None:
    logger.info("")
    logger.info("以下重要目录【不会】被删除")
    logger.info(" - 原始数据目录: %s", _relative(paths.RAW_DATA_DIR))
    logger.info(" - 预训练模型目录: %s", _relative(paths.PRETRAINED_MODELS_DIR))
    logger.info(" - 所有代码、文档等进git的目录")


def _print_plan(scans: Iterable[DirScan], dry_run: bool) -> None:
    """输出删除计划表。"""
    scan_list = list(scans)
    if not scan_list:
        logger.info("没有可删除内容")
        _log_protected_dirs_summary()
        if dry_run:
            logger.info("💡 这是 dry-run（默认行为）。当前无需执行 reset。")
        return

    if dry_run:
        logger.info("📋 [DRY-RUN] 计划如下（未实际删除）")
    else:
        logger.warning("⚠️ 即将删除以下目录")

    widths = [34, 10, 14, 10]
    aligns = ["left", "right", "right", "left"]
    logger.info(format_table_row(["目录", "文件数", "大小", "状态"], widths, aligns))
    logger.info(format_table_separator(widths))

    total_files = 0
    total_bytes = 0
    has_unknown = False
    for scan in scan_list:
        if scan.file_count is None or scan.total_bytes is None:
            has_unknown = True
        else:
            total_files += scan.file_count
            total_bytes += scan.total_bytes

        status = "存在" if scan.exists else "不存在"
        if scan.warning:
            status = "扫描告警"
        logger.info(
            format_table_row(
                [
                    _relative(scan.path),
                    _format_file_count(scan),
                    _format_scan_size(scan),
                    status,
                ],
                widths,
                aligns,
            )
        )

    logger.info(format_table_separator(widths))
    total_size_base = "0 B" if total_bytes == 0 else _format_size(total_bytes)
    total_size = total_size_base if not has_unknown else f"{total_size_base} + ?"
    total_count = str(total_files) if not has_unknown else f"{total_files} + ?"
    logger.info(format_table_row(["合计", total_count, total_size, ""], widths, aligns))
    logger.info(format_table_separator(widths))
    _log_protected_dirs_summary()

    for scan in scan_list:
        if scan.total_bytes is not None and scan.total_bytes >= LARGE_DIR_BYTES:
            logger.warning("%s 大于等于 1GiB ——这可能需要一会...", _relative(scan.path))

    if dry_run:
        logger.info("💡 这是 dry-run（默认行为）。要真正执行删除，请加 --yes:")
        logger.info("   odp-reset --yes")


def _confirm(target_count: int) -> bool:
    """要求用户精确输入 RESET 才继续。"""
    print("=" * LINE_WIDTH)
    print(f"⚠️  你正要删除 {target_count} 个目录的内容。这个操作不可撤销。")
    print("⚠️  如果确认,请精确输入大写的 'RESET'(其他任何输入都会取消):")
    print("=" * LINE_WIDTH)
    try:
        answer = input("> ")
    except KeyboardInterrupt:
        print()
        return False
    return answer == "RESET"


def _on_rm_error(
    func: Callable[[str], object],
    path: str,
    exc_info: tuple[type[BaseException], BaseException, object],
) -> None:
    """处理 Windows 只读文件: chmod +w 后重试一次。"""
    exc = exc_info[1]
    is_access_denied = (
        isinstance(exc, PermissionError) or getattr(exc, "winerror", None) == 5
    )
    if not is_access_denied:
        raise exc

    os.chmod(path, stat.S_IWRITE)
    func(path)


def _remove_file(path: Path) -> None:
    try:
        path.unlink()
    except PermissionError:
        os.chmod(path, stat.S_IWRITE)
        path.unlink()


def _delete_runtime_path(path: Path) -> bool:
    """删除运行时产物;返回是否保留了 git tracked 文件。"""
    if path.is_file():
        if path.resolve(strict=False) in _tracked_files_under(path):
            return True
        _remove_file(path)
        return False

    tracked_files = _tracked_files_under(path)
    if not tracked_files:
        shutil.rmtree(path, onerror=_on_rm_error)
        return False

    tracked_dirs = {tracked.parent for tracked in tracked_files}
    for item in sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        resolved = item.resolve(strict=False)
        if item.is_file():
            if resolved not in tracked_files:
                _remove_file(item)
        elif item.is_dir() and resolved not in tracked_dirs:
            try:
                item.rmdir()
            except OSError:
                pass
    return True


def _execute_deletion(
    scans: Iterable[DirScan],
) -> tuple[list[Path], list[DeleteFailure]]:
    """按计划执行删除,单目录失败不中断后续目录。"""
    scan_list = list(scans)
    success: list[Path] = []
    failures: list[DeleteFailure] = []
    total = len(scan_list)

    for index, scan in enumerate(scan_list, start=1):
        rel = _relative(scan.path)
        logger.info(
            "[%d/%d] 删除 %s (%s, %s 个文件)",
            index,
            total,
            rel,
            _format_scan_size(scan),
            _format_file_count(scan),
        )
        if scan.total_bytes is not None and scan.total_bytes >= LARGE_DIR_BYTES:
            logger.warning("[%d/%d] ——这可能需要一会...", index, total)

        if not scan.path.exists():
            logger.info("[%d/%d] ✅ 已清理: %s (目录不存在)", index, total, rel)
            success.append(scan.path)
            continue

        try:
            preserved_tracked = _delete_runtime_path(scan.path)
            if preserved_tracked:
                logger.info("[%d/%d] ✅ 已清理: %s (保留 git tracked 文件)", index, total, rel)
            else:
                logger.info("[%d/%d] ✅ 已删除: %s", index, total, rel)
            success.append(scan.path)
        except Exception as exc:
            error = str(exc)
            logger.error("[%d/%d] ❌ 删除失败 %s: %s", index, total, rel, error)
            failures.append(DeleteFailure(path=scan.path, error=error))

    return success, failures


def _print_summary(success: list[Path], failures: list[DeleteFailure]) -> None:
    logger.info("=" * LINE_WIDTH)
    logger.info("完成: 成功 %d 个,失败 %d 个", len(success), len(failures))
    for failure in failures:
        logger.error("  - %s: %s", _relative(failure.path), failure.error)
    logger.info("=" * LINE_WIDTH)


def _validate_targets(targets: Iterable[Path]) -> list[Path]:
    """验证目标目录（双层防护第二层）"""
    target_list = list(targets)
    for target in target_list:
        if paths.is_protected(target):
            logger.error(
                "触发了 PROTECTED_DIRS 校验,中止 reset_project: %s",
                _relative(target),
            )
            raise ValueError(f"受保护路径禁止删除: {target}")
    return target_list


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="odp-reset",
        description="安全重置 ODPlatform 运行时产物。默认 dry-run,必须 --yes 才删除。",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="真正执行删除。未提供时只执行 dry-run。",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="跳过交互式确认,仅在同时提供 --yes 时生效。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="显式执行 dry-run。与 --yes 同时给出时以 dry-run 为准。",
    )
    return parser


def _setup_reset_logger() -> None:
    """配置重置专用日志器（写入 META_LOGGING_DIR）"""
    _configure_stdio()
    context = _audit_context()
    audit_line = "[AUDIT] " + json.dumps(context, ensure_ascii=False, sort_keys=True)
    get_logger(
        base_path=paths.META_LOGGING_DIR,
        log_type="reset_project",
        temp_log=False,
        logger_name=RESET_LOGGER_NAME,
        prelude_lines=[audit_line],
        include_pid=True,
        reset_handlers=True,
    )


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
    _setup_reset_logger()
    logger.info("项目重置工具".center(LINE_WIDTH, "="))
    logger.info("项目根目录: %s", paths.ROOT_DIR)

    effective_dry_run = dry_run or not yes
    if dry_run and yes:
        logger.warning("⚠️ 同时给了 --dry-run 和 --yes，以 --dry-run 为准（只打印不删除）")
    if effective_dry_run and force:
        logger.info("--force 仅在 --yes 且非 dry-run 时生效,本次忽略")

    try:
        targets = _validate_targets(paths.get_dirs_to_reset())
    except ValueError:
        return 2

    scans = [
        scan
        for scan in (_scan_dir(target) for target in targets)
        if _has_deletable_content(scan)
    ]
    _print_plan(scans, dry_run=effective_dry_run)

    if effective_dry_run or not scans:
        return 0

    if not force and not _confirm(len(targets)):
        logger.warning("❌ 用户取消,未执行删除")
        return 0

    success, failures = _execute_deletion(scans)
    _print_summary(success, failures)

    if not failures:
        return 0
    if len(failures) == len(scans):
        return 2
    return 1


# ============================================================
# CLI 入口
# ============================================================

def main() -> int:
    """CLI 入口"""
    _configure_stdio()
    parser = _build_parser()
    args = parser.parse_args()
    try:
        return reset_project(yes=args.yes, force=args.force, dry_run=args.dry_run)
    except KeyboardInterrupt:
        logger.warning("❌ 用户取消,未执行删除")
        return 0
    except Exception as exc:
        if not logger.handlers:
            logging.basicConfig(level=logging.ERROR)
        logger.exception("reset_project 未捕获异常: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
