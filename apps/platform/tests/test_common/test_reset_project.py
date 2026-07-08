"""
reset_project 模块单元测试

测试内容：
1. DirScan数据类
2. DeleteFailure数据类
3. _scan_dir函数
4. _has_deletable_content函数
5. _format_size函数
6. _validate_targets函数（双层防护）
7. reset_project函数（dry-run模式）
8. reset_project函数（参数冲突处理）
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# 添加测试路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from od_platform.common.paths import ROOT_DIR, PROTECTED_DIRS, get_dirs_to_reset
from od_platform.cli.reset_project import (
    DirScan,
    DeleteFailure,
    _scan_dir,
    _has_deletable_content,
    _format_size,
    _validate_targets,
    reset_project,
)


class TestDirScan:
    """测试DirScan数据类"""
    
    def test_creation(self):
        """测试创建DirScan"""
        scan = DirScan(
            path=Path("/test"),
            file_count=10,
            total_bytes=1024,
        )
        assert scan.path == Path("/test")
        assert scan.file_count == 10
        assert scan.total_bytes == 1024
        assert scan.warning is None
    
    def test_with_warning(self):
        """测试带警告的DirScan"""
        scan = DirScan(
            path=Path("/test"),
            file_count=10,
            total_bytes=1024,
            warning="测试警告",
        )
        assert scan.warning == "测试警告"


class TestDeleteFailure:
    """测试DeleteFailure数据类"""
    
    def test_creation(self):
        """测试创建DeleteFailure"""
        failure = DeleteFailure(
            path=Path("/test"),
            error="权限错误",
        )
        assert failure.path == Path("/test")
        assert failure.error == "权限错误"


class TestScanDir:
    """测试_scan_dir函数"""
    
    def test_nonexistent_dir(self):
        """测试不存在的目录"""
        scan = _scan_dir(Path("/nonexistent/path"))
        assert scan.file_count == 0
        assert scan.total_bytes == 0
    
    def test_empty_dir(self, tmp_path):
        """测试空目录"""
        scan = _scan_dir(tmp_path)
        assert scan.file_count == 0
        assert scan.total_bytes == 0
    
    def test_dir_with_files(self, tmp_path):
        """测试有文件的目录"""
        # 创建测试文件
        (tmp_path / "file1.txt").write_text("hello")
        (tmp_path / "file2.txt").write_text("world")
        
        # 注意：_scan_dir会尝试排除git-tracked文件
        # 但tmp_path不在git仓库中，git ls-files会失败
        # 在这种情况下，_tracked_files_under返回空集合，所以所有文件都会被统计
        scan = _scan_dir(tmp_path)
        assert scan.file_count == 2
        assert scan.total_bytes > 0


class TestHasDeletableContent:
    """测试_has_deletable_content函数"""
    
    def test_empty_dir(self):
        """测试空目录"""
        scan = DirScan(path=Path("/test"), file_count=0, total_bytes=0)
        assert not _has_deletable_content(scan)
    
    def test_dir_with_files(self):
        """测试有文件的目录"""
        scan = DirScan(path=Path("/test"), file_count=5, total_bytes=1024)
        assert _has_deletable_content(scan)
    
    def test_none_file_count(self):
        """测试file_count为None"""
        scan = DirScan(path=Path("/test"), file_count=None, total_bytes=None)
        # 当file_count和total_bytes都是None时，_has_deletable_content返回True（因为scan.file_count is None）
        assert _has_deletable_content(scan)


class TestFormatSize:
    """测试_format_size函数"""
    
    def test_none(self):
        """测试None"""
        assert _format_size(None) == "N/A"
    
    def test_bytes(self):
        """测试字节"""
        assert _format_size(100) == "100 B"
    
    def test_kilobytes(self):
        """测试KB"""
        result = _format_size(1024)
        assert "KB" in result
    
    def test_megabytes(self):
        """测试MB"""
        result = _format_size(1024**2)
        assert "MB" in result
    
    def test_gigabytes(self):
        """测试GB"""
        result = _format_size(1024**3)
        assert "GB" in result


class TestValidateTargets:
    """测试_validate_targets函数（双层防护）"""
    
    def test_valid_targets(self):
        """测试有效目标"""
        targets = [ROOT_DIR / "runs", ROOT_DIR / "logging"]
        validated = _validate_targets(targets)
        assert len(validated) == 2
    
    def test_protected_target(self):
        """测试受保护目录"""
        targets = [ROOT_DIR / ".git"]
        with pytest.raises(ValueError):
            _validate_targets(targets)
    
    def test_raw_data_protected(self):
        """测试raw数据目录受保护"""
        targets = [ROOT_DIR / "data" / "raw"]
        with pytest.raises(ValueError):
            _validate_targets(targets)


class TestResetProject:
    """测试reset_project函数"""
    
    def test_default_dry_run(self):
        """测试默认dry-run模式"""
        result = reset_project()
        assert result == 0
    
    def test_dry_run_explicit(self):
        """测试显式dry-run"""
        result = reset_project(dry_run=True)
        assert result == 0
    
    def test_dry_run_wins_over_yes(self):
        """测试dry-run优先于yes"""
        result = reset_project(yes=True, dry_run=True)
        assert result == 0
    
    def test_dirs_to_reset_not_protected(self):
        """测试可重置目录不受保护"""
        dirs = get_dirs_to_reset()
        for d in dirs:
            # 这些目录不应该在PROTECTED_DIRS中
            assert d not in PROTECTED_DIRS, f"{d} should not be protected"


class TestAuditUtils:
    """测试audit_utils模块"""
    
    def test_audit_context(self):
        """测试审计上下文采集"""
        from od_platform.common.audit_utils import _audit_context
        
        context = _audit_context()
        
        # 检查必需字段
        assert "timestamp" in context
        assert "tool_name" in context
        assert "tool_version" in context
        assert "user" in context
        assert "hostname" in context
        assert "cwd" in context
        assert "root_dir" in context
        assert "argv" in context
        assert "os_info" in context
        assert "python_version" in context
        assert "git_commit" in context
        
        # 检查值
        assert context["tool_name"] == "reset_project"
        assert isinstance(context["argv"], list)
        # UTC时间戳应包含+00:00或Z
        assert "+00:00" in context["timestamp"] or "Z" in context["timestamp"]
