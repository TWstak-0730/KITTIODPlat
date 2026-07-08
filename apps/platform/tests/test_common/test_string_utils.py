"""
string_utils 模块单元测试

测试内容：
1. get_display_width 函数
2. pad_to_width 函数
3. truncate_to_width 函数
4. format_table_row 函数
5. format_table 函数
"""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

# 添加测试路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from od_platform.common.string_utils import (
    get_display_width,
    pad_to_width,
    truncate_to_width,
    format_table_row,
    format_table,
)


class TestGetDisplayWidth:
    """测试 get_display_width 函数"""
    
    def test_empty_string(self):
        """测试空字符串"""
        assert get_display_width("") == 0
    
    def test_ascii_string(self):
        """测试纯 ASCII 字符串"""
        assert get_display_width("hello") == 5
        assert get_display_width("abc") == 3
    
    def test_cjk_string(self):
        """测试纯 CJK 字符串"""
        assert get_display_width("你好") == 4
        assert get_display_width("世界") == 4
    
    def test_mixed_string(self):
        """测试混合字符串"""
        assert get_display_width("hello你好") == 9
        assert get_display_width("a你b") == 4
    
    def test_special_chars(self):
        """测试特殊字符"""
        assert get_display_width(" ") == 1
        assert get_display_width("\t") == 1
        assert get_display_width("\n") == 1


class TestPadToWidth:
    """测试 pad_to_width 函数"""
    
    def test_no_padding_needed(self):
        """测试不需要填充"""
        result = pad_to_width("hello", 5)
        assert result == "hello"
    
    def test_left_align(self):
        """测试左对齐"""
        result = pad_to_width("hi", 6, align="left")
        assert result == "hi    "
        assert get_display_width(result) == 6
    
    def test_right_align(self):
        """测试右对齐"""
        result = pad_to_width("hi", 6, align="right")
        assert result == "    hi"
        assert get_display_width(result) == 6
    
    def test_center_align(self):
        """测试居中对齐"""
        result = pad_to_width("hi", 6, align="center")
        assert get_display_width(result) == 6
    
    def test_cjk_padding(self):
        """测试 CJK 字符填充"""
        result = pad_to_width("你好", 8, align="left")
        assert get_display_width(result) == 8
    
    def test_invalid_align(self):
        """测试无效对齐方式"""
        with pytest.raises(ValueError):
            pad_to_width("hi", 6, align="invalid")


class TestTruncateToWidth:
    """测试 truncate_to_width 函数"""
    
    def test_no_truncation_needed(self):
        """测试不需要截断"""
        result = truncate_to_width("hello", 10)
        assert result == "hello"
    
    def test_truncation_with_suffix(self):
        """测试带后缀截断"""
        result = truncate_to_width("hello world", 8)
        assert result == "hello..."
        assert get_display_width(result) == 8
    
    def test_cjk_truncation(self):
        """测试 CJK 字符截断"""
        result = truncate_to_width("你好世界", 7)
        assert result == "你好..."
        assert get_display_width(result) == 7
    
    def test_custom_suffix(self):
        """测试自定义后缀"""
        result = truncate_to_width("hello world", 8, suffix="~")
        assert result == "hello w~"
    
    def test_very_short_width(self):
        """测试非常短的宽度"""
        result = truncate_to_width("hello", 3)
        assert len(result) <= 3


class TestFormatTableRow:
    """测试 format_table_row 函数"""
    
    def test_simple_row(self):
        """测试简单行"""
        result = format_table_row(["Name", "Age"], [10, 5])
        assert "Name" in result
        assert "Age" in result
    
    def test_row_with_alignment(self):
        """测试带对齐的行"""
        result = format_table_row(
            ["Name", "Age"],
            [10, 5],
            aligns=["left", "right"]
        )
        assert "Name" in result
        assert "Age" in result


class TestFormatTable:
    """测试 format_table 函数"""
    
    def test_simple_table(self):
        """测试简单表格"""
        headers = ["Name", "Age"]
        rows = [["Alice", "25"], ["Bob", "30"]]
        result = format_table(headers, rows)
        
        assert "Name" in result
        assert "Age" in result
        assert "Alice" in result
        assert "Bob" in result
    
    def test_empty_headers(self):
        """测试空表头"""
        result = format_table([], [])
        assert result == ""
    
    def test_table_with_missing_columns(self):
        """测试缺少列的行"""
        headers = ["Name", "Age", "City"]
        rows = [["Alice", "25"], ["Bob"]]  # Bob 只有一列
        result = format_table(headers, rows)
        
        assert "Name" in result
        assert "Alice" in result
        assert "Bob" in result
