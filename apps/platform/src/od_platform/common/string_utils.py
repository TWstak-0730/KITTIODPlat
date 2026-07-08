"""
字符串工具模块 - CJK 字符宽度感知

负责：
1. 计算字符串显示宽度（考虑 CJK 字符）
2. 字符串填充和对齐
3. 表格格式化

设计原则：
- CJK 字符占 2 个显示宽度
- ASCII 字符占 1 个显示宽度
- 支持中英文混合字符串的正确对齐
"""

from __future__ import annotations

import unicodedata
from typing import List, Optional


def _is_wide_char(char: str) -> bool:
    """
    判断字符是否为宽字符（CJK 字符）
    
    Args:
        char: 单个字符
        
    Returns:
        True 如果是宽字符，否则 False
    """
    if len(char) != 1:
        return False
    
    # 获取 Unicode 类别
    try:
        east_asian_width = unicodedata.east_asian_width(char)
    except Exception:
        return False
    
    # W: Wide, F: Fullwidth
    return east_asian_width in ("W", "F")


def get_display_width(text: str) -> int:
    """
    计算字符串的显示宽度
    
    CJK 字符占 2 个宽度，ASCII 字符占 1 个宽度。
    
    Args:
        text: 要计算的字符串
        
    Returns:
        显示宽度
        
    Example:
        >>> get_display_width("hello")
        5
        >>> get_display_width("你好")
        4
        >>> get_display_width("hello你好")
        9
    """
    width = 0
    for char in text:
        if _is_wide_char(char):
            width += 2
        else:
            width += 1
    return width


def pad_to_width(text: str, target_width: int, fill_char: str = " ", align: str = "left") -> str:
    """
    将字符串填充到指定显示宽度
    
    Args:
        text: 要填充的字符串
        target_width: 目标显示宽度
        fill_char: 填充字符
        align: 对齐方式（left, right, center）
        
    Returns:
        填充后的字符串
        
    Example:
        >>> pad_to_width("hello", 10)
        'hello     '
        >>> pad_to_width("你好", 6)
        '你好  '
        >>> pad_to_width("hello", 10, align="right")
        '     hello'
    """
    current_width = get_display_width(text)
    
    if current_width >= target_width:
        return text
    
    padding = target_width - current_width
    
    if align == "left":
        return text + fill_char * padding
    elif align == "right":
        return fill_char * padding + text
    elif align == "center":
        left_padding = padding // 2
        right_padding = padding - left_padding
        return fill_char * left_padding + text + fill_char * right_padding
    else:
        raise ValueError(f"Invalid align: {align}")


def truncate_to_width(text: str, max_width: int, suffix: str = "...") -> str:
    """
    将字符串截断到指定显示宽度
    
    Args:
        text: 要截断的字符串
        max_width: 最大显示宽度
        suffix: 截断后添加的后缀
        
    Returns:
        截断后的字符串
        
    Example:
        >>> truncate_to_width("hello world", 8)
        'hello...'
        >>> truncate_to_width("你好世界", 6)
        '你好...'
    """
    current_width = get_display_width(text)
    
    if current_width <= max_width:
        return text
    
    suffix_width = get_display_width(suffix)
    target_width = max_width - suffix_width
    
    if target_width <= 0:
        return suffix[:max_width]
    
    width = 0
    result = []
    for char in text:
        char_width = 2 if _is_wide_char(char) else 1
        if width + char_width > target_width:
            break
        result.append(char)
        width += char_width
    
    return "".join(result) + suffix


def format_table_row(
    columns: List[str],
    widths: List[int],
    aligns: Optional[List[str]] = None,
) -> str:
    """
    格式化表格行
    
    Args:
        columns: 列内容
        widths: 每列的显示宽度
        aligns: 每列的对齐方式（left, right, center）
        
    Returns:
        格式化后的表格行
        
    Example:
        >>> format_table_row(["Name", "Age", "City"], [10, 5, 10])
        'Name      Age   City      '
    """
    if aligns is None:
        aligns = ["left"] * len(columns)
    
    parts = []
    for col, width, align in zip(columns, widths, aligns):
        parts.append(pad_to_width(col, width, align=align))
    
    return " │ ".join(parts)


def format_table_separator(widths: List[int], char: str = "-") -> str:
    """
    生成与表格列宽匹配的分隔线
    
    Args:
        widths: 每列的显示宽度
        char: 分隔符字符
        
    Returns:
        分隔线字符串
        
    Example:
        >>> format_table_separator([10, 5, 10])
        '-------------------------'
    """
    total = sum(widths) + len(widths) - 1
    return char * total


def format_table(
    headers: List[str],
    rows: List[List[str]],
    padding: int = 2,
) -> str:
    """
    格式化完整表格
    
    Args:
        headers: 表头
        rows: 数据行
        padding: 每列额外填充宽度
        
    Returns:
        格式化后的表格字符串
        
    Example:
        >>> format_table(
        ...     ["Name", "Age"],
        ...     [["Alice", "25"], ["Bob", "30"]]
        ... )
        'Name    │ Age\\n-------─┼────\\nAlice   │ 25\\nBob     │ 30'
    """
    if not headers:
        return ""
    
    # 计算每列最大宽度
    num_cols = len(headers)
    max_widths = [get_display_width(h) for h in headers]
    
    for row in rows:
        for i, col in enumerate(row[:num_cols]):
            max_widths[i] = max(max_widths[i], get_display_width(col))
    
    # 添加 padding
    widths = [w + padding for w in max_widths]
    
    # 格式化表头
    header_line = format_table_row(headers, widths)
    
    # 格式化分隔线
    separator_parts = []
    for width in widths:
        separator_parts.append("─" * width)
    separator = "─┼─".join(separator_parts)
    
    # 格式化数据行
    data_lines = []
    for row in rows:
        # 确保行有足够的列
        padded_row = row + [""] * (num_cols - len(row))
        data_lines.append(format_table_row(padded_row[:num_cols], widths))
    
    # 组装表格
    lines = [header_line, separator] + data_lines
    return "\n".join(lines)
