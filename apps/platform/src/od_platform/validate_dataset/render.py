"""
验证报告渲染

提供终端日志渲染功能。
"""

from __future__ import annotations

import logging
from typing import Any

from od_platform.validate_dataset.registry import CheckResult, CheckSeverity
from od_platform.validate_dataset.report import ValidationReport

logger = logging.getLogger(__name__)


def render_to_logger(report: ValidationReport) -> None:
    """
    渲染报告到终端日志
    
    Args:
        report: 验证报告
    """
    # 报告头
    logger.info("=" * 60)
    logger.info("数据集验证报告")
    logger.info("=" * 60)
    logger.info(f"YAML: {report.yaml_path}")
    logger.info(f"整体级别: {report.overall_severity}")
    logger.info(f"退出码: {report.exit_code}")
    logger.info(f"耗时: {report.duration_seconds:.2f} 秒")
    
    # 检查项概览
    logger.info("-" * 60)
    logger.info("检查项概览:")
    
    counts = report.counts
    logger.info(f"  ERROR: {counts.get('ERROR', 0)}")
    logger.info(f"  WARNING: {counts.get('WARNING', 0)}")
    logger.info(f"  INFO: {counts.get('INFO', 0)}")
    logger.info(f"  PASS: {counts.get('PASS', 0)}")
    
    # 失败详情
    failures = [r for r in report.check_results if r.severity in (CheckSeverity.ERROR, CheckSeverity.WARNING)]
    if failures:
        logger.info("-" * 60)
        logger.info("失败详情:")
        for result in failures:
            icon = "✗" if result.severity == CheckSeverity.ERROR else "⚠"
            logger.info(f"  {icon} [{result.severity}] {result.name}: {result.summary}")
    
    # 建议
    if report.advice:
        logger.info("-" * 60)
        logger.info("建议:")
        for item in report.advice[:5]:  # 只显示前5条
            logger.info(f"  - {item}")
        if len(report.advice) > 5:
            logger.info(f"  ... 还有 {len(report.advice) - 5} 条建议")
    
    logger.info("=" * 60)
