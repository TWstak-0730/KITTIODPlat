"""
验证服务

提供端到端的验证功能。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from od_platform.validate_dataset.registry import (
    get_all_checks,
    CheckContext,
    ValidationOptions,
)
from od_platform.validate_dataset.snapshot import build_snapshot, DatasetSnapshot
from od_platform.validate_dataset.report import ValidationReport
from od_platform.validate_dataset.render import render_to_logger

logger = logging.getLogger(__name__)


def run_all_checks(
    snapshot: DatasetSnapshot,
    options: ValidationOptions | None = None,
) -> list:
    """
    执行所有检查项
    
    Args:
        snapshot: 数据集快照
        options: 验证选项
        
    Returns:
        检查结果列表
    """
    if options is None:
        options = ValidationOptions()
    
    ctx = CheckContext(
        yaml_path=snapshot.yaml_path,
        snapshot=snapshot,
        options=options,
    )
    
    results = []
    
    for entry in get_all_checks():
        try:
            result = entry.func(ctx)
            results.append(result)
            
            # 日志分级
            if result.severity == "PASS":
                logger.debug(f"✓ {result.name}: {result.summary}")
            elif result.severity == "INFO":
                logger.info(f"ℹ {result.name}: {result.summary}")
            elif result.severity == "WARNING":
                logger.warning(f"⚠ {result.name}: {result.summary}")
            elif result.severity == "ERROR":
                logger.error(f"✗ {result.name}: {result.summary}")
                
        except Exception as e:
            logger.error(f"检查项 {entry.name} 执行失败: {e}")
            from od_platform.validate_dataset.registry import CheckResult, CheckSeverity
            results.append(CheckResult(
                name=entry.name,
                severity=CheckSeverity.ERROR,
                summary=f"执行失败: {e}",
            ))
    
    return results


def validate_dataset(
    yaml_path: Path,
    task_type: str | None = None,
    run_id: str | None = None,
    run_dir: Path | None = None,
    write_report: bool = True,
    options: ValidationOptions | None = None,
    operator: str | None = None,
) -> ValidationReport:
    """
    端到端验证数据集
    
    Args:
        yaml_path: dataset.yaml 路径
        task_type: 任务类型
        run_id: 运行ID
        run_dir: 输出目录
        write_report: 是否写入报告
        options: 验证选项
        operator: 操作人
        
    Returns:
        验证报告
    """
    logger.info(f"开始验证数据集: {yaml_path}")
    
    # 构建快照
    snapshot = build_snapshot(yaml_path, task_type)
    
    # 创建报告
    report = ValidationReport(
        yaml_path=yaml_path,
        metadata={
            "operator": operator,
            "run_id": run_id,
        },
    )
    
    # 执行所有检查
    results = run_all_checks(snapshot, options)
    for result in results:
        report.add_check_result(result)
    
    # 输出摘要
    counts = report.counts
    logger.info(f"验证完成: ERROR={counts.get('ERROR', 0)}, WARNING={counts.get('WARNING', 0)}, INFO={counts.get('INFO', 0)}, PASS={counts.get('PASS', 0)}")
    logger.info(f"整体级别: {report.overall_severity}, 退出码: {report.exit_code}")
    
    # 渲染报告
    render_to_logger(report)
    
    return report
