"""
验证服务

提供端到端的验证功能。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from od_platform.validate_dataset.registry import (
    get_all_checks,
    CheckContext,
    CheckSeverity,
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
        if not entry.enabled:
            continue
        
        try:
            result = entry.func(ctx)
            results.append(result)
            
            # 日志分级
            if result.severity == CheckSeverity.PASS:
                logger.debug(f"✓ {result.name}: {result.summary}")
            elif result.severity == CheckSeverity.INFO:
                logger.info(f"ℹ {result.name}: {result.summary}")
            elif result.severity == CheckSeverity.WARNING:
                logger.warning(f"⚠ {result.name}: {result.summary}")
            elif result.severity == CheckSeverity.ERROR:
                logger.error(f"✗ {result.name}: {result.summary}")
                
        except Exception as e:
            logger.error(f"检查项 {entry.name} 执行失败: {e}")
            results.append(CheckResult(
                name=entry.name,
                severity=CheckSeverity.ERROR,
                summary=f"执行失败: {e}",
            ))
    
    return results


def should_block(report: ValidationReport, fail_on_warning: bool = False) -> bool:
    """
    判断是否应该阻断训练
    
    Args:
        report: 验证报告
        fail_on_warning: 是否在WARNING时也阻断
        
    Returns:
        True表示应该阻断
    """
    if report.overall_severity == CheckSeverity.ERROR:
        return True
    if fail_on_warning and report.overall_severity == CheckSeverity.WARNING:
        return True
    return False


def write_artifacts(
    report: ValidationReport,
    output_dir: Path,
) -> dict[str, Path]:
    """
    写入验证产物
    
    Args:
        report: 验证报告
        output_dir: 输出目录
        
    Returns:
        产物路径字典
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    artifacts = {}
    
    # 1. 写入 JSON 报告
    json_path = output_dir / "report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
    artifacts["json"] = json_path
    logger.info(f"JSON 报告已写入: {json_path}")
    
    # 2. 写入 Markdown 报告
    md_path = output_dir / "report.md"
    md_content = _render_markdown(report)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    artifacts["markdown"] = md_path
    logger.info(f"Markdown 报告已写入: {md_path}")
    
    # 3. 写入建议文件
    if report.advice:
        advice_path = output_dir / "advice.txt"
        with open(advice_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report.advice))
        artifacts["advice"] = advice_path
        logger.info(f"建议文件已写入: {advice_path}")
    
    return artifacts


def _render_markdown(report: ValidationReport) -> str:
    """渲染 Markdown 报告"""
    lines = []
    
    # 标题
    lines.append("# 数据集验证报告")
    lines.append("")
    lines.append(f"**YAML**: `{report.yaml_path}`")
    lines.append(f"**整体级别**: {report.overall_severity}")
    lines.append(f"**退出码**: {report.exit_code}")
    lines.append(f"**耗时**: {report.duration_seconds:.2f} 秒")
    lines.append("")
    
    # 统计
    counts = report.counts
    lines.append("## 统计")
    lines.append("")
    lines.append(f"| 级别 | 数量 |")
    lines.append(f"|------|------|")
    lines.append(f"| ERROR | {counts.get('ERROR', 0)} |")
    lines.append(f"| WARNING | {counts.get('WARNING', 0)} |")
    lines.append(f"| INFO | {counts.get('INFO', 0)} |")
    lines.append(f"| PASS | {counts.get('PASS', 0)} |")
    lines.append("")
    
    # 检查项详情
    lines.append("## 检查项详情")
    lines.append("")
    
    for result in report.check_results:
        icon = {"ERROR": "❌", "WARNING": "⚠️", "INFO": "ℹ️", "PASS": "✅"}.get(result.severity, "")
        lines.append(f"### {icon} {result.name}")
        lines.append(f"**级别**: {result.severity}")
        lines.append(f"**摘要**: {result.summary}")
        if result.details:
            lines.append(f"**详情**: `{json.dumps(result.details, ensure_ascii=False)}`")
        lines.append("")
    
    # 建议
    if report.advice:
        lines.append("## 建议")
        lines.append("")
        for item in report.advice:
            lines.append(f"- {item}")
        lines.append("")
    
    return "\n".join(lines)


def validate_dataset(
    yaml_path: Path,
    task_type: str | None = None,
    run_id: str | None = None,
    run_dir: Path | None = None,
    write_report: bool = True,
    options: ValidationOptions | None = None,
    operator: str | None = None,
    fail_on_warning: bool = False,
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
        fail_on_warning: WARNING时是否阻断
        
    Returns:
        验证报告
    """
    start_time = time.time()
    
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
    
    # 生成建议
    report.build_advice()
    
    # 计算耗时
    report.duration_seconds = time.time() - start_time
    
    # 输出摘要
    counts = report.counts
    logger.info(f"验证完成: ERROR={counts.get('ERROR', 0)}, WARNING={counts.get('WARNING', 0)}, INFO={counts.get('INFO', 0)}, PASS={counts.get('PASS', 0)}")
    logger.info(f"整体级别: {report.overall_severity}, 退出码: {report.exit_code}")
    
    # 渲染报告
    render_to_logger(report)
    
    # 写入产物
    if write_report:
        if run_dir is None:
            from od_platform.common.paths import RUNS_DIR
            run_dir = RUNS_DIR / "data_validation" / (run_id or "latest")
        
        artifacts = write_artifacts(report, run_dir)
        report.artifacts = artifacts
    
    return report


def validate_dataset_or_raise(
    yaml_path: Path,
    task_type: str | None = None,
    fail_on_warning: bool = False,
    **kwargs,
) -> ValidationReport:
    """
    端到端验证数据集（阻塞版本）
    
    如果验证失败则抛出异常。
    
    Args:
        yaml_path: dataset.yaml 路径
        task_type: 任务类型
        fail_on_warning: WARNING时是否阻断
        **kwargs: 传递给validate_dataset的其他参数
        
    Returns:
        验证报告
        
    Raises:
        RuntimeError: 验证失败时抛出
    """
    report = validate_dataset(
        yaml_path=yaml_path,
        task_type=task_type,
        fail_on_warning=fail_on_warning,
        **kwargs,
    )
    
    if should_block(report, fail_on_warning):
        raise RuntimeError(
            f"数据验证失败: {report.overall_severity}\n"
            f"退出码: {report.exit_code}\n"
            f"建议: {report.advice[:3] if report.advice else '无'}"
        )
    
    return report
