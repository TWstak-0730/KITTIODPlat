"""
验证报告

纯数据结构，不包含展示逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from od_platform.validate_dataset.registry import CheckResult, CheckSeverity


@dataclass
class ValidationReport:
    """验证报告"""
    yaml_path: Path
    check_results: list[CheckResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)
    advice: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    
    @property
    def overall_severity(self) -> str:
        """整体严重级别"""
        if not self.check_results:
            return CheckSeverity.PASS
        
        # 使用 CheckSeverity.rank() 排序
        worst = CheckSeverity.PASS
        for result in self.check_results:
            if CheckSeverity.rank(result.severity) < CheckSeverity.rank(worst):
                worst = result.severity
        
        return worst
    
    @property
    def exit_code(self) -> int:
        """退出码"""
        severity = self.overall_severity
        if severity == CheckSeverity.ERROR:
            return 2
        elif severity == CheckSeverity.WARNING:
            return 1
        else:
            return 0
    
    @property
    def counts(self) -> dict[str, int]:
        """各级别计数"""
        counts = {
            CheckSeverity.ERROR: 0,
            CheckSeverity.WARNING: 0,
            CheckSeverity.INFO: 0,
            CheckSeverity.PASS: 0,
        }
        for result in self.check_results:
            counts[result.severity] = counts.get(result.severity, 0) + 1
        return counts
    
    def add_check_result(self, result: CheckResult) -> None:
        """添加检查结果"""
        self.check_results.append(result)
    
    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "yaml_path": str(self.yaml_path),
            "overall_severity": self.overall_severity,
            "exit_code": self.exit_code,
            "counts": self.counts,
            "checks": [
                {
                    "name": r.name,
                    "severity": r.severity,
                    "summary": r.summary,
                    "details": r.details,
                }
                for r in self.check_results
            ],
            "metadata": self.metadata,
            "advice": self.advice,
            "duration_seconds": self.duration_seconds,
        }
    
    def build_advice(self) -> list[str]:
        """
        生成面向标注团队的建议
        
        Returns:
            建议列表
        """
        advice = []
        
        for result in self.check_results:
            if result.severity == CheckSeverity.ERROR:
                advice.append(f"[必须修复] {result.name}: {result.summary}")
            elif result.severity == CheckSeverity.WARNING:
                advice.append(f"[建议修复] {result.name}: {result.summary}")
        
        if not advice:
            advice.append("数据集质量良好，无需修复")
        
        self.advice = advice
        return advice
