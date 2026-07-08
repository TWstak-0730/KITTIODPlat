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
    
    @property
    def overall_severity(self) -> str:
        """整体严重级别"""
        if not self.check_results:
            return CheckSeverity.PASS
        
        # 按严重级别排序：ERROR > WARNING > INFO > PASS
        severity_order = {
            CheckSeverity.ERROR: 0,
            CheckSeverity.WARNING: 1,
            CheckSeverity.INFO: 2,
            CheckSeverity.PASS: 3,
        }
        
        worst = CheckSeverity.PASS
        for result in self.check_results:
            if severity_order.get(result.severity, 3) < severity_order.get(worst, 3):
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
        }
