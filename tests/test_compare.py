"""分支对比测试：两条流程并排执行、指标差值与失败处理。"""
from __future__ import annotations

import pytest

from core import compare, dataset_manager


def chain(*tool_ids) -> list[dict]:
    """把工具编号列表转成 Pipeline 需要的步骤字典列表。"""
    return [{"tool_id": tool_id, "params": {}} for tool_id in tool_ids]


def test_compare_reports_accuracy_gap():
    """标准化过的 SVM 应明显优于未标准化的，差值要为负（B − A）。"""
    dataset_manager.ensure_builtin()
    scaled = chain("T02", "T05", "T11", "T13")
    raw = chain("T05", "T11", "T13")
    result = compare.compare("wine", scaled, raw)
    assert result["both_ok"] is True
    rows = {row["key"]: row for row in result["rows"]}
    assert rows["accuracy"]["a"] > rows["accuracy"]["b"]
    assert rows["accuracy"]["delta"] < 0
    assert abs(rows["accuracy"]["delta"] - (rows["accuracy"]["b"] - rows["accuracy"]["a"])) < 1e-9


def test_diff_rows_skips_non_numeric_metrics():
    """差值只比较数字指标，字符串、布尔与列表不参与。"""
    first = {"metrics": {"accuracy": 0.9, "algorithm": "决策树", "normalized": False, "classes": ["a"]}}
    second = {"metrics": {"accuracy": 0.8}}
    rows = compare.diff_rows(first, second)
    assert [row["key"] for row in rows] == ["accuracy"]
    assert rows[0]["delta"] == pytest.approx(-0.1)


def test_failed_branch_still_returns_other_side():
    """一条链写错时不能让整个对比崩掉：另一边照常给结果，只标出失败。"""
    dataset_manager.ensure_builtin()
    good = chain("T02", "T05", "T08", "T13")
    broken = chain("T29")  # 缺回归模型，执行前就会被拦下
    result = compare.compare("iris", good, broken)
    assert result["both_ok"] is False
    assert result["a"]["status"] == "success"
    assert result["b"]["status"] == "error"
    assert result["b"]["message"]
    rows = {row["key"]: row for row in result["rows"]}
    assert rows["accuracy"]["a"] is not None and rows["accuracy"]["b"] is None
    assert rows["accuracy"]["delta"] is None


def test_compare_does_not_write_run_records():
    """对比是临时试算，不该往 outputs/runs 里堆运行记录。"""
    from core.pipeline import RUN_DIR

    dataset_manager.ensure_builtin()
    before = len(list(RUN_DIR.glob("run_*.json"))) if RUN_DIR.exists() else 0
    compare.compare("iris", chain("T02", "T05", "T08", "T13"), chain("T05", "T08", "T13"))
    after = len(list(RUN_DIR.glob("run_*.json"))) if RUN_DIR.exists() else 0
    assert before == after