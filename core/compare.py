"""分支对比：把两条步骤链在同一份数据上各跑一遍，给出逐项指标差异。"""
from __future__ import annotations

from .pipeline import Pipeline


def run_branch(dataset_id: str, steps: list[dict], name: str = "") -> dict:
    """在指定数据集上跑一条步骤链，返回状态、指标、图表与轨迹（不写运行记录）。"""
    chain = [{"tool_id": step["tool_id"], "params": dict(step.get("params") or {})}
             for step in steps]
    out = Pipeline(dataset_id, chain, note=name).run(save_record=False)
    return {
        "name": name,
        "steps": chain,
        "status": out["status"],
        "message": out.get("message", ""),
        "metrics": out.get("metrics") or {},
        "figures": out.get("figures") or [],
        "trace": out.get("trace") or [],
        "warnings": out.get("warnings") or [],
        "failed_step": out.get("failed_step"),
    }


def _numeric(value) -> bool:
    """只比较数字：布尔、字符串、列表、字典都跳过，避免算差值时类型炸掉。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def diff_rows(first: dict, second: dict) -> list[dict]:
    """按指标名对齐两条分支，返回 [{key, a, b, delta}]，delta 为 B - A。"""
    rows: list[dict] = []
    seen: set[str] = set()
    for key in list(first["metrics"]) + list(second["metrics"]):
        if key in seen:
            continue
        seen.add(key)
        a_value = first["metrics"].get(key)
        b_value = second["metrics"].get(key)
        if not (_numeric(a_value) or _numeric(b_value)):
            continue
        # 差值保留 6 位，消掉 0.8-0.9 = -0.09999999999999998 这类浮点噪声
        delta = round(b_value - a_value, 6) if (_numeric(a_value) and _numeric(b_value)) else None
        rows.append({"key": key, "a": a_value, "b": b_value, "delta": delta})
    return rows


def compare(dataset_id: str, a_steps: list[dict], b_steps: list[dict],
            names: tuple[str, str] = ("方案 A", "方案 B")) -> dict:
    """跑两条步骤链并对比：返回两条分支的完整结果与逐项差异。"""
    first = run_branch(dataset_id, a_steps, names[0])
    second = run_branch(dataset_id, b_steps, names[1])
    return {
        "a": first,
        "b": second,
        "both_ok": first["status"] == "success" and second["status"] == "success",
        "rows": diff_rows(first, second),
    }