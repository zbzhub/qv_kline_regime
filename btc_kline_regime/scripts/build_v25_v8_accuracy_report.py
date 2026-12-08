# ruff: noqa: E501

from __future__ import annotations

import argparse
import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from btc_kline_regime.algorithms.v2_5 import PreviewKlineRegimeEngine
from btc_kline_regime.calculation.config import load_config

STATES = (
    "UNILATERAL_UP",
    "CHOPPY_UP",
    "NARROW_RANGE",
    "WIDE_RANGE",
    "CHOPPY_DOWN",
    "UNILATERAL_DOWN",
)
DIRECTIONS = ("UP", "RANGE", "DOWN")
STATE_LABELS = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}
DIRECTION_LABELS = {"UP": "上涨", "RANGE": "震荡", "DOWN": "下跌"}
STATE_DIRECTION = {
    "UNILATERAL_UP": "UP",
    "CHOPPY_UP": "UP",
    "NARROW_RANGE": "RANGE",
    "WIDE_RANGE": "RANGE",
    "CHOPPY_DOWN": "DOWN",
    "UNILATERAL_DOWN": "DOWN",
}


@dataclass(frozen=True)
class ClassificationSummary:
    accuracy: float
    macro_f1: float
    balanced_accuracy: float
    kappa: float
    by_class: pd.DataFrame
    confusion: pd.DataFrame


def build_report(
    *,
    bars_path: Path,
    hourly_path: Path,
    reference_path: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    bars = pd.read_csv(bars_path, float_precision="round_trip")
    hourly = pd.read_csv(hourly_path, float_precision="round_trip")
    reference_source = pd.read_csv(reference_path)
    reference = pd.DataFrame(
        {
            "date": pd.to_datetime(reference_source["as_of_time"], utc=True).dt.date,
            "v8_state": reference_source["stable_state"].astype(str),
        }
    )
    _validate_reference(reference)

    config = load_config(config_path)
    engine = PreviewKlineRegimeEngine(config)
    calculated = engine.results_frame(
        engine.classify_history(
            bars,
            hourly,
            source="binance_spot_1d_plus_preview11h",
        )
    )
    candidate = pd.DataFrame(
        {
            "date": pd.to_datetime(calculated["as_of_time"], utc=True).dt.date,
            "v25_raw_state": calculated["raw_state"].astype(str),
            "v25_state": calculated["stable_state"].astype(str),
            "v25_confidence": calculated["confidence"].astype(float),
            "v25_transition_rule": calculated["transition_rule"].fillna("NONE").astype(str),
            "preview_direction_score": calculated["feature_preview_direction_score"].astype(
                float
            ),
            "preview_move_atr": calculated["feature_preview_move_atr"].astype(float),
        }
    )
    frame = reference.merge(candidate, on="date", how="inner", validate="one_to_one")
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame.empty:
        raise ValueError("V2.5 and V8 do not have aligned dates")
    frame["v8_direction"] = frame["v8_state"].map(STATE_DIRECTION)
    frame["v25_direction"] = frame["v25_state"].map(STATE_DIRECTION)
    if frame[["v8_direction", "v25_direction"]].isna().any().any():
        raise ValueError("comparison contains an unsupported regime state")
    frame["six_state_match"] = frame["v8_state"] == frame["v25_state"]
    frame["direction_match"] = frame["v8_direction"] == frame["v25_direction"]
    frame["year"] = pd.to_datetime(frame["date"]).dt.year

    six = _classification_summary(frame["v8_state"], frame["v25_state"], STATES)
    direction = _classification_summary(
        frame["v8_direction"], frame["v25_direction"], DIRECTIONS
    )
    periods = _period_metrics(frame)
    yearly = _yearly_metrics(frame)
    mismatch_runs = _mismatch_runs(frame)
    direction_lag = _boundary_lag(frame, "v8_direction", "v25_direction")
    six_state_lag = _boundary_lag(frame, "v8_state", "v25_state")
    missing_dates = sorted(set(reference["date"]) - set(frame["date"]))
    coverage = len(frame) / len(reference)
    switch_stats = _switch_stats(frame)

    state_metrics = six.by_class.copy()
    state_metrics.insert(0, "state_zh", [STATE_LABELS[value] for value in state_metrics.index])
    state_metrics.insert(0, "state", state_metrics.index)
    direction_metrics = direction.by_class.copy()
    direction_metrics.insert(
        0, "direction_zh", [DIRECTION_LABELS[value] for value in direction_metrics.index]
    )
    direction_metrics.insert(0, "direction", direction_metrics.index)

    daily_path = output_dir / "V25_VS_V8_DAILY_COMPARISON.csv"
    yearly_path = output_dir / "V25_VS_V8_YEARLY.csv"
    state_path = output_dir / "V25_VS_V8_STATE_METRICS.csv"
    summary_path = output_dir / "V25_VS_V8_SUMMARY.json"
    report_path = output_dir / "V25_VS_V8_ACCURACY_REPORT.html"
    frame.to_csv(daily_path, index=False)
    yearly.to_csv(yearly_path, index=False)
    state_metrics.to_csv(state_path, index=False)

    metadata = {
        "generated_from": {
            "daily_bars": str(bars_path),
            "hourly_bars": str(hourly_path),
            "v8_reference": str(reference_path),
            "v25_config": str(config_path),
        },
        "calculation_version": config.model.version,
        "reference_version": "v8.0.0 / buzhan revision 15",
        "reference_range": [str(reference["date"].min()), str(reference["date"].max())],
        "aligned_range": [str(frame["date"].min()), str(frame["date"].max())],
        "reference_days": int(len(reference)),
        "aligned_days": int(len(frame)),
        "coverage": coverage,
        "missing_dates": [str(value) for value in missing_dates],
        "six_state": _summary_dict(six),
        "three_direction": _summary_dict(direction),
        "six_state_tolerant_2d": _tolerant_accuracy(
            frame["v8_state"].to_numpy(), frame["v25_state"].to_numpy(), 2
        ),
        "six_state_tolerant_3d": _tolerant_accuracy(
            frame["v8_state"].to_numpy(), frame["v25_state"].to_numpy(), 3
        ),
        "direction_tolerant_2d": _tolerant_accuracy(
            frame["v8_direction"].to_numpy(), frame["v25_direction"].to_numpy(), 2
        ),
        "direction_tolerant_3d": _tolerant_accuracy(
            frame["v8_direction"].to_numpy(), frame["v25_direction"].to_numpy(), 3
        ),
        "switch_stats": switch_stats,
        "direction_boundary_lag": direction_lag,
        "six_state_boundary_lag": six_state_lag,
        "periods": periods.to_dict(orient="records"),
    }
    summary_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(
        _render_html(
            metadata=metadata,
            frame=frame,
            periods=periods,
            yearly=yearly,
            state_metrics=state_metrics,
            direction_metrics=direction_metrics,
            six_confusion=six.confusion,
            direction_confusion=direction.confusion,
            mismatch_runs=mismatch_runs,
        ),
        encoding="utf-8",
    )
    return {"report": report_path, "metadata": metadata}


def _validate_reference(reference: pd.DataFrame) -> None:
    if reference.empty:
        raise ValueError("V8 reference is empty")
    if reference["date"].duplicated().any():
        raise ValueError("V8 reference contains duplicate dates")
    invalid = sorted(set(reference["v8_state"]) - set(STATES))
    if invalid:
        raise ValueError(f"V8 reference contains unsupported states: {invalid}")


def _classification_summary(
    actual: pd.Series,
    predicted: pd.Series,
    labels: tuple[str, ...],
) -> ClassificationSummary:
    actual_values = actual.to_numpy(dtype=str)
    predicted_values = predicted.to_numpy(dtype=str)
    confusion = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for left, right in zip(actual_values, predicted_values, strict=True):
        confusion.loc[left, right] += 1
    rows = []
    for label in labels:
        true_positive = int(confusion.loc[label, label])
        actual_count = int(confusion.loc[label].sum())
        predicted_count = int(confusion[label].sum())
        precision = _ratio(true_positive, predicted_count)
        recall = _ratio(true_positive, actual_count)
        f1 = _ratio(2.0 * precision * recall, precision + recall)
        rows.append(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": actual_count,
                "predicted_days": predicted_count,
            }
        )
    by_class = pd.DataFrame(rows, index=labels)
    accuracy = float(np.mean(actual_values == predicted_values))
    expected = sum(
        float((actual_values == label).mean()) * float((predicted_values == label).mean())
        for label in labels
    )
    kappa = _ratio(accuracy - expected, 1.0 - expected)
    return ClassificationSummary(
        accuracy=accuracy,
        macro_f1=float(by_class["f1"].mean()),
        balanced_accuracy=float(by_class["recall"].mean()),
        kappa=kappa,
        by_class=by_class,
        confusion=confusion,
    )


def _summary_dict(summary: ClassificationSummary) -> dict[str, float]:
    return {
        "accuracy": summary.accuracy,
        "macro_f1": summary.macro_f1,
        "balanced_accuracy": summary.balanced_accuracy,
        "kappa": summary.kappa,
    }


def _period_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(frame["date"])
    periods = (
        ("全样本", pd.Series(True, index=frame.index)),
        ("参数选择期 2021-2024", dates <= pd.Timestamp("2024-12-31")),
        ("独立验证期 2025+", dates >= pd.Timestamp("2025-01-01")),
    )
    rows = []
    for name, mask in periods:
        sample = frame.loc[mask]
        six = _classification_summary(sample["v8_state"], sample["v25_state"], STATES)
        direction = _classification_summary(
            sample["v8_direction"], sample["v25_direction"], DIRECTIONS
        )
        rows.append(
            {
                "period": name,
                "days": len(sample),
                "six_accuracy": six.accuracy,
                "six_tolerant_2d": _tolerant_accuracy(
                    sample["v8_state"].to_numpy(), sample["v25_state"].to_numpy(), 2
                ),
                "six_tolerant_3d": _tolerant_accuracy(
                    sample["v8_state"].to_numpy(), sample["v25_state"].to_numpy(), 3
                ),
                "six_macro_f1": six.macro_f1,
                "direction_accuracy": direction.accuracy,
                "direction_tolerant_2d": _tolerant_accuracy(
                    sample["v8_direction"].to_numpy(),
                    sample["v25_direction"].to_numpy(),
                    2,
                ),
                "direction_tolerant_3d": _tolerant_accuracy(
                    sample["v8_direction"].to_numpy(),
                    sample["v25_direction"].to_numpy(),
                    3,
                ),
                "direction_macro_f1": direction.macro_f1,
            }
        )
    return pd.DataFrame(rows)


def _yearly_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, sample in frame.groupby("year", sort=True):
        six = _classification_summary(sample["v8_state"], sample["v25_state"], STATES)
        direction = _classification_summary(
            sample["v8_direction"], sample["v25_direction"], DIRECTIONS
        )
        rows.append(
            {
                "year": int(year),
                "days": len(sample),
                "six_accuracy": six.accuracy,
                "six_tolerant_2d": _tolerant_accuracy(
                    sample["v8_state"].to_numpy(), sample["v25_state"].to_numpy(), 2
                ),
                "six_tolerant_3d": _tolerant_accuracy(
                    sample["v8_state"].to_numpy(), sample["v25_state"].to_numpy(), 3
                ),
                "six_macro_f1": six.macro_f1,
                "direction_accuracy": direction.accuracy,
                "direction_tolerant_2d": _tolerant_accuracy(
                    sample["v8_direction"].to_numpy(),
                    sample["v25_direction"].to_numpy(),
                    2,
                ),
                "direction_tolerant_3d": _tolerant_accuracy(
                    sample["v8_direction"].to_numpy(),
                    sample["v25_direction"].to_numpy(),
                    3,
                ),
                "direction_macro_f1": direction.macro_f1,
            }
        )
    return pd.DataFrame(rows)


def _tolerant_accuracy(actual: np.ndarray, predicted: np.ndarray, grace_days: int) -> float:
    actual = actual.astype(str)
    predicted = predicted.astype(str)
    accepted = actual == predicted
    boundaries = np.flatnonzero(actual[1:] != actual[:-1]) + 1
    for boundary in boundaries:
        previous = actual[boundary - 1]
        end = min(boundary + grace_days, len(actual))
        accepted[boundary:end] |= predicted[boundary:end] == previous
    return float(np.mean(accepted))


def _switch_stats(frame: pd.DataFrame) -> dict[str, int]:
    dates = pd.to_datetime(frame["date"])
    contiguous = dates.diff().dt.days.eq(1).to_numpy()

    def switches(column: str) -> int:
        values = frame[column].to_numpy(dtype=str)
        return int(np.count_nonzero((values[1:] != values[:-1]) & contiguous[1:]))

    return {
        "v8_six_state_switches": switches("v8_state"),
        "v25_six_state_switches": switches("v25_state"),
        "v8_direction_switches": switches("v8_direction"),
        "v25_direction_switches": switches("v25_direction"),
    }


def _boundary_lag(frame: pd.DataFrame, actual_column: str, predicted_column: str) -> dict:
    dates = pd.to_datetime(frame["date"]).reset_index(drop=True)
    actual = frame[actual_column].to_numpy(dtype=str)
    predicted = frame[predicted_column].to_numpy(dtype=str)
    lags = []
    unresolved = 0
    for index in range(1, len(frame)):
        if (dates.iloc[index] - dates.iloc[index - 1]).days != 1:
            continue
        if actual[index] == actual[index - 1]:
            continue
        boundary_date = dates.iloc[index]
        matched = None
        for cursor in range(index, len(frame)):
            day_offset = (dates.iloc[cursor] - boundary_date).days
            if day_offset > 7:
                break
            if predicted[cursor] == actual[index]:
                matched = day_offset
                break
        if matched is None:
            unresolved += 1
        else:
            lags.append(int(matched))
    total = len(lags) + unresolved
    return {
        "boundaries": total,
        "resolved_within_7d": len(lags),
        "unresolved_within_7d": unresolved,
        "mean_lag_days": float(np.mean(lags)) if lags else 0.0,
        "median_lag_days": float(np.median(lags)) if lags else 0.0,
        "within_2d_share": _ratio(sum(value <= 2 for value in lags), total),
        "within_3d_share": _ratio(sum(value <= 3 for value in lags), total),
    }


def _mismatch_runs(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    current: dict[str, Any] | None = None
    for row in frame.itertuples(index=False):
        if row.six_state_match:
            if current:
                rows.append(current)
                current = None
            continue
        row_date = pd.Timestamp(row.date)
        same_run = (
            current
            and (row_date - current["last_date"]).days == 1
            and current["v8_state"] == row.v8_state
            and current["v25_state"] == row.v25_state
        )
        if not same_run:
            if current:
                rows.append(current)
            current = {
                "start_date": row_date,
                "end_date": row_date,
                "last_date": row_date,
                "days": 1,
                "v8_state": row.v8_state,
                "v25_state": row.v25_state,
            }
        else:
            current["end_date"] = row_date
            current["last_date"] = row_date
            current["days"] += 1
    if current:
        rows.append(current)
    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows).drop(columns="last_date")
    return result.sort_values(["days", "start_date"], ascending=[False, True]).head(12)


def _render_html(
    *,
    metadata: dict,
    frame: pd.DataFrame,
    periods: pd.DataFrame,
    yearly: pd.DataFrame,
    state_metrics: pd.DataFrame,
    direction_metrics: pd.DataFrame,
    six_confusion: pd.DataFrame,
    direction_confusion: pd.DataFrame,
    mismatch_runs: pd.DataFrame,
) -> str:
    six = metadata["six_state"]
    direction = metadata["three_direction"]
    holdout = periods.loc[periods["period"] == "独立验证期 2025+"].iloc[0]
    coverage = metadata["coverage"]
    conclusion = (
        "V2.5更适合作为上涨、震荡、下跌三方向的实时辅助标签，"
        "暂不适合直接替代V8的六状态人工后视分段。"
    )
    period_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(row.period))}</td><td>{int(row.days)}</td>"
        f"<td>{_pct(row.six_accuracy)}</td><td>{_pct(row.six_tolerant_2d)}</td>"
        f"<td>{_pct(row.six_tolerant_3d)}</td>"
        f"<td>{_pct(row.six_macro_f1)}</td><td>{_pct(row.direction_accuracy)}</td>"
        f"<td>{_pct(row.direction_tolerant_2d)}</td>"
        f"<td>{_pct(row.direction_tolerant_3d)}</td>"
        f"<td>{_pct(row.direction_macro_f1)}</td></tr>"
        for row in periods.itertuples()
    )
    tolerance_rows = "".join(
        "<tr>"
        f"<td>{html.escape(name)}</td><td>{_pct(strict)}</td>"
        f"<td>{_pct(tolerant_2d)}</td><td>{_pp(tolerant_2d - strict)}</td>"
        f"<td>{_pct(tolerant_3d)}</td><td>{_pp(tolerant_3d - tolerant_2d)}</td></tr>"
        for name, strict, tolerant_2d, tolerant_3d in (
            (
                "全样本 · 六状态",
                periods.iloc[0].six_accuracy,
                periods.iloc[0].six_tolerant_2d,
                periods.iloc[0].six_tolerant_3d,
            ),
            (
                "全样本 · 三方向",
                periods.iloc[0].direction_accuracy,
                periods.iloc[0].direction_tolerant_2d,
                periods.iloc[0].direction_tolerant_3d,
            ),
            (
                "2025+ · 六状态",
                holdout.six_accuracy,
                holdout.six_tolerant_2d,
                holdout.six_tolerant_3d,
            ),
            (
                "2025+ · 三方向",
                holdout.direction_accuracy,
                holdout.direction_tolerant_2d,
                holdout.direction_tolerant_3d,
            ),
        )
    )
    yearly_rows = "".join(
        "<tr>"
        f"<td>{int(row.year)}</td><td>{int(row.days)}</td>"
        f"<td>{_pct(row.six_accuracy)}</td><td>{_pct(row.six_tolerant_2d)}</td>"
        f"<td>{_pct(row.six_tolerant_3d)}</td><td>{_pct(row.six_macro_f1)}</td>"
        f"<td>{_metric_bar(row.direction_accuracy)}</td>"
        f"<td>{_pct(row.direction_tolerant_2d)}</td>"
        f"<td>{_pct(row.direction_tolerant_3d)}</td>"
        f"<td>{_pct(row.direction_macro_f1)}</td></tr>"
        for row in yearly.itertuples()
    )
    state_rows = "".join(
        "<tr>"
        f"<td>{html.escape(row.state_zh)}</td><td>{int(row.support)}</td>"
        f"<td>{int(row.predicted_days)}</td><td>{_pct(row.precision)}</td>"
        f"<td>{_pct(row.recall)}</td><td>{_pct(row.f1)}</td></tr>"
        for row in state_metrics.itertuples(index=False)
    )
    direction_rows = "".join(
        "<tr>"
        f"<td>{html.escape(row.direction_zh)}</td><td>{int(row.support)}</td>"
        f"<td>{int(row.predicted_days)}</td><td>{_pct(row.precision)}</td>"
        f"<td>{_pct(row.recall)}</td><td>{_pct(row.f1)}</td></tr>"
        for row in direction_metrics.itertuples(index=False)
    )
    mismatch_rows = "".join(
        "<tr>"
        f"<td>{pd.Timestamp(row.start_date).date()}</td>"
        f"<td>{pd.Timestamp(row.end_date).date()}</td><td>{int(row.days)}</td>"
        f"<td>{STATE_LABELS[row.v8_state]}</td><td>{STATE_LABELS[row.v25_state]}</td></tr>"
        for row in mismatch_runs.itertuples(index=False)
    )
    missing = metadata["missing_dates"]
    missing_text = "、".join(missing) if missing else "无"
    switches = metadata["switch_stats"]
    direction_lag = metadata["direction_boundary_lag"]
    six_lag = metadata["six_state_boundary_lag"]
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC K线形态 V2.5 与 V8 准确性对照分析</title>
<style>
:root{{--ink:#17212b;--muted:#63717d;--line:#d9e0e5;--paper:#fff;--wash:#f2f4f5;--green:#207352;--blue:#286b9e;--amber:#a86416;--red:#a6423e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font:15px/1.62 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;letter-spacing:0}}
header{{background:#172630;color:#fff;border-bottom:5px solid #2f8b68;padding:30px 0 27px}}.wrap{{width:min(1220px,calc(100% - 36px));margin:auto}}
h1{{font-size:30px;line-height:1.25;margin:4px 0 7px}}header p{{margin:0;color:#d5dfe4}}main{{padding:22px 0 38px}}
section{{background:var(--paper);border:1px solid var(--line);border-radius:6px;padding:22px;margin-bottom:16px}}h2{{font-size:20px;margin:0 0 12px}}h3{{font-size:16px;margin:20px 0 8px}}
.metrics{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}}.metric{{border-top:4px solid var(--blue);background:#f7f9fa;padding:12px;min-height:94px}}.metric.good{{border-color:var(--green)}}.metric.warn{{border-color:var(--amber)}}.metric strong{{display:block;font-size:24px;margin:3px 0}}.metric span,.note{{font-size:13px;color:var(--muted)}}
.verdict{{border-left:5px solid var(--amber);background:#fff7eb;padding:14px 16px;margin-top:14px}}.method{{border-left:5px solid var(--blue);background:#eef5fa;padding:14px 16px}}
.table{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th{{background:#eef2f4}}th:first-child,td:first-child{{text-align:left}}
.heat td{{text-align:center;min-width:70px}}.heat th{{text-align:center}}.heat th:first-child,.heat td:first-child{{text-align:left}}.bar{{display:grid;grid-template-columns:minmax(90px,1fr) 46px;align-items:center;gap:8px}}.track{{height:9px;background:#e4e9ec}}.fill{{height:9px;background:var(--green)}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}code{{font-family:ui-monospace,Consolas,monospace}}ul{{margin:8px 0;padding-left:22px}}
@media(max-width:850px){{.metrics{{grid-template-columns:1fr 1fr}}.two{{grid-template-columns:1fr}}}}@media(max-width:520px){{.metrics{{grid-template-columns:1fr}}.wrap{{width:calc(100% - 20px)}}section{{padding:15px}}h1{{font-size:25px}}}}
@media print{{body{{background:#fff}}section{{break-inside:avoid}}}}
</style></head><body>
<header><div class="wrap"><div>V2.5 CAUSAL MODEL vs V8 HINDSIGHT LABELS</div><h1>BTC K线形态准确性对照分析</h1><p>生产V2.5晚19点模型，与V8人工目视后视分段逐日对齐</p></div></header>
<main class="wrap">
<section><h2>结论摘要</h2><div class="metrics">
<div class="metric warn"><span>六状态严格准确率</span><strong>{_pct(six['accuracy'])}</strong><span>完全相同的六分类标签</span></div>
<div class="metric"><span>六状态2天容忍</span><strong>{_pct(metadata['six_state_tolerant_2d'])}</strong><span>较严格口径{_pp(metadata['six_state_tolerant_2d'] - six['accuracy'])}</span></div>
<div class="metric good"><span>三方向严格准确率</span><strong>{_pct(direction['accuracy'])}</strong><span>上涨 / 震荡 / 下跌</span></div>
<div class="metric good"><span>三方向2天容忍</span><strong>{_pct(metadata['direction_tolerant_2d'])}</strong><span>较严格口径{_pp(metadata['direction_tolerant_2d'] - direction['accuracy'])}</span></div>
<div class="metric good"><span>三方向3天容忍</span><strong>{_pct(metadata['direction_tolerant_3d'])}</strong><span>允许模型在边界后延迟3天</span></div>
<div class="metric"><span>2025+方向准确率</span><strong>{_pct(holdout.direction_accuracy)}</strong><span>未参与参数选择的验证期</span></div>
</div><div class="verdict"><strong>{conclusion}</strong><br>六分类差异主要还包含“单边/震荡趋势”和“窄幅/宽幅”的细分差异；三方向结果更能衡量当前V2.5的生产目标。</div></section>

<section><h2>比较口径</h2><div class="method">
<strong>V2.5：</strong>因果模型。判断UTC日期T时，只使用T及以前完整日K，以及T+1前11根已闭合小时K；正常决策时间为北京时间19:00。<br>
<strong>V8：</strong>人工目视后视分段。可以观察完整历史和后续走势，边界更平滑，但不是当时可直接获得的实时标签。<br>
<strong>2天容忍规则：</strong>仅在V8发生状态切换后的当天和次日，V2.5继续给出V8切换前状态也算可接受；第3天起必须命中新状态。普通区间内的错判仍按错误计算。3天容忍以同样方式扩展到边界后的前3天。<br>
<strong>评价原则：</strong>六状态严格一致率用于检查细分类；三方向严格准确率和2天容忍准确率作为主要生产参照，3天容忍用于观察更宽松的延迟上限。
</div><p class="note">对齐区间：{metadata['aligned_range'][0]} 至 {metadata['aligned_range'][1]}；V8共{metadata['reference_days']}天，对齐{metadata['aligned_days']}天，覆盖率{_pct(coverage)}。缺失日期：{html.escape(missing_text)}。</p></section>

<section><h2>2天容忍度对照</h2><div class="table"><table><thead><tr><th>样本与粒度</th><th>严格准确率</th><th>2天容忍</th><th>相对严格提升</th><th>3天容忍</th><th>2天放宽至3天再提升</th></tr></thead><tbody>{tolerance_rows}</tbody></table></div><p class="note">“提升”单位为百分点。2天容忍只消化V8边界附近的合理确认延迟，不改变非边界日期的判定；因此比3天容忍更适合作为日常验收参照。</p></section>

<section><h2>分阶段结果</h2><div class="table"><table><thead><tr><th>区间</th><th>天数</th><th>六状态严格</th><th>六状态2天容忍</th><th>六状态3天容忍</th><th>六状态Macro F1</th><th>三方向严格</th><th>三方向2天容忍</th><th>三方向3天容忍</th><th>三方向Macro F1</th></tr></thead><tbody>{period_rows}</tbody></table></div><p class="note">2021-2024用于V2.5阈值选择，不能当成独立样本；2025以后结果更接近真实外推表现。</p></section>

<section><h2>逐年表现</h2><div class="table"><table><thead><tr><th>年份</th><th>天数</th><th>六状态严格</th><th>六状态2天容忍</th><th>六状态3天容忍</th><th>六状态Macro F1</th><th>三方向严格</th><th>三方向2天容忍</th><th>三方向3天容忍</th><th>三方向Macro F1</th></tr></thead><tbody>{yearly_rows}</tbody></table></div></section>

<section><h2>分类表现</h2><div class="two"><div><h3>六状态</h3><div class="table"><table><thead><tr><th>V8状态</th><th>实际天数</th><th>预测天数</th><th>精确率</th><th>召回率</th><th>F1</th></tr></thead><tbody>{state_rows}</tbody></table></div></div><div><h3>三方向</h3><div class="table"><table><thead><tr><th>V8方向</th><th>实际天数</th><th>预测天数</th><th>精确率</th><th>召回率</th><th>F1</th></tr></thead><tbody>{direction_rows}</tbody></table></div></div></div></section>

<section><h2>混淆矩阵</h2><div class="two"><div><h3>六状态，行是V8，列是V2.5</h3>{_confusion_html(six_confusion, STATE_LABELS)}</div><div><h3>三方向，行是V8，列是V2.5</h3>{_confusion_html(direction_confusion, DIRECTION_LABELS)}</div></div></section>

<section><h2>边界与切换</h2><div class="metrics">
<div class="metric"><span>V8六状态切换</span><strong>{switches['v8_six_state_switches']}</strong><span>V2.5为{switches['v25_six_state_switches']}次</span></div>
<div class="metric"><span>V8方向切换</span><strong>{switches['v8_direction_switches']}</strong><span>V2.5为{switches['v25_direction_switches']}次</span></div>
<div class="metric"><span>方向边界中位延迟</span><strong>{direction_lag['median_lag_days']:.1f}天</strong><span>3天内匹配{_pct(direction_lag['within_3d_share'])}</span></div>
<div class="metric"><span>六状态边界中位延迟</span><strong>{six_lag['median_lag_days']:.1f}天</strong><span>3天内匹配{_pct(six_lag['within_3d_share'])}</span></div>
</div><p class="note">延迟只统计V8发生切换后，V2.5在7天内首次进入新状态的时间；无法在7天内匹配的边界计为未解决。</p></section>

<section><h2>最长连续分歧区间</h2><div class="table"><table><thead><tr><th>开始日期</th><th>结束日期</th><th>天数</th><th>V8</th><th>V2.5</th></tr></thead><tbody>{mismatch_rows}</tbody></table></div></section>

<section><h2>如何使用这组结果</h2><ul>
<li>策略只需要大方向过滤时，优先使用三方向结果，并允许2至3天确认延迟。</li>
<li>需要区分单边与震荡趋势、窄幅与宽幅时，不能把V2.5直接视作V8自动替代品。</li>
<li>V8是后视标签，适合训练和复盘；V2.5是生产时点可获得的因果标签，适合实盘流程。</li>
<li>后续优化应优先提升2025以后独立验证期的方向Macro F1和下跌召回，而不是继续拟合2021-2024。</li>
</ul></section>

<section><h2>复现信息</h2><div class="table"><table><tbody>
<tr><th>V2.5版本</th><td><code>{html.escape(metadata['calculation_version'])}</code></td></tr>
<tr><th>V8版本</th><td><code>{html.escape(metadata['reference_version'])}</code></td></tr>
<tr><th>日K</th><td><code>{html.escape(metadata['generated_from']['daily_bars'])}</code></td></tr>
<tr><th>小时K</th><td><code>{html.escape(metadata['generated_from']['hourly_bars'])}</code></td></tr>
<tr><th>V8参考</th><td><code>{html.escape(metadata['generated_from']['v8_reference'])}</code></td></tr>
<tr><th>配置</th><td><code>{html.escape(metadata['generated_from']['v25_config'])}</code></td></tr>
</tbody></table></div></section>
</main></body></html>"""


def _confusion_html(confusion: pd.DataFrame, labels: dict[str, str]) -> str:
    maximum = max(int(confusion.to_numpy().max()), 1)
    header = "".join(f"<th>{html.escape(labels[column])}</th>" for column in confusion.columns)
    rows = []
    for index, row in confusion.iterrows():
        cells = []
        for value in row:
            alpha = 0.08 + 0.62 * int(value) / maximum
            cells.append(
                f"<td style='background:rgba(32,115,82,{alpha:.3f})'>{int(value)}</td>"
            )
        rows.append(f"<tr><th>{html.escape(labels[index])}</th>{''.join(cells)}</tr>")
    return (
        "<div class='table'><table class='heat'><thead><tr><th>V8 \\ V2.5</th>"
        + header
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _metric_bar(value: float) -> str:
    width = max(0.0, min(float(value), 1.0)) * 100.0
    return (
        "<div class='bar'><div class='track'>"
        f"<div class='fill' style='width:{width:.1f}%'></div></div>"
        f"<strong>{_pct(value)}</strong></div>"
    )


def _pct(value: float) -> str:
    return f"{float(value):.1%}"


def _pp(value: float) -> str:
    return f"{float(value) * 100:+.1f}个百分点"


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the V2.5 versus V8 accuracy report")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = build_report(
        bars_path=args.bars,
        hourly_path=args.hourly,
        reference_path=args.reference,
        config_path=args.config,
        output_dir=args.output_dir,
    )
    print(json.dumps(result["metadata"], ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
