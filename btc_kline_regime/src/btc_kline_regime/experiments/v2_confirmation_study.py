# ruff: noqa: E501

from __future__ import annotations

import argparse
import html
import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..calculation.config import RegimeConfig, load_config
from ..calculation.engine import KlineRegimeEngine
from ..calculation.models import RegimeState

STATES = [state.value for state in RegimeState if state != RegimeState.DATA_UNAVAILABLE]
STATE_ZH = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "UNILATERAL_DOWN": "单边下跌",
    "CHOPPY_DOWN": "震荡下跌",
}
DIRECTION = {
    "UNILATERAL_UP": "UP",
    "CHOPPY_UP": "UP",
    "NARROW_RANGE": "RANGE",
    "WIDE_RANGE": "RANGE",
    "UNILATERAL_DOWN": "DOWN",
    "CHOPPY_DOWN": "DOWN",
}
VARIANT_ORDER = ["current", "confirm_2d", "confirm_3d", "confirm_4d", "confirm_5d"]


def build_uniform_confirmation_config(base: RegimeConfig, days: int) -> RegimeConfig:
    """Create a causal V2 candidate where every normal switch needs the same streak."""
    if days not in {2, 3, 4, 5}:
        raise ValueError("confirmation days must be one of 2, 3, 4 or 5")
    state_machine = replace(
        base.state_machine,
        confirmation_days=days,
        trend_exit_confirmation_days=days,
        opposite_confirmation_days=days,
        unilateral_promotion_confirmation_days=days,
        unilateral_downgrade_confirmation_days=days,
        protected_directional_confirmation_days=days,
        reentry_cooldown_days=days,
        allow_strong_immediate_switch=False,
    )
    # The current reversal branch can bypass confirmation on an extreme one-day score.
    # Raising only this threshold keeps reversal target detection but makes the experiment
    # compare confirmation periods on equal terms.
    reversal = replace(base.reversal, immediate_score_threshold=1_000_000.0)
    candidate = replace(base, state_machine=state_machine, reversal=reversal)
    candidate.validate()
    return candidate


def result_frame(engine: KlineRegimeEngine, bars: pd.DataFrame, variant: str) -> pd.DataFrame:
    results = engine.classify_history(bars, source="binance_experiment")
    frame = engine.results_frame(results)
    frame["date"] = pd.to_datetime(frame["as_of_time"], utc=True).dt.date
    frame["variant"] = variant
    return frame


def align_with_reference(prediction: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    truth = reference.loc[:, ["date", "reference_state"]].copy()
    aligned = prediction.merge(truth, on="date", how="inner", validate="one_to_one")
    if aligned.empty:
        raise ValueError("prediction and reference do not share any dates")
    aligned["correct"] = aligned["stable_state"] == aligned["reference_state"]
    aligned["direction_correct"] = (
        aligned["stable_state"].map(DIRECTION) == aligned["reference_state"].map(DIRECTION)
    )
    return aligned.sort_values("date").reset_index(drop=True)


def segments(frame: pd.DataFrame, state_column: str) -> pd.DataFrame:
    values = frame.loc[:, ["date", state_column]].copy().reset_index(drop=True)
    values["segment_id"] = values[state_column].ne(values[state_column].shift()).cumsum()
    rows = []
    for segment_id, group in values.groupby("segment_id", sort=True):
        rows.append(
            {
                "segment_id": int(segment_id),
                "state": str(group[state_column].iloc[0]),
                "start_date": group["date"].iloc[0],
                "end_date": group["date"].iloc[-1],
                "duration": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def transition_lags(frame: pd.DataFrame, *, horizon_days: int = 30) -> list[int]:
    reference = frame["reference_state"]
    boundary_indices = np.flatnonzero(reference.ne(reference.shift()).to_numpy())[1:]
    lags: list[int] = []
    for index in boundary_indices:
        target = reference.iloc[index]
        end = min(index + horizon_days + 1, len(frame))
        future = frame["stable_state"].iloc[index:end].to_numpy()
        matches = np.flatnonzero(future == target)
        if len(matches):
            lags.append(int(matches[0]))
    return lags


def classification_metrics(frame: pd.DataFrame) -> tuple[dict[str, float], list[dict[str, Any]]]:
    per_state = []
    f1_values = []
    for state in STATES:
        actual = frame["reference_state"] == state
        predicted = frame["stable_state"] == state
        true_positive = int((actual & predicted).sum())
        false_positive = int((~actual & predicted).sum())
        false_negative = int((actual & ~predicted).sum())
        precision = _ratio(true_positive, true_positive + false_positive)
        recall = _ratio(true_positive, true_positive + false_negative)
        f1 = _ratio(2 * precision * recall, precision + recall)
        f1_values.append(f1)
        per_state.append(
            {
                "state": state,
                "support": int(actual.sum()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return (
        {
            "accuracy": float(frame["correct"].mean()),
            "macro_f1": float(np.mean(f1_values)),
            "direction_accuracy": float(frame["direction_correct"].mean()),
        },
        per_state,
    )


def stability_metrics(frame: pd.DataFrame) -> dict[str, float]:
    predicted_segments = segments(frame, "stable_state")
    reference_segments = segments(frame, "reference_state")
    whipsaws = 0
    for index in range(1, len(predicted_segments) - 1):
        previous = predicted_segments.iloc[index - 1]
        middle = predicted_segments.iloc[index]
        following = predicted_segments.iloc[index + 1]
        if (
            previous["state"] == following["state"]
            and int(middle["duration"]) <= 5
        ):
            whipsaws += 1
    lags = transition_lags(frame)
    reference_switches = max(len(reference_segments) - 1, 0)
    matched = len(lags)
    return {
        "switches": float(max(len(predicted_segments) - 1, 0)),
        "reference_switches": float(reference_switches),
        "median_segment_days": float(predicted_segments["duration"].median()),
        "short_segments_2d": float((predicted_segments["duration"] <= 2).sum()),
        "short_segments_5d": float((predicted_segments["duration"] <= 5).sum()),
        "whipsaws_5d": float(whipsaws),
        "transition_match_rate": _ratio(matched, reference_switches),
        "median_transition_lag": float(np.median(lags)) if lags else math.nan,
        "mean_transition_lag": float(np.mean(lags)) if lags else math.nan,
        "p90_transition_lag": float(np.percentile(lags, 90)) if lags else math.nan,
    }


def raw_reliability_score(frame: pd.DataFrame, confirmation_days: int) -> np.ndarray:
    raw_agrees = frame["raw_state"] == frame["stable_state"]
    raw_confidence = frame["raw_confidence"].astype(float).clip(0.0, 1.0)
    evidence_for_stable = np.where(raw_agrees, raw_confidence, 1.0 - raw_confidence)
    pending_progress = (
        frame["pending_days"].fillna(0).astype(float) / max(confirmation_days, 1)
    ).clip(0.0, 1.0)
    confirmation_support = np.where(raw_agrees, 1.0, 1.0 - pending_progress)
    risk_support = 1.0 - frame["transition_risk"].astype(float).clip(0.0, 100.0) / 100.0
    quality = frame["quality_score"].astype(float).clip(0.0, 1.0)
    return np.clip(
        0.45 * evidence_for_stable
        + 0.25 * risk_support
        + 0.20 * confirmation_support
        + 0.10 * quality,
        0.0,
        1.0,
    )


def fit_confidence_calibrator(
    scores: np.ndarray,
    correct: np.ndarray,
    *,
    bins: int = 10,
) -> list[dict[str, float]]:
    if len(scores) != len(correct) or not len(scores):
        raise ValueError("confidence calibration requires aligned non-empty arrays")
    order = np.argsort(scores, kind="stable")
    groups = []
    for indices in np.array_split(order, min(bins, len(order))):
        if not len(indices):
            continue
        groups.append(
            {
                "upper": float(np.max(scores[indices])),
                "count": float(len(indices)),
                "correct": float(np.sum(correct[indices])),
            }
        )
    blocks: list[dict[str, float]] = []
    for group in groups:
        blocks.append(group)
        while len(blocks) >= 2:
            left = blocks[-2]
            right = blocks[-1]
            left_rate = left["correct"] / left["count"]
            right_rate = right["correct"] / right["count"]
            if left_rate <= right_rate:
                break
            blocks[-2:] = [
                {
                    "upper": right["upper"],
                    "count": left["count"] + right["count"],
                    "correct": left["correct"] + right["correct"],
                }
            ]
    return [
        {
            "upper": block["upper"],
            "confidence": block["correct"] / block["count"],
            "count": block["count"],
        }
        for block in blocks
    ]


def apply_confidence_calibrator(
    scores: np.ndarray,
    calibrator: list[dict[str, float]],
) -> np.ndarray:
    boundaries = np.array([item["upper"] for item in calibrator], dtype=float)
    probabilities = np.array([item["confidence"] for item in calibrator], dtype=float)
    indices = np.searchsorted(boundaries, scores, side="left")
    return probabilities[np.clip(indices, 0, len(probabilities) - 1)]


def confidence_metrics(frame: pd.DataFrame, confirmation_days: int) -> dict[str, Any]:
    dates = pd.to_datetime(frame["date"])
    calibration_mask = dates < pd.Timestamp("2025-01-01")
    validation_mask = ~calibration_mask
    if not calibration_mask.any() or not validation_mask.any():
        raise ValueError("study requires both calibration and validation periods")
    scores = raw_reliability_score(frame, confirmation_days)
    correct = frame["correct"].astype(float).to_numpy()
    calibrator = fit_confidence_calibrator(scores[calibration_mask], correct[calibration_mask])
    calibrated = apply_confidence_calibrator(scores, calibrator)
    validation_confidence = calibrated[validation_mask]
    validation_correct = correct[validation_mask]
    ece = _expected_calibration_error(validation_confidence, validation_correct)
    threshold = 0.50
    high_mask = validation_confidence >= threshold
    return {
        "confidence": calibrated,
        "calibrator": calibrator,
        "validation_brier": float(np.mean((validation_confidence - validation_correct) ** 2)),
        "validation_ece": ece,
        "validation_mean_confidence": float(np.mean(validation_confidence)),
        "validation_accuracy": float(np.mean(validation_correct)),
        "high_confidence_threshold": threshold,
        "high_confidence_coverage": float(np.mean(high_mask)),
        "high_confidence_accuracy": (
            float(np.mean(validation_correct[high_mask])) if high_mask.any() else math.nan
        ),
    }


def composite_score(metrics: dict[str, Any]) -> float:
    lag = metrics["median_transition_lag"]
    lag_score = 0.0 if math.isnan(lag) else max(0.0, 1.0 - min(lag / 10.0, 1.0))
    reference_switches = max(metrics["reference_switches"], 1.0)
    switch_similarity = max(
        0.0,
        1.0 - min(abs(metrics["switches"] - reference_switches) / reference_switches, 1.0),
    )
    whipsaw_rate = metrics["whipsaws_5d"] / max(metrics["switches"], 1.0)
    whipsaw_score = max(0.0, 1.0 - min(whipsaw_rate / 0.20, 1.0))
    calibration_score = max(0.0, 1.0 - metrics["validation_ece"])
    return 100.0 * (
        0.25 * metrics["accuracy"]
        + 0.25 * metrics["macro_f1"]
        + 0.15 * metrics["direction_accuracy"]
        + 0.10 * metrics["transition_match_rate"]
        + 0.10 * lag_score
        + 0.05 * switch_similarity
        + 0.05 * whipsaw_score
        + 0.05 * calibration_score
    )


def run_study(
    *,
    bars_path: Path,
    reference_path: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    bars = pd.read_csv(bars_path)
    reference_raw = pd.read_csv(reference_path)
    reference = pd.DataFrame(
        {
            "date": pd.to_datetime(reference_raw["as_of_time"], utc=True).dt.date,
            "reference_state": reference_raw["stable_state"].astype(str),
        }
    )
    base = load_config(config_path)
    variants: list[tuple[str, int, RegimeConfig]] = [("current", 2, base)]
    variants.extend(
        (f"confirm_{days}d", days, build_uniform_confirmation_config(base, days))
        for days in (2, 3, 4, 5)
    )
    summaries = []
    per_state: dict[str, list[dict[str, Any]]] = {}
    calibration: dict[str, list[dict[str, float]]] = {}
    daily_frames = []
    for variant, confirmation_days, config in variants:
        predicted = result_frame(KlineRegimeEngine(config), bars, variant)
        aligned = align_with_reference(predicted, reference)
        class_metrics, state_metrics = classification_metrics(aligned)
        stable_metrics = stability_metrics(aligned)
        confidence = confidence_metrics(aligned, confirmation_days)
        aligned["calibrated_confidence"] = confidence.pop("confidence")
        aligned["confirmation_days"] = confirmation_days
        metrics = {
            "variant": variant,
            "confirmation_days": confirmation_days,
            "rows": int(len(aligned)),
            **class_metrics,
            **stable_metrics,
            **{key: value for key, value in confidence.items() if key != "calibrator"},
        }
        metrics["composite_score"] = composite_score(metrics)
        summaries.append(metrics)
        per_state[variant] = state_metrics
        calibration[variant] = confidence["calibrator"]
        daily_frames.append(
            aligned.loc[
                :,
                [
                    "date",
                    "variant",
                    "confirmation_days",
                    "raw_state",
                    "stable_state",
                    "reference_state",
                    "pending_state",
                    "pending_days",
                    "state_changed",
                    "transition_rule",
                    "raw_confidence",
                    "transition_risk",
                    "calibrated_confidence",
                    "correct",
                    "direction_correct",
                ],
            ]
        )
    summary = pd.DataFrame(summaries).sort_values("composite_score", ascending=False)
    candidates = summary.loc[summary["variant"] != "current"].copy()
    recommended = str(candidates.iloc[0]["variant"])
    combined = pd.concat(daily_frames, ignore_index=True)
    summary.to_csv(output_dir / "V2_CONFIRMATION_SUMMARY.csv", index=False)
    combined.to_csv(output_dir / "V2_CONFIRMATION_DAILY_RESULTS.csv", index=False)
    metadata = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "bars_path": str(bars_path),
        "reference_path": str(reference_path),
        "config_path": str(config_path),
        "data_start": str(combined["date"].min()),
        "data_end": str(combined["date"].max()),
        "recommended_variant": recommended,
        "summary": _json_records(summary),
        "per_state": per_state,
        "calibration": calibration,
        "experiment_rule": {
            "uniform_confirmation": [2, 3, 4, 5],
            "immediate_reversal_bypass": False,
            "causal": True,
            "confidence_calibration_train_end": "2024-12-31",
            "confidence_validation_start": "2025-01-01",
        },
    }
    (output_dir / "V2_CONFIRMATION_STUDY.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report = build_report(metadata, summary, per_state, calibration)
    report_path = output_dir / "V2_CONFIRMATION_PERIOD_STUDY.html"
    report_path.write_text(report, encoding="utf-8")
    return {"report": report_path, "recommended": recommended, "summary": summary}


def build_report(
    metadata: dict[str, Any],
    summary: pd.DataFrame,
    per_state: dict[str, list[dict[str, Any]]],
    calibration: dict[str, list[dict[str, float]]],
) -> str:
    candidates = summary.loc[summary["variant"] != "current"].copy()
    recommended = str(metadata["recommended_variant"])
    best = candidates.loc[candidates["variant"] == recommended].iloc[0]
    recommended_days = int(best["confirmation_days"])
    runner_up = candidates.iloc[1]
    current = summary.loc[summary["variant"] == "current"].iloc[0]
    recommendation = _recommendation_text(best, runner_up, current)
    table_rows = "".join(_summary_row(row, recommended) for _, row in summary.iterrows())
    per_state_rows = "".join(
        (
            f"<tr><td><span class='state-dot {item['state'].lower()}'></span>"
            f"{html.escape(STATE_ZH[item['state']])}</td>"
            f"<td>{int(item['support']):,}</td><td>{_pct(item['precision'])}</td>"
            f"<td>{_pct(item['recall'])}</td><td>{_pct(item['f1'])}</td></tr>"
        )
        for item in per_state[recommended]
    )
    score_chart = _bar_chart(
        candidates.sort_values("confirmation_days"),
        "composite_score",
        value_format=lambda value: f"{value:.1f}",
    )
    accuracy_chart = _multi_metric_chart(candidates.sort_values("confirmation_days"))
    calibration_rows = _calibration_rows(calibration[recommended])
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC K线形态 V2 确认期研究</title>
<style>
:root{{--ink:#17212b;--muted:#66727f;--line:#dce2e8;--paper:#fff;--wash:#f4f6f8;--blue:#1769aa;--green:#16794c;--amber:#a66400;--red:#b33a3a}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font:15px/1.62 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;letter-spacing:0}}
header{{background:#17212b;color:#fff;padding:34px 0 30px;border-bottom:5px solid #2f8b63}}.wrap{{width:min(1180px,calc(100% - 40px));margin:auto}}
.eyebrow{{font-size:12px;color:#9fc8b4;text-transform:uppercase;font-weight:700}}h1{{font-size:34px;line-height:1.2;margin:7px 0 9px}}header p{{margin:0;color:#d7dde3}}
main{{padding:24px 0 48px}}section{{background:var(--paper);border:1px solid var(--line);border-radius:6px;padding:24px;margin-bottom:18px}}
h2{{font-size:21px;margin:0 0 14px}}h3{{font-size:16px;margin:20px 0 8px}}p{{margin:8px 0}}.grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}
.metric{{border-left:4px solid var(--blue);background:#f7f9fb;padding:13px 14px;min-height:94px}}.metric strong{{display:block;font-size:24px;line-height:1.2;margin:5px 0}}.metric span{{color:var(--muted);font-size:13px}}
.callout{{border-left:5px solid var(--green);background:#eef8f3;padding:15px 17px;margin:14px 0}}.callout strong{{color:#0b613a}}
.warning{{border-left-color:var(--amber);background:#fff7e8}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:10px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th{{background:#f1f4f6;color:#475460;font-weight:700}}th:first-child,td:first-child{{text-align:left}}tr.best td{{background:#eef8f3;font-weight:700}}
.tag{{display:inline-block;padding:2px 7px;border-radius:3px;background:#e8eef4;color:#31455a;font-size:12px}}.tag.best{{background:#d9f0e4;color:#0b613a}}
.charts{{display:grid;grid-template-columns:1fr 1.25fr;gap:16px}}.chart{{border:1px solid var(--line);padding:12px;background:#fff;overflow:hidden}}.chart svg{{width:100%;height:auto;display:block}}
.formula{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:#1d2833;color:#edf5f1;padding:14px 16px;border-radius:4px;overflow:auto}}
.state-dot{{display:inline-block;width:10px;height:10px;margin-right:7px;border-radius:2px;background:#8895a2}}.unilateral_up{{background:#087f5b}}.choppy_up{{background:#52b788}}.narrow_range{{background:#6c757d}}.wide_range{{background:#e0a800}}.unilateral_down{{background:#c92a2a}}.choppy_down{{background:#f07878}}
.fine{{color:var(--muted);font-size:13px}}ul{{padding-left:20px}}code{{background:#eef1f4;padding:1px 4px;border-radius:3px;overflow-wrap:anywhere;word-break:break-word}}footer{{color:var(--muted);font-size:12px;padding-top:8px}}
@media(max-width:820px){{.grid{{grid-template-columns:1fr 1fr}}.charts{{grid-template-columns:1fr}}.table-scroll{{overflow-x:auto}}h1{{font-size:27px}}}}@media(max-width:520px){{.grid{{grid-template-columns:1fr}}.wrap{{width:min(100% - 24px,1180px)}}section{{padding:17px}}}}
</style></head><body>
<header><div class="wrap"><div class="eyebrow">V2 CAUSAL STATE TRANSITION STUDY · 2026-08</div><h1>BTC K线形态 V2：2/3/4/5 天确认期研究</h1><p>统一切换规则、人工标准标签对照、严格时序置信度验证</p></div></header>
<main class="wrap">
<section><h2>结论先行</h2><div class="grid">
<div class="metric"><span>推荐确认期</span><strong>{recommended_days} 天</strong><span>综合平衡最优</span></div>
<div class="metric"><span>六分类准确率</span><strong>{_pct(best['accuracy'])}</strong><span>对照 V8 人工标签</span></div>
<div class="metric"><span>方向准确率</span><strong>{_pct(best['direction_accuracy'])}</strong><span>上涨 / 震荡 / 下跌</span></div>
<div class="metric"><span>中位切换延迟</span><strong>{best['median_transition_lag']:.1f} 天</strong><span>30 天内匹配的人工边界</span></div>
</div><div class="callout"><strong>建议：</strong>{html.escape(recommendation)}</div>
<p class="fine">这是一项离线研究结论，尚未修改生产 V2。推荐值是在反应速度、分类一致性、短命状态和置信度校准之间取平衡，不等同于单纯追求最高日级准确率。</p></section>

<section><h2>为什么需要重做确认规则</h2><p>当前 V2.3.3 表面上配置为 2 天，但实际是非对称状态机：趋势退出和带结构突破的反向切换可 1 天确认，单边升降级为 2 天，极端快速反转还能绕过确认。这样难以回答“2 天还是 5 天更合理”。</p>
<div class="callout warning"><strong>本实验的公平约束：</strong>普通切换、趋势退出、方向反转、单边升降级、窄幅保护释放全部统一使用同一个 N 天；关闭极端单日快速反转旁路；保留迟滞阈值、窄幅保护和数据质量门控。</div>
<h3>确认期的含义</h3><p>候选形态必须连续出现 N 天才切换。中途候选形态变化，计数从 1 重新开始；候选回到当前形态，则取消待确认。所有处理只看当日及以前数据。</p></section>

<section><h2>候选方案与当前基线</h2><div class="table-scroll"><table><thead><tr><th>方案</th><th>综合分</th><th>准确率</th><th>Macro F1</th><th>方向准确率</th><th>切换数</th><th>≤5天短段</th><th>A-B-A反复</th><th>边界覆盖</th><th>中位延迟</th><th>验证ECE</th></tr></thead><tbody>{table_rows}</tbody></table></div>
<p class="fine">“当前 V2”仅作背景对照，不参与推荐排序。综合分权重：准确率 25%、Macro F1 25%、方向准确率 15%、边界覆盖 10%、切换延迟 10%、切换数量接近人工标准 5%、少反复 5%、置信度校准 5%。</p>
<div class="charts"><div class="chart"><h3>综合得分</h3>{score_chart}</div><div class="chart"><h3>准确性与方向一致性</h3>{accuracy_chart}</div></div></section>

<section><h2>推荐方案的分形态表现</h2><div class="table-scroll"><table><thead><tr><th>形态</th><th>样本天数</th><th>精确率</th><th>召回率</th><th>F1</th></tr></thead><tbody>{per_state_rows}</tbody></table></div>
<p class="fine">精确率回答“算法标成该状态时有多可信”；召回率回答“人工定义为该状态时算法识别出了多少”。Macro F1 对六类等权，避免宽幅震荡等大类掩盖单边状态。</p></section>

<section><h2>置信度怎么给</h2><p>V2 原始置信度描述的是当日原始分类，但待确认阶段发布的仍是旧稳定状态，因此不能直接照搬。本研究先构造“当前发布状态支持度”，再用历史人工标签做单调校准：</p>
<div class="formula">支持度 = 45% × 当前状态证据 + 25% × (1 - 切换风险) + 20% × 确认进度支持 + 10% × 数据质量
置信度 = 2021-2024 同支持度区间的实际正确率（单调校准）
独立验证 = 2025-01-01 至 {html.escape(metadata['data_end'])}</div>
<div class="grid" style="margin-top:14px"><div class="metric"><span>验证集平均置信度</span><strong>{_pct(best['validation_mean_confidence'])}</strong><span>校准后六分类概率</span></div><div class="metric"><span>验证集实际准确率</span><strong>{_pct(best['validation_accuracy'])}</strong><span>两者越接近越好</span></div><div class="metric"><span>ECE 校准误差</span><strong>{_pct(best['validation_ece'])}</strong><span>越低越可靠</span></div><div class="metric"><span>≥50%置信覆盖</span><strong>{_pct(best['high_confidence_coverage'])}</strong><span>覆盖日期比例</span></div></div>
<h3>推荐方案的校准分档</h3><div class="table-scroll"><table><thead><tr><th>支持度上界</th><th>校准后置信度</th><th>校准样本数</th></tr></thead><tbody>{calibration_rows}</tbody></table></div>
<p class="fine">置信度表示“当前六分类标签与人工标准一致的历史概率”，不是未来涨跌概率，也不是交易胜率。人工标签本身带后视信息，因此线上使用时建议同时展示 <code>pending_state</code>、<code>pending_days/N</code> 和 <code>transition_risk</code>。</p></section>

<section><h2>落地建议</h2><ol><li>将推荐确认期作为 V2.4 候选配置，先与现有 V2 并行输出 4 周，不立即覆盖标准表。</li><li>输出字段增加 <code>confirmation_required_days</code>、<code>confirmation_progress</code>、<code>calibrated_confidence</code> 和 <code>confidence_calibration_version</code>。</li><li>状态卡同时显示“当前稳定形态”和“待确认形态 2/3”，避免稳定机制被误解为算法没看到变化。</li><li>每季度使用新增人工审核标签滚动重校准置信度；确认期本身至少半年复审一次，避免随行情频繁调参。</li></ol></section>

<section><h2>数据与限制</h2><ul><li>输入：<code>{html.escape(metadata['bars_path'])}</code>，指标预热从 2020 年开始。</li><li>参照：<code>{html.escape(metadata['reference_path'])}</code>，V8 人工目视标准。</li><li>评分区间：{html.escape(metadata['data_start'])} 至 {html.escape(metadata['data_end'])}，共 {int(best['rows']):,} 天。</li><li>V8 使用完整历史视角，V2 是实时因果算法；边界附近存在天然信息差，所以同时报告延迟与方向准确率。</li><li>本研究只改变状态确认，不重新优化原始分类阈值；如果某一形态召回长期偏低，应另做分类器阈值实验，而不是继续延长确认期。</li></ul></section>
<footer>生成时间：{html.escape(metadata['generated_at'])} · 产物包含汇总 CSV、逐日结果 CSV 与 JSON 元数据，可完整复现表内指标。</footer>
</main></body></html>"""


def _summary_row(row: pd.Series, recommended: str) -> str:
    variant = str(row["variant"])
    label = "当前 V2" if variant == "current" else f"统一 {int(row['confirmation_days'])} 天"
    badge = " <span class='tag'>基线</span>" if variant == "current" else ""
    if variant == recommended:
        badge = " <span class='tag best'>推荐</span>"
    return (
        f"<tr class='{'best' if variant == recommended else ''}'><td>{label}{badge}</td>"
        f"<td>{row['composite_score']:.1f}</td><td>{_pct(row['accuracy'])}</td>"
        f"<td>{_pct(row['macro_f1'])}</td><td>{_pct(row['direction_accuracy'])}</td>"
        f"<td>{int(row['switches'])}</td><td>{int(row['short_segments_5d'])}</td>"
        f"<td>{int(row['whipsaws_5d'])}</td><td>{_pct(row['transition_match_rate'])}</td>"
        f"<td>{row['median_transition_lag']:.1f}天</td><td>{_pct(row['validation_ece'])}</td></tr>"
    )


def _recommendation_text(
    best: pd.Series,
    runner_up: pd.Series,
    current: pd.Series,
) -> str:
    days = int(best["confirmation_days"])
    next_days = int(runner_up["confirmation_days"])
    return (
        f"优先采用统一 {days} 天确认。它在本样本的综合得分为 "
        f"{best['composite_score']:.1f}，高于次优的 {next_days} 天方案 "
        f"{runner_up['composite_score']:.1f}；同时保留了 {_pct(best['transition_match_rate'])} "
        f"的人工边界覆盖率，中位延迟 {best['median_transition_lag']:.1f} 天。"
        f"它将 A-B-A 反复由当前基线的 {int(current['whipsaws_5d'])} 次降到 "
        f"{int(best['whipsaws_5d'])} 次，但六分类准确率也由 {_pct(current['accuracy'])} "
        f"降至 {_pct(best['accuracy'])}，因此应先并行验证并调整原始分类阈值，再替换线上 V2。"
    )


def _bar_chart(frame: pd.DataFrame, column: str, value_format) -> str:
    width, height = 480, 250
    left, top, bottom = 72, 18, 35
    plot_width, plot_height = width - left - 18, height - top - bottom
    maximum = max(float(frame[column].max()), 1.0)
    bar_height = plot_height / max(len(frame), 1) * 0.58
    rows = []
    for index, (_, row) in enumerate(frame.iterrows()):
        y = top + (index + 0.5) * plot_height / len(frame)
        value = float(row[column])
        bar_width = plot_width * value / maximum
        label = f"{int(row['confirmation_days'])}天"
        rows.append(
            f"<text x='{left - 10}' y='{y + 4}' text-anchor='end' font-size='13'>{label}</text>"
            f"<rect x='{left}' y='{y - bar_height/2:.1f}' width='{bar_width:.1f}' "
            f"height='{bar_height:.1f}' fill='#1769aa'/><text x='{left + bar_width + 7:.1f}' "
            f"y='{y + 4}' font-size='12' fill='#344554'>{value_format(value)}</text>"
        )
    return f"<svg viewBox='0 0 {width} {height}' role='img'>{''.join(rows)}</svg>"


def _multi_metric_chart(frame: pd.DataFrame) -> str:
    width, height = 620, 250
    left, right, top, bottom = 54, 20, 20, 42
    plot_height = height - top - bottom
    metrics = [
        ("accuracy", "六分类准确率", "#1769aa"),
        ("macro_f1", "Macro F1", "#a66400"),
        ("direction_accuracy", "方向准确率", "#16794c"),
    ]
    values = frame[[item[0] for item in metrics]].to_numpy(dtype=float)
    minimum = max(0.0, float(values.min()) - 0.05)
    maximum = min(1.0, float(values.max()) + 0.05)
    if maximum <= minimum:
        maximum = minimum + 0.1
    elements = []
    for tick in np.linspace(minimum, maximum, 5):
        y = top + plot_height * (maximum - tick) / (maximum - minimum)
        elements.append(
            f"<line x1='{left}' x2='{width-right}' y1='{y:.1f}' y2='{y:.1f}' stroke='#e3e8ed'/>"
            f"<text x='{left-8}' y='{y+4:.1f}' text-anchor='end' font-size='11'>{tick:.0%}</text>"
        )
    x_values = np.linspace(left, width - right, len(frame))
    for column, _label, color in metrics:
        points = []
        for x, value in zip(x_values, frame[column].astype(float), strict=True):
            y = top + plot_height * (maximum - value) / (maximum - minimum)
            points.append((x, y))
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        elements.append(f"<polyline points='{path}' fill='none' stroke='{color}' stroke-width='3'/>")
        elements.extend(
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4' fill='{color}'/>" for x, y in points
        )
    for x, day in zip(x_values, frame["confirmation_days"], strict=True):
        elements.append(
            f"<text x='{x:.1f}' y='{height-17}' text-anchor='middle' font-size='12'>{int(day)}天</text>"
        )
    legend = "".join(
        f"<span style='margin-right:14px;color:{color}'>● {label}</span>"
        for _, label, color in metrics
    )
    return (
        f"<div style='font-size:12px;margin-bottom:4px'>{legend}</div>"
        f"<svg viewBox='0 0 {width} {height}' role='img'>{''.join(elements)}</svg>"
    )


def _calibration_rows(calibrator: list[dict[str, float]]) -> str:
    return "".join(
        f"<tr><td>≤ {_pct(item['upper'])}</td><td>{_pct(item['confidence'])}</td>"
        f"<td>{int(item['count']):,}</td></tr>"
        for item in calibrator
    )


def _expected_calibration_error(confidence: np.ndarray, correct: np.ndarray) -> float:
    total = len(confidence)
    if total == 0:
        return math.nan
    error = 0.0
    for lower, upper in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:], strict=True):
        mask = (confidence >= lower) & (
            (confidence <= upper) if upper == 1.0 else (confidence < upper)
        )
        if mask.any():
            error += float(mask.mean()) * abs(
                float(np.mean(correct[mask])) - float(np.mean(confidence[mask]))
            )
    return error


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for row in frame.to_dict(orient="records"):
        records.append(
            {
                key: (None if isinstance(value, float) and math.isnan(value) else value)
                for key, value in row.items()
            }
        )
    return records


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _pct(value: float) -> str:
    return "—" if value is None or math.isnan(float(value)) else f"{float(value):.1%}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Study uniform V2 confirmation periods")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_study(
        bars_path=args.bars,
        reference_path=args.reference,
        config_path=args.config,
        output_dir=args.output_dir,
    )
    print(f"report={result['report']}")
    print(f"recommended={result['recommended']}")
    print(result["summary"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
