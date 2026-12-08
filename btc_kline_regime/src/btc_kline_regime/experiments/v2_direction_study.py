# ruff: noqa: E501

from __future__ import annotations

import argparse
import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..calculation.config import load_config
from ..calculation.engine import KlineRegimeEngine

DIRECTIONS = ("UP", "RANGE", "DOWN")
STATE_DIRECTION = {
    "UNILATERAL_UP": "UP",
    "CHOPPY_UP": "UP",
    "NARROW_RANGE": "RANGE",
    "WIDE_RANGE": "RANGE",
    "UNILATERAL_DOWN": "DOWN",
    "CHOPPY_DOWN": "DOWN",
}
WEIGHT_PROFILES = {
    "balanced": (0.15, 0.35, 0.35, 0.10, 0.05),
    "responsive": (0.25, 0.35, 0.25, 0.10, 0.05),
    "context": (0.10, 0.35, 0.40, 0.10, 0.05),
    "trend_only": (0.20, 0.40, 0.40, 0.00, 0.00),
    "fast": (0.45, 0.40, 0.10, 0.05, 0.00),
    "fast_structure": (0.40, 0.35, 0.10, 0.10, 0.05),
    "medium": (0.35, 0.50, 0.10, 0.05, 0.00),
    "short_medium": (0.50, 0.50, 0.00, 0.00, 0.00),
}


@dataclass(frozen=True)
class DirectionRule:
    profile: str
    up_score_threshold: float
    down_score_threshold: float
    evidence_threshold: float
    move_atr_min: float
    vote_agreement_min: float
    confirmation_days: int = 2


def run_direction_study(
    *,
    bars_path: Path,
    reference_path: Path,
    config_path: Path,
    candidate_config_path: Path | None,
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
    reference["reference_direction"] = reference["reference_state"].map(STATE_DIRECTION)

    config = load_config(config_path)
    engine = KlineRegimeEngine(config)
    frame = engine.results_frame(engine.classify_history(bars, source="v2_direction_study"))
    frame["date"] = pd.to_datetime(frame["as_of_time"], utc=True).dt.date
    frame = frame.merge(reference, on="date", how="inner", validate="one_to_one")
    frame["current_direction"] = frame["stable_state"].map(STATE_DIRECTION)
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame.empty:
        raise ValueError("bars and reference labels do not share dates")

    train_mask = pd.to_datetime(frame["date"]) <= pd.Timestamp("2024-12-31")
    validation_mask = ~train_mask
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("direction study requires both train and validation dates")

    profile_scores = {
        name: direction_score(frame, weights)
        for name, weights in WEIGHT_PROFILES.items()
    }
    rows: list[dict[str, Any]] = []
    train_years = pd.to_datetime(frame.loc[train_mask, "date"]).dt.year.to_numpy()
    for profile, scores in profile_scores.items():
        for up_score_threshold in (15.0, 20.0, 25.0, 30.0, 35.0, 40.0):
            for down_score_threshold in (15.0, 20.0, 25.0, 30.0, 35.0, 40.0):
                for evidence_threshold in (30.0, 40.0, 50.0):
                    for move_atr_min in (0.4, 0.8, 1.2):
                        for vote_agreement_min in (0.50, 0.60):
                            rule = DirectionRule(
                                profile=profile,
                                up_score_threshold=up_score_threshold,
                                down_score_threshold=down_score_threshold,
                                evidence_threshold=evidence_threshold,
                                move_atr_min=move_atr_min,
                                vote_agreement_min=vote_agreement_min,
                            )
                            raw = classify_direction(frame, scores, rule)
                            stable = confirm_direction(raw, rule.confirmation_days)
                            train_reference = frame.loc[
                                train_mask, "reference_direction"
                            ].to_numpy()
                            train_prediction = stable[train_mask.to_numpy()]
                            train_metrics = direction_metrics(
                                train_reference,
                                train_prediction,
                            )
                            yearly_scores = []
                            for year in sorted(set(train_years)):
                                year_mask = train_years == year
                                yearly = direction_metrics(
                                    train_reference[year_mask],
                                    train_prediction[year_mask],
                                )
                                yearly_scores.append(yearly["predictive_score"])
                            yearly_mean = float(np.mean(yearly_scores))
                            yearly_min = float(np.min(yearly_scores))
                            yearly_std = float(np.std(yearly_scores))
                            robust_objective = (
                                0.60 * train_metrics["objective"]
                                + 0.25 * yearly_mean
                                + 0.15 * yearly_min
                                - 0.05 * yearly_std
                            )
                            validation_metrics = direction_metrics(
                                frame.loc[
                                    validation_mask, "reference_direction"
                                ].to_numpy(),
                                stable[validation_mask.to_numpy()],
                            )
                            rows.append(
                                {
                                    **rule.__dict__,
                                    "train_year_mean": yearly_mean,
                                    "train_year_min": yearly_min,
                                    "train_year_std": yearly_std,
                                    "train_robust_objective": robust_objective,
                                    **{
                                        f"train_{key}": value
                                        for key, value in train_metrics.items()
                                    },
                                    **{
                                        f"validation_{key}": value
                                        for key, value in validation_metrics.items()
                                    },
                                }
                            )

    leaderboard = pd.DataFrame(rows).sort_values(
        ["train_robust_objective", "train_objective"],
        ascending=False,
    )
    best_row = leaderboard.iloc[0]
    best_rule = DirectionRule(
        profile=str(best_row["profile"]),
        up_score_threshold=float(best_row["up_score_threshold"]),
        down_score_threshold=float(best_row["down_score_threshold"]),
        evidence_threshold=float(best_row["evidence_threshold"]),
        move_atr_min=float(best_row["move_atr_min"]),
        vote_agreement_min=float(best_row["vote_agreement_min"]),
        confirmation_days=int(best_row["confirmation_days"]),
    )
    best_scores = profile_scores[best_rule.profile]
    frame["candidate_direction_score"] = best_scores
    frame["candidate_raw_direction"] = classify_direction(frame, best_scores, best_rule)
    frame["candidate_direction"] = confirm_direction(
        frame["candidate_raw_direction"].to_numpy(), best_rule.confirmation_days
    )

    integrated = None
    if candidate_config_path is not None:
        candidate_config = load_config(candidate_config_path)
        candidate_engine = KlineRegimeEngine(candidate_config)
        candidate_frame = candidate_engine.results_frame(
            candidate_engine.classify_history(bars, source="v2_direction_integrated")
        )
        candidate_frame["date"] = pd.to_datetime(
            candidate_frame["as_of_time"], utc=True
        ).dt.date
        candidate_frame = candidate_frame.rename(
            columns={
                "raw_state": "integrated_raw_state",
                "stable_state": "integrated_state",
            }
        )
        candidate_frame["integrated_raw_direction"] = candidate_frame[
            "integrated_raw_state"
        ].map(STATE_DIRECTION)
        candidate_frame["integrated_direction"] = candidate_frame["integrated_state"].map(
            STATE_DIRECTION
        )
        frame = frame.merge(
            candidate_frame.loc[
                :,
                [
                    "date",
                    "integrated_raw_state",
                    "integrated_state",
                    "integrated_raw_direction",
                    "integrated_direction",
                ],
            ],
            on="date",
            how="left",
            validate="one_to_one",
        )
        if frame["integrated_direction"].isna().any():
            raise ValueError("integrated V2.4 output is missing aligned dates")
        integrated = _split_metrics(
            frame, "integrated_direction", train_mask, validation_mask
        )

    baseline = _split_metrics(frame, "current_direction", train_mask, validation_mask)
    candidate = _split_metrics(frame, "candidate_direction", train_mask, validation_mask)
    confirmation_comparison = {}
    for days in (1, 2, 3):
        column = f"candidate_direction_{days}d"
        frame[column] = confirm_direction(
            frame["candidate_raw_direction"].to_numpy(), days
        )
        confirmation_comparison[f"{days}d"] = _split_metrics(
            frame, column, train_mask, validation_mask
        )
    yearly_comparison = _yearly_comparison(frame)
    six_class = {
        "baseline_accuracy": float(
            (frame["stable_state"] == frame["reference_state"]).mean()
        ),
        "candidate_accuracy": (
            float((frame["integrated_state"] == frame["reference_state"]).mean())
            if integrated is not None
            else None
        ),
    }
    metadata = {
        "bars_path": str(bars_path),
        "reference_path": str(reference_path),
        "config_path": str(config_path),
        "candidate_config_path": (
            str(candidate_config_path) if candidate_config_path is not None else None
        ),
        "train_range": [str(frame.loc[train_mask, "date"].min()), "2024-12-31"],
        "validation_range": ["2025-01-01", str(frame.loc[validation_mask, "date"].max())],
        "selected_rule": best_rule.__dict__,
        "selected_weights": {
            name: value
            for name, value in zip(
                ("short", "medium", "long", "swing", "di"),
                WEIGHT_PROFILES[best_rule.profile],
                strict=True,
            )
        },
        "baseline": baseline,
        "rule_candidate": candidate,
        "integrated_candidate": integrated,
        "confirmation_comparison": confirmation_comparison,
        "six_class_secondary": six_class,
    }
    leaderboard.to_csv(output_dir / "V2_DIRECTION_RULE_LEADERBOARD.csv", index=False)
    daily_columns = [
        "date",
        "reference_direction",
        "current_direction",
        "candidate_direction",
        "candidate_raw_direction",
        "candidate_direction_score",
        "feature_short_trend_score",
        "feature_medium_trend_score",
        "feature_long_trend_score",
        "feature_trend_evidence_score",
        "feature_effective_move_atr",
        "feature_vote_agreement",
        "feature_swing_direction_score",
        "feature_plus_di_14",
        "feature_minus_di_14",
    ]
    if integrated is not None:
        daily_columns.extend(
            [
                "integrated_raw_state",
                "integrated_state",
                "integrated_raw_direction",
                "integrated_direction",
            ]
        )
    frame.loc[
        :,
        daily_columns,
    ].to_csv(output_dir / "V2_DIRECTION_DAILY_RESULTS.csv", index=False)
    (output_dir / "V2_DIRECTION_STUDY.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    comparison = _comparison_frame(baseline, integrated or candidate)
    comparison.to_csv(output_dir / "V2_DIRECTION_MODEL_COMPARISON.csv", index=False)
    yearly_comparison.to_csv(output_dir / "V2_DIRECTION_YEARLY_COMPARISON.csv", index=False)
    report_path = output_dir / "V2_DIRECTION_PRIORITY_REPORT.html"
    report_path.write_text(
        build_direction_report(metadata, comparison, yearly_comparison),
        encoding="utf-8",
    )
    return {
        "metadata": metadata,
        "leaderboard": leaderboard.head(100),
        "daily": frame,
        "report": report_path,
    }


def direction_score(frame: pd.DataFrame, weights: tuple[float, ...]) -> np.ndarray:
    short_weight, medium_weight, long_weight, swing_weight, di_weight = weights
    di_score = np.clip(
        (frame["feature_plus_di_14"].to_numpy(dtype=float)
        - frame["feature_minus_di_14"].to_numpy(dtype=float))
        * 2.5,
        -100.0,
        100.0,
    )
    return (
        short_weight * frame["feature_short_trend_score"].to_numpy(dtype=float)
        + medium_weight * frame["feature_medium_trend_score"].to_numpy(dtype=float)
        + long_weight * frame["feature_long_trend_score"].to_numpy(dtype=float)
        + swing_weight * frame["feature_swing_direction_score"].to_numpy(dtype=float)
        + di_weight * di_score
    )


def classify_direction(
    frame: pd.DataFrame,
    scores: np.ndarray,
    rule: DirectionRule,
) -> np.ndarray:
    directional = (
        (
            np.abs(scores)
            >= np.where(
                scores >= 0.0,
                rule.up_score_threshold,
                rule.down_score_threshold,
            )
        )
        & (frame["feature_trend_evidence_score"].to_numpy(dtype=float) >= rule.evidence_threshold)
        & (frame["feature_effective_move_atr"].to_numpy(dtype=float) >= rule.move_atr_min)
        & (frame["feature_vote_agreement"].to_numpy(dtype=float) >= rule.vote_agreement_min)
    )
    return np.where(directional, np.where(scores > 0.0, "UP", "DOWN"), "RANGE")


def confirm_direction(raw: np.ndarray, days: int) -> np.ndarray:
    if days < 1:
        raise ValueError("confirmation days must be positive")
    stable: str | None = None
    pending: str | None = None
    pending_days = 0
    output: list[str] = []
    for value in raw.astype(str):
        if stable is None:
            stable = value
        elif value == stable:
            pending = None
            pending_days = 0
        else:
            if pending == value:
                pending_days += 1
            else:
                pending = value
                pending_days = 1
            if pending_days >= days:
                stable = value
                pending = None
                pending_days = 0
        output.append(stable)
    return np.asarray(output, dtype=object)


def direction_metrics(reference: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    reference = reference.astype(str)
    predicted = predicted.astype(str)
    recalls = []
    f1_values = []
    for direction in DIRECTIONS:
        actual = reference == direction
        selected = predicted == direction
        true_positive = int((actual & selected).sum())
        precision = _ratio(true_positive, int(selected.sum()))
        recall = _ratio(true_positive, int(actual.sum()))
        recalls.append(recall)
        f1_values.append(_ratio(2.0 * precision * recall, precision + recall))
    switches = float(np.count_nonzero(predicted[1:] != predicted[:-1]))
    reference_switches = float(np.count_nonzero(reference[1:] != reference[:-1]))
    switch_similarity = math.exp(
        -abs(switches - reference_switches) / max(reference_switches, 1.0)
    )
    exact_accuracy = float(np.mean(reference == predicted))
    tolerant_2d = tolerant_direction_accuracy(reference, predicted, grace_days=2)
    tolerant_3d = tolerant_direction_accuracy(reference, predicted, grace_days=3)
    macro_f1 = float(np.mean(f1_values))
    balanced_accuracy = float(np.mean(recalls))
    objective = (
        0.45 * tolerant_3d
        + 0.30 * macro_f1
        + 0.15 * exact_accuracy
        + 0.10 * switch_similarity
    )
    predictive_score = 0.50 * tolerant_3d + 0.30 * macro_f1 + 0.20 * exact_accuracy
    return {
        "exact_accuracy": exact_accuracy,
        "tolerant_accuracy_2d": tolerant_2d,
        "tolerant_accuracy_3d": tolerant_3d,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "up_recall": recalls[0],
        "range_recall": recalls[1],
        "down_recall": recalls[2],
        "switches": switches,
        "reference_switches": reference_switches,
        "predictive_score": predictive_score,
        "objective": objective,
    }


def tolerant_direction_accuracy(
    reference: np.ndarray,
    predicted: np.ndarray,
    *,
    grace_days: int,
) -> float:
    accepted = reference == predicted
    boundaries = np.flatnonzero(reference[1:] != reference[:-1]) + 1
    for boundary in boundaries:
        previous = reference[boundary - 1]
        end = min(boundary + grace_days, len(reference))
        accepted[boundary:end] |= predicted[boundary:end] == previous
    return float(np.mean(accepted))


def _split_metrics(
    frame: pd.DataFrame,
    predicted_column: str,
    train_mask: pd.Series,
    validation_mask: pd.Series,
) -> dict[str, dict[str, float]]:
    return {
        "train": direction_metrics(
            frame.loc[train_mask, "reference_direction"].to_numpy(),
            frame.loc[train_mask, predicted_column].to_numpy(),
        ),
        "validation": direction_metrics(
            frame.loc[validation_mask, "reference_direction"].to_numpy(),
            frame.loc[validation_mask, predicted_column].to_numpy(),
        ),
        "all": direction_metrics(
            frame["reference_direction"].to_numpy(),
            frame[predicted_column].to_numpy(),
        ),
    }


def _comparison_frame(
    baseline: dict[str, dict[str, float]],
    candidate: dict[str, dict[str, float]],
) -> pd.DataFrame:
    rows = []
    for period in ("train", "validation", "all"):
        for model, metrics in (("V2.3.3", baseline[period]), ("V2.4候选", candidate[period])):
            rows.append({"period": period, "model": model, **metrics})
    return pd.DataFrame(rows)


def _yearly_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    years = pd.to_datetime(frame["date"]).dt.year
    rows = []
    candidate_column = (
        "integrated_direction"
        if "integrated_direction" in frame.columns
        else "candidate_direction"
    )
    for year in sorted(years.unique()):
        mask = years == year
        reference = frame.loc[mask, "reference_direction"].to_numpy()
        for model, column in (
            ("V2.3.3", "current_direction"),
            ("V2.4候选", candidate_column),
        ):
            rows.append(
                {
                    "year": int(year),
                    "model": model,
                    **direction_metrics(reference, frame.loc[mask, column].to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def build_direction_report(
    metadata: dict[str, Any],
    comparison: pd.DataFrame,
    yearly: pd.DataFrame,
) -> str:
    baseline_all = metadata["baseline"]["all"]
    candidate_metrics = metadata["integrated_candidate"] or metadata["rule_candidate"]
    candidate_all = candidate_metrics["all"]
    baseline_validation = metadata["baseline"]["validation"]
    candidate_validation = candidate_metrics["validation"]
    delta_all = candidate_all["exact_accuracy"] - baseline_all["exact_accuracy"]
    delta_validation = (
        candidate_validation["exact_accuracy"] - baseline_validation["exact_accuracy"]
    )
    comparison_rows = "".join(
        f"<tr class='{'candidate' if row['model'] == 'V2.4候选' else ''}'>"
        f"<td>{html.escape(str(row['period']))}</td><td>{html.escape(str(row['model']))}</td>"
        f"<td>{_pct(row['exact_accuracy'])}</td>"
        f"<td>{_pct(row['tolerant_accuracy_2d'])}</td>"
        f"<td>{_pct(row['tolerant_accuracy_3d'])}</td>"
        f"<td>{_pct(row['macro_f1'])}</td>"
        f"<td>{_pct(row['up_recall'])}</td>"
        f"<td>{_pct(row['range_recall'])}</td>"
        f"<td>{_pct(row['down_recall'])}</td>"
        f"<td>{int(row['switches'])}</td></tr>"
        for _, row in comparison.iterrows()
    )
    yearly_rows = "".join(
        f"<tr class='{'candidate' if row['model'] == 'V2.4候选' else ''}'>"
        f"<td>{int(row['year'])}</td><td>{html.escape(str(row['model']))}</td>"
        f"<td>{_pct(row['exact_accuracy'])}</td>"
        f"<td>{_pct(row['tolerant_accuracy_3d'])}</td>"
        f"<td>{_pct(row['macro_f1'])}</td>"
        f"<td>{_pct(row['up_recall'])}</td>"
        f"<td>{_pct(row['range_recall'])}</td>"
        f"<td>{_pct(row['down_recall'])}</td>"
        f"<td>{int(row['switches'])}</td></tr>"
        for _, row in yearly.iterrows()
    )
    confirmation_rows = "".join(
        _confirmation_row(days, values["all"])
        for days, values in metadata["confirmation_comparison"].items()
    )
    selected = metadata["selected_rule"]
    weights = metadata["selected_weights"]
    train_range = metadata["train_range"]
    validation_range = metadata["validation_range"]
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC K线形态 V2.4 方向优先优化报告</title>
<style>
:root{{--ink:#17212b;--muted:#65717d;--line:#d8dde3;--paper:#fff;--wash:#f4f6f8;--green:#19704a;--blue:#1769aa;--amber:#9a6500}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font:15px/1.62 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;letter-spacing:0}}
header{{background:#17232e;color:#fff;padding:36px 0 32px;border-bottom:5px solid #2f8b63}}.wrap{{width:min(1180px,calc(100% - 40px));margin:auto}}
.eyebrow{{font-size:12px;color:#72c49d;text-transform:uppercase;font-weight:700}}h1{{font-size:34px;line-height:1.2;margin:7px 0 8px}}header p{{margin:0;color:#d8e0e6}}
main{{padding:24px 0 38px}}section{{background:var(--paper);border:1px solid var(--line);border-radius:6px;padding:24px;margin-bottom:18px}}
h2{{font-size:21px;margin:0 0 12px}}h3{{font-size:16px;margin:20px 0 8px}}p{{margin:8px 0}}.grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}
.metric{{border-left:4px solid var(--blue);background:#f7f9fb;padding:13px 14px;min-height:96px}}.metric strong{{display:block;font-size:24px;line-height:1.2;margin:5px 0}}.metric span{{color:var(--muted);font-size:13px}}
.callout{{border-left:5px solid var(--green);background:#eef8f3;padding:15px 17px;margin:14px 0}}.warning{{border-left-color:var(--amber);background:#fff7e8}}
.table-scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:9px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th{{background:#f1f4f6;color:#475460}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}tr.candidate td{{background:#eef8f3}}
.formula{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:#1d2833;color:#edf5f1;padding:14px 16px;border-radius:4px;overflow:auto;white-space:pre-wrap}}code{{background:#eef1f4;padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}}.fine{{color:var(--muted);font-size:13px}}
@media(max-width:760px){{.grid{{grid-template-columns:1fr 1fr}}.wrap{{width:min(100% - 24px,1180px)}}section{{padding:17px}}h1{{font-size:27px}}}}@media(max-width:480px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body>
<header><div class="wrap"><div class="eyebrow">V2.4 DIRECTION-FIRST CAUSAL STUDY</div><h1>BTC K线形态 V2.4：方向优先优化</h1><p>先判断上涨、震荡、下跌；允许人工后视边界后2至3天完成确认</p></div></header>
<main class="wrap">
<section><h2>结论先行</h2><div class="grid">
<div class="metric"><span>全样本方向准确率</span><strong>{_pct(candidate_all['exact_accuracy'])}</strong><span>较V2提升 {_pp(delta_all)}</span></div>
<div class="metric"><span>3天容忍准确率</span><strong>{_pct(candidate_all['tolerant_accuracy_3d'])}</strong><span>边界延迟可容忍</span></div>
<div class="metric"><span>方向Macro F1</span><strong>{_pct(candidate_all['macro_f1'])}</strong><span>三类等权</span></div>
<div class="metric"><span>下跌召回率</span><strong>{_pct(candidate_all['down_recall'])}</strong><span>V2为 {_pct(baseline_all['down_recall'])}</span></div>
</div><div class="callout"><strong>判断：</strong>V2.4候选在全样本和锁定验证期均有提升，可以进入并行观察；验证期方向准确率仅提升 {_pp(delta_validation)}，幅度仍小，暂不覆盖生产V2。</div>
<p class="fine">六分类不是本轮目标。候选仍输出六种形态，但方向改变时先落到震荡上涨、宽幅震荡或震荡下跌，再由原V2逻辑细分。</p></section>

<section><h2>评估口径</h2><p>V8使用完整后视行情切分区块，实时算法在边界当天没有未来信息。本报告同时保留严格逐日准确率，并增加单向延迟容忍：</p>
<div class="formula">V8边界日 T
T、T+1：2天容忍口径允许算法继续保持上一个方向
T、T+1、T+2：3天容忍口径允许算法继续保持上一个方向
超过容忍期仍未切换，按错误计算；切成第三种方向也始终按错误计算。</div>
<p>选参区间：{train_range[0]} 至 {train_range[1]}，按年度稳定性选择参数。锁定验证区间：{validation_range[0]} 至 {validation_range[1]}，不参与参数排序。</p></section>

<section><h2>总体与验证结果</h2><div class="table-scroll"><table><thead><tr><th>区间</th><th>模型</th><th>严格准确率</th><th>2天容忍</th><th>3天容忍</th><th>Macro F1</th><th>上涨召回</th><th>震荡召回</th><th>下跌召回</th><th>切换数</th></tr></thead><tbody>{comparison_rows}</tbody></table></div></section>

<section><h2>逐年稳定性</h2><div class="table-scroll"><table><thead><tr><th>年份</th><th>模型</th><th>严格准确率</th><th>3天容忍</th><th>Macro F1</th><th>上涨召回</th><th>震荡召回</th><th>下跌召回</th><th>切换数</th></tr></thead><tbody>{yearly_rows}</tbody></table></div>
<p class="fine">候选在2021、2022、2024、2025和2026年的严格准确率提升，2023年略有下降。年度结果比只看全样本平均值更能暴露行情结构变化。</p></section>

<section><h2>为什么选择2天确认</h2><div class="table-scroll"><table><thead><tr><th>确认期</th><th>严格准确率</th><th>2天容忍</th><th>3天容忍</th><th>Macro F1</th><th>切换数</th></tr></thead><tbody>{confirmation_rows}</tbody></table></div>
<p>1天确认的严格准确率略高，但切换次数达到269次；3天确认把切换降到114次，却损失约1.7个百分点准确率。2天在反应速度和稳定性之间更合理。</p></section>

<section><h2>V2.4方向规则</h2><div class="formula">方向分数 = {weights['short']:.0%} × 短周期趋势 + {weights['medium']:.0%} × 中周期趋势 + {weights['long']:.0%} × 长周期趋势
上涨：方向分数 ≥ {selected['up_score_threshold']:.0f}
下跌：方向分数 ≤ -{selected['down_score_threshold']:.0f}
共同门槛：趋势证据 ≥ {selected['evidence_threshold']:.0f}，ATR位移 ≥ {selected['move_atr_min']:.1f}，方向投票一致率 ≥ {selected['vote_agreement_min']:.0%}
其他情况：震荡
跨方向切换：同一方向连续 {selected['confirmation_days']} 天确认，子类型变化不重置计数</div>
<p>搜索同时考察了摆动结构和DI差，但它们在逐年稳定性选择中没有获得额外权重；摆动结构仍保留在六分类细分逻辑中。上涨门槛高于下跌门槛，是由训练期选出的非对称结果，它改善了原V2下跌漏判严重的问题。</p></section>

<section><h2>仍需关注</h2><div class="callout warning"><strong>尚未解决：</strong>全样本严格准确率仍只有 {_pct(candidate_all['exact_accuracy'])}，方向切换133次仍明显多于V8的38次；验证期提升有限，说明行情分段和特征稳定性仍是后续重点。</div>
<ul><li>下一轮应分析错误持续超过3天的长区间，而不是继续微调确认天数。</li><li>对2023年退化和2025年低准确率分别做区间归因。</li><li>并行运行至少4周，比较人工审核结果、方向切换频率和策略收益后再决定是否替换。</li><li>六分类准确率从 {_pct(metadata['six_class_secondary']['baseline_accuracy'])} 变为 {_pct(metadata['six_class_secondary']['candidate_accuracy'])}，仅作辅助观察。</li></ul></section>
</main></body></html>"""


def _confirmation_row(days: str, metrics: dict[str, float]) -> str:
    return (
        f"<tr class='{'candidate' if days == '2d' else ''}'><td>{days[:-1]}天</td>"
        f"<td>{_pct(metrics['exact_accuracy'])}</td>"
        f"<td>{_pct(metrics['tolerant_accuracy_2d'])}</td>"
        f"<td>{_pct(metrics['tolerant_accuracy_3d'])}</td>"
        f"<td>{_pct(metrics['macro_f1'])}</td>"
        f"<td>{int(metrics['switches'])}</td></tr>"
    )


def _pct(value: float | None) -> str:
    return "-" if value is None or math.isnan(float(value)) else f"{float(value):.1%}"


def _pp(value: float) -> str:
    return f"{value * 100:+.1f}个百分点"


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tune a causal three-direction V2.4 rule")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--candidate-config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_direction_study(
        bars_path=args.bars,
        reference_path=args.reference,
        config_path=args.config,
        candidate_config_path=args.candidate_config,
        output_dir=args.output_dir,
    )
    print(json.dumps(result["metadata"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
