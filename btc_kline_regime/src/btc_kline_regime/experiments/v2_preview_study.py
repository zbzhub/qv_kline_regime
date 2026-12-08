# ruff: noqa: E501

from __future__ import annotations

import argparse
import html
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..calculation.config import ModelSettings, PreviewSettings, load_config
from ..calculation.engine import KlineRegimeEngine
from ..calculation.indicators import compute_feature_frame
from ..calculation.preview import PreviewKlineRegimeEngine, build_preview_feature_frame
from ..calculation.validation import prepare_daily_bars
from .v2_direction_study import STATE_DIRECTION, confirm_direction, direction_metrics


@dataclass(frozen=True)
class PreviewRule:
    preview_weight: float
    preview_scale_atr: float
    evidence_multiplier: float
    up_score_threshold: float
    down_score_threshold: float
    evidence_threshold: float
    move_atr_min: float
    vote_agreement_min: float
    confirmation_days: int
    fast_confirmation_score: float
    fast_confirmation_move_atr: float


def run_preview_study(
    *,
    bars_path: Path,
    hourly_path: Path,
    reference_path: Path,
    base_config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    bars = pd.read_csv(bars_path, float_precision="round_trip")
    hourly = pd.read_csv(hourly_path, float_precision="round_trip")
    reference_raw = pd.read_csv(reference_path)
    reference = pd.DataFrame(
        {
            "date": pd.to_datetime(reference_raw["as_of_time"], utc=True).dt.date,
            "reference_state": reference_raw["stable_state"].astype(str),
        }
    )
    reference["reference_direction"] = reference["reference_state"].map(STATE_DIRECTION)

    base_config = load_config(base_config_path)
    base_engine = KlineRegimeEngine(base_config)
    base = base_engine.results_frame(
        base_engine.classify_history(bars, source="v2_preview_study_base")
    )
    base["date"] = pd.to_datetime(base["as_of_time"], utc=True).dt.date
    base["base_direction"] = base["stable_state"].map(STATE_DIRECTION)

    prepared = prepare_daily_bars(bars, base_config)
    feature_frame = compute_feature_frame(prepared, base_config)
    preview = build_preview_feature_frame(prepared, feature_frame, hourly, base_config)
    preview["date"] = pd.to_datetime(preview["timestamp"], utc=True).dt.date
    preview_columns = [
        "date",
        "preview_return",
        "preview_move_atr",
        "preview_range_atr",
        "preview_body_atr",
        "preview_excursion_balance_atr",
        "preview_break_above",
        "preview_break_below",
    ]
    frame = base.merge(preview[preview_columns], on="date", how="inner", validate="one_to_one")
    frame = frame.merge(reference, on="date", how="inner", validate="one_to_one")
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame.empty:
        raise ValueError("daily bars, hourly preview and reference labels do not share dates")
    train_mask = pd.to_datetime(frame["date"]) <= pd.Timestamp("2024-12-31")
    validation_mask = ~train_mask
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("preview study requires train and locked validation dates")

    base_score = (
        0.20 * frame["feature_short_trend_score"].to_numpy(dtype=float)
        + 0.40 * frame["feature_medium_trend_score"].to_numpy(dtype=float)
        + 0.40 * frame["feature_long_trend_score"].to_numpy(dtype=float)
    )
    train_reference = frame.loc[train_mask, "reference_direction"].to_numpy()
    train_years = pd.to_datetime(frame.loc[train_mask, "date"]).dt.year.to_numpy()
    preview_scores = {
        scale: _preview_score(frame, scale) for scale in (0.50, 0.75, 1.00, 1.50)
    }
    rows: list[dict[str, Any]] = []
    for preview_scale, preview_score in preview_scores.items():
        for preview_weight in (0.10, 0.20, 0.30, 0.40):
            combined_score = (
                (1.0 - preview_weight) * base_score + preview_weight * preview_score
            )
            for evidence_multiplier in (0.50, 0.80, 1.00):
                effective_evidence = np.maximum(
                    frame["feature_trend_evidence_score"].to_numpy(dtype=float),
                    np.abs(preview_score) * evidence_multiplier,
                )
                effective_move = np.maximum(
                    frame["feature_effective_move_atr"].to_numpy(dtype=float),
                    np.abs(frame["preview_move_atr"].to_numpy(dtype=float)),
                )
                effective_vote = np.maximum(
                    frame["feature_vote_agreement"].to_numpy(dtype=float),
                    0.5 + 0.5 * np.abs(preview_score) / 100.0,
                )
                for up_threshold in (30.0, 35.0, 40.0, 45.0):
                    for down_threshold in (15.0, 20.0, 25.0, 30.0):
                        threshold = np.where(
                            combined_score >= 0.0, up_threshold, down_threshold
                        )
                        for evidence_threshold in (30.0, 40.0):
                            for move_atr_min in (0.20, 0.40):
                                for vote_min in (0.50, 0.60):
                                    directional = (
                                        (np.abs(combined_score) >= threshold)
                                        & (effective_evidence >= evidence_threshold)
                                        & (effective_move >= move_atr_min)
                                        & (effective_vote >= vote_min)
                                    )
                                    raw = np.where(
                                        directional,
                                        np.where(combined_score > 0.0, "UP", "DOWN"),
                                        "RANGE",
                                    )
                                    for fast_confirmation_score in (50.0, 70.0, 101.0):
                                        stable = confirm_direction_with_preview(
                                            raw,
                                            preview_score,
                                            frame["preview_move_atr"].to_numpy(dtype=float),
                                            confirmation_days=2,
                                            fast_confirmation_score=fast_confirmation_score,
                                            fast_confirmation_move_atr=0.40,
                                        )
                                        prediction = stable[train_mask.to_numpy()]
                                        metrics = direction_metrics(train_reference, prediction)
                                        yearly_scores = []
                                        for year in sorted(set(train_years)):
                                            year_mask = train_years == year
                                            yearly_scores.append(
                                                direction_metrics(
                                                    train_reference[year_mask],
                                                    prediction[year_mask],
                                                )["predictive_score"]
                                            )
                                        yearly_mean = float(np.mean(yearly_scores))
                                        yearly_min = float(np.min(yearly_scores))
                                        yearly_std = float(np.std(yearly_scores))
                                        robust_objective = (
                                            0.60 * metrics["objective"]
                                            + 0.25 * yearly_mean
                                            + 0.15 * yearly_min
                                            - 0.05 * yearly_std
                                        )
                                        rule = PreviewRule(
                                            preview_weight,
                                            preview_scale,
                                            evidence_multiplier,
                                            up_threshold,
                                            down_threshold,
                                            evidence_threshold,
                                            move_atr_min,
                                            vote_min,
                                            2,
                                            fast_confirmation_score,
                                            0.40,
                                        )
                                        rows.append(
                                            {
                                                **rule.__dict__,
                                                "train_year_mean": yearly_mean,
                                                "train_year_min": yearly_min,
                                                "train_year_std": yearly_std,
                                                "train_robust_objective": robust_objective,
                                                **{f"train_{key}": value for key, value in metrics.items()},
                                            }
                                        )

    leaderboard = pd.DataFrame(rows).sort_values(
        ["train_robust_objective", "train_objective"], ascending=False
    )
    best = leaderboard.iloc[0]
    selected = PreviewRule(
        preview_weight=float(best["preview_weight"]),
        preview_scale_atr=float(best["preview_scale_atr"]),
        evidence_multiplier=float(best["evidence_multiplier"]),
        up_score_threshold=float(best["up_score_threshold"]),
        down_score_threshold=float(best["down_score_threshold"]),
        evidence_threshold=float(best["evidence_threshold"]),
        move_atr_min=float(best["move_atr_min"]),
        vote_agreement_min=float(best["vote_agreement_min"]),
        confirmation_days=int(best["confirmation_days"]),
        fast_confirmation_score=float(best["fast_confirmation_score"]),
        fast_confirmation_move_atr=float(best["fast_confirmation_move_atr"]),
    )
    frame["preview_direction_score"] = preview_scores[selected.preview_scale_atr]
    frame["candidate_direction_score"] = (
        (1.0 - selected.preview_weight) * base_score
        + selected.preview_weight * frame["preview_direction_score"].to_numpy(dtype=float)
    )
    frame["candidate_raw_direction"] = _classify_with_rule(frame, selected)
    frame["candidate_direction"] = confirm_direction_with_preview(
        frame["candidate_raw_direction"].to_numpy(),
        frame["preview_direction_score"].to_numpy(dtype=float),
        frame["preview_move_atr"].to_numpy(dtype=float),
        confirmation_days=selected.confirmation_days,
        fast_confirmation_score=selected.fast_confirmation_score,
        fast_confirmation_move_atr=selected.fast_confirmation_move_atr,
    )

    candidate_config = replace(
        base_config,
        model=ModelSettings(
            name=base_config.model.name,
            version="v2.5.0-preview11h-candidate",
            algorithm="v2",
        ),
        direction_priority=replace(
            base_config.direction_priority,
            up_score_threshold=selected.up_score_threshold,
            down_score_threshold=selected.down_score_threshold,
            evidence_threshold=selected.evidence_threshold,
            move_atr_min=selected.move_atr_min,
            vote_agreement_min=selected.vote_agreement_min,
            confirmation_days=selected.confirmation_days,
        ),
        preview=PreviewSettings(
            enabled=True,
            required_hours=11,
            direction_weight=selected.preview_weight,
            score_scale_atr=selected.preview_scale_atr,
            evidence_multiplier=selected.evidence_multiplier,
            fast_confirmation_score=selected.fast_confirmation_score,
            fast_confirmation_move_atr=selected.fast_confirmation_move_atr,
        ),
    )
    integrated_engine = PreviewKlineRegimeEngine(candidate_config)
    integrated = integrated_engine.results_frame(
        integrated_engine.classify_history(bars, hourly, source="v2_preview11h_integrated")
    )
    integrated["date"] = pd.to_datetime(integrated["as_of_time"], utc=True).dt.date
    integrated["integrated_direction"] = integrated["stable_state"].map(STATE_DIRECTION)
    integrated = integrated.rename(
        columns={"raw_state": "integrated_raw_state", "stable_state": "integrated_state"}
    )
    frame = frame.merge(
        integrated[["date", "integrated_raw_state", "integrated_state", "integrated_direction"]],
        on="date",
        how="left",
        validate="one_to_one",
    )
    if frame["integrated_direction"].isna().any():
        raise ValueError("integrated preview output is missing aligned dates")

    baseline_metrics = _split_metrics(frame, "base_direction", train_mask, validation_mask)
    candidate_metrics = _split_metrics(frame, "integrated_direction", train_mask, validation_mask)
    confirmation_metrics = {}
    for days in (1, 2, 3):
        column = f"candidate_{days}d"
        frame[column] = confirm_direction(frame["candidate_raw_direction"].to_numpy(), days)
        confirmation_metrics[f"{days}d"] = _split_metrics(
            frame, column, train_mask, validation_mask
        )
    frame["candidate_2d_preview"] = frame["candidate_direction"]
    confirmation_metrics["2d_preview"] = _split_metrics(
        frame, "candidate_2d_preview", train_mask, validation_mask
    )
    yearly = _yearly(frame)
    metadata = {
        "decision_time": "19:00 Asia/Shanghai",
        "target_day": "previous UTC daily candle T",
        "preview_window": "T+1 00:00:00 through 10:59:59 UTC (11 closed hourly bars)",
        "train_range": [str(frame.loc[train_mask, "date"].min()), "2024-12-31"],
        "validation_range": ["2025-01-01", str(frame.loc[validation_mask, "date"].max())],
        "selected_rule": selected.__dict__,
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "confirmation_comparison": confirmation_metrics,
        "six_class_accuracy": float((frame["integrated_state"] == frame["reference_state"]).mean()),
    }
    leaderboard.head(500).to_csv(output_dir / "V2_PREVIEW11H_RULE_LEADERBOARD.csv", index=False)
    frame.to_csv(output_dir / "V2_PREVIEW11H_DAILY_RESULTS.csv", index=False)
    comparison = _comparison_frame(baseline_metrics, candidate_metrics)
    comparison.to_csv(output_dir / "V2_PREVIEW11H_MODEL_COMPARISON.csv", index=False)
    yearly.to_csv(output_dir / "V2_PREVIEW11H_YEARLY_COMPARISON.csv", index=False)
    (output_dir / "V2_PREVIEW11H_STUDY.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    report = output_dir / "V2_PREVIEW11H_REPORT.html"
    report.write_text(_build_report(metadata, comparison, yearly), encoding="utf-8")
    return {"metadata": metadata, "report": report, "selected_config": candidate_config}


def _preview_score(frame: pd.DataFrame, scale: float) -> np.ndarray:
    breakout = np.where(
        frame["preview_break_above"].to_numpy(dtype=bool),
        100.0,
        np.where(frame["preview_break_below"].to_numpy(dtype=bool), -100.0, 0.0),
    )
    return np.clip(
        0.50 * np.tanh(frame["preview_move_atr"].to_numpy(dtype=float) / scale) * 100.0
        + 0.15 * np.tanh(frame["preview_body_atr"].to_numpy(dtype=float) / scale) * 100.0
        + 0.20 * np.tanh(frame["preview_excursion_balance_atr"].to_numpy(dtype=float) / scale) * 100.0
        + 0.15 * breakout,
        -100.0,
        100.0,
    )


def _classify_with_rule(frame: pd.DataFrame, rule: PreviewRule) -> np.ndarray:
    score = frame["candidate_direction_score"].to_numpy(dtype=float)
    preview = frame["preview_direction_score"].to_numpy(dtype=float)
    threshold = np.where(score >= 0.0, rule.up_score_threshold, rule.down_score_threshold)
    evidence = np.maximum(
        frame["feature_trend_evidence_score"].to_numpy(dtype=float),
        np.abs(preview) * rule.evidence_multiplier,
    )
    move = np.maximum(
        frame["feature_effective_move_atr"].to_numpy(dtype=float),
        np.abs(frame["preview_move_atr"].to_numpy(dtype=float)),
    )
    vote = np.maximum(
        frame["feature_vote_agreement"].to_numpy(dtype=float),
        0.5 + 0.5 * np.abs(preview) / 100.0,
    )
    directional = (
        (np.abs(score) >= threshold)
        & (evidence >= rule.evidence_threshold)
        & (move >= rule.move_atr_min)
        & (vote >= rule.vote_agreement_min)
    )
    return np.where(directional, np.where(score > 0.0, "UP", "DOWN"), "RANGE")


def confirm_direction_with_preview(
    raw: np.ndarray,
    preview_score: np.ndarray,
    preview_move_atr: np.ndarray,
    *,
    confirmation_days: int,
    fast_confirmation_score: float,
    fast_confirmation_move_atr: float,
) -> np.ndarray:
    stable = None
    pending = None
    pending_days = 0
    output = []
    for value, score, move in zip(raw.astype(str), preview_score, preview_move_atr, strict=True):
        if stable is None:
            stable = value
        elif value == stable:
            pending = None
            pending_days = 0
        else:
            required_days = confirmation_days
            expected_sign = 1 if value == "UP" else -1 if value == "DOWN" else 0
            if (
                expected_sign != 0
                and int(np.sign(score)) == expected_sign
                and abs(score) >= fast_confirmation_score
                and abs(move) >= fast_confirmation_move_atr
            ):
                required_days = 1
            if pending == value:
                pending_days += 1
            else:
                pending = value
                pending_days = 1
            if pending_days >= required_days:
                stable = value
                pending = None
                pending_days = 0
        output.append(stable)
    return np.asarray(output, dtype=object)


def _split_metrics(frame, column, train_mask, validation_mask):
    return {
        "train": direction_metrics(
            frame.loc[train_mask, "reference_direction"].to_numpy(),
            frame.loc[train_mask, column].to_numpy(),
        ),
        "validation": direction_metrics(
            frame.loc[validation_mask, "reference_direction"].to_numpy(),
            frame.loc[validation_mask, column].to_numpy(),
        ),
        "all": direction_metrics(
            frame["reference_direction"].to_numpy(), frame[column].to_numpy()
        ),
    }


def _comparison_frame(baseline, candidate):
    rows = []
    for period in ("train", "validation", "all"):
        for model, metrics in (("V2.4收盘版", baseline[period]), ("V2.5晚19点版", candidate[period])):
            rows.append({"period": period, "model": model, **metrics})
    return pd.DataFrame(rows)


def _yearly(frame):
    years = pd.to_datetime(frame["date"]).dt.year
    rows = []
    for year in sorted(years.unique()):
        mask = years == year
        reference = frame.loc[mask, "reference_direction"].to_numpy()
        for model, column in (("V2.4收盘版", "base_direction"), ("V2.5晚19点版", "integrated_direction")):
            rows.append(
                {"year": int(year), "model": model, **direction_metrics(reference, frame.loc[mask, column].to_numpy())}
            )
    return pd.DataFrame(rows)


def _build_report(metadata: dict[str, Any], comparison: pd.DataFrame, yearly: pd.DataFrame) -> str:
    base_all = metadata["baseline"]["all"]
    candidate_all = metadata["candidate"]["all"]
    base_val = metadata["baseline"]["validation"]
    candidate_val = metadata["candidate"]["validation"]
    selected = metadata["selected_rule"]
    rows = "".join(
        f"<tr class='{'candidate' if row.model == 'V2.5晚19点版' else ''}'><td>{html.escape(str(row.period))}</td><td>{html.escape(row.model)}</td><td>{_pct(row.exact_accuracy)}</td><td>{_pct(row.tolerant_accuracy_2d)}</td><td>{_pct(row.tolerant_accuracy_3d)}</td><td>{_pct(row.macro_f1)}</td><td>{_pct(row.up_recall)}</td><td>{_pct(row.range_recall)}</td><td>{_pct(row.down_recall)}</td><td>{int(row.switches)}</td></tr>"
        for row in comparison.itertuples()
    )
    yearly_rows = "".join(
        f"<tr class='{'candidate' if row.model == 'V2.5晚19点版' else ''}'><td>{row.year}</td><td>{html.escape(row.model)}</td><td>{_pct(row.exact_accuracy)}</td><td>{_pct(row.tolerant_accuracy_3d)}</td><td>{_pct(row.macro_f1)}</td><td>{_pct(row.up_recall)}</td><td>{_pct(row.range_recall)}</td><td>{_pct(row.down_recall)}</td><td>{int(row.switches)}</td></tr>"
        for row in yearly.itertuples()
    )
    confirmations = "".join(
        f"<tr class='{'candidate' if name == '2d_preview' else ''}'><td>{_confirmation_label(name)}</td><td>{_pct(values['all']['exact_accuracy'])}</td><td>{_pct(values['all']['tolerant_accuracy_2d'])}</td><td>{_pct(values['all']['tolerant_accuracy_3d'])}</td><td>{_pct(values['all']['macro_f1'])}</td><td>{int(values['all']['switches'])}</td></tr>"
        for name, values in metadata["confirmation_comparison"].items()
    )
    validation_delta = candidate_val["tolerant_accuracy_3d"] - base_val["tolerant_accuracy_3d"]
    accepted = validation_delta > 0 and candidate_val["macro_f1"] >= base_val["macro_f1"]
    verdict = "达到并行观察门槛" if accepted else "未达到替换门槛，保留为实验候选"
    callout_color = "#16734b" if accepted else "#946200"
    callout_bg = "#eef8f3" if accepted else "#fff7e8"
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>BTC K线形态 V2.5 11小时预览验证报告</title><style>
:root{{--ink:#18212a;--muted:#66727d;--line:#d8dee4;--paper:#fff;--wash:#f3f5f7;--blue:#1769aa}}*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font:15px/1.62 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;letter-spacing:0}}header{{background:#17232d;color:#fff;padding:34px 0 30px;border-bottom:5px solid #2b8a62}}.wrap{{width:min(1180px,calc(100% - 40px));margin:auto}}h1{{font-size:32px;line-height:1.2;margin:5px 0 8px}}header p{{margin:0;color:#d9e1e7}}main{{padding:24px 0 38px}}section{{background:#fff;border:1px solid var(--line);border-radius:6px;padding:23px;margin-bottom:18px}}h2{{font-size:21px;margin:0 0 11px}}.grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}.metric{{border-left:4px solid var(--blue);background:#f7f9fb;padding:13px;min-height:94px}}.metric strong{{display:block;font-size:23px;margin:4px 0}}.metric span,.fine{{color:var(--muted);font-size:13px}}.callout{{border-left:5px solid {callout_color};background:{callout_bg};padding:14px 16px;margin:13px 0}}.timeline,.formula{{font-family:ui-monospace,Consolas,monospace;background:#1d2933;color:#edf5f1;padding:14px 16px;border-radius:4px;white-space:pre-wrap;overflow-wrap:anywhere}}.table{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:9px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th{{background:#f1f4f6;color:#46535f}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}tr.candidate td{{background:#eef8f3}}@media(max-width:760px){{.grid{{grid-template-columns:1fr 1fr}}.wrap{{width:calc(100% - 24px)}}section{{padding:17px}}h1{{font-size:26px}}}}@media(max-width:480px){{.grid{{grid-template-columns:1fr}}}}</style></head><body>
<header><div class='wrap'><div>V2.5 PREVIEW-AT-DECISION-TIME</div><h1>BTC K线形态：晚19点增加11小时预览</h1><p>判断目标仍是上一根UTC日K；新增信息只来自下一UTC日已经走完的前11小时</p></div></header><main class='wrap'>
<section><h2>结论</h2><div class='grid'><div class='metric'><span>全样本严格准确率</span><strong>{_pct(candidate_all['exact_accuracy'])}</strong><span>V2.4 {_pct(base_all['exact_accuracy'])}</span></div><div class='metric'><span>全样本3天容忍</span><strong>{_pct(candidate_all['tolerant_accuracy_3d'])}</strong><span>V2.4 {_pct(base_all['tolerant_accuracy_3d'])}</span></div><div class='metric'><span>锁定期3天容忍</span><strong>{_pct(candidate_val['tolerant_accuracy_3d'])}</strong><span>{_pp(validation_delta)}</span></div><div class='metric'><span>锁定期Macro F1</span><strong>{_pct(candidate_val['macro_f1'])}</strong><span>V2.4 {_pct(base_val['macro_f1'])}</span></div></div><div class='callout'><strong>{verdict}。</strong>参数只由2021至2024训练期选择，2025以后没有参与排序。</div></section>
<section><h2>时间口径</h2><div class='timeline'>UTC日K T：在T+1北京时间08:00完整收盘<br>北京时间19:00：T+1已走完UTC 00:00至10:59，共11根小时K<br>算法输出：仍写到日期T，不写到T+1<br>禁止使用：T+1 UTC 11:00及之后的数据</div><p class='fine'>这不是“T日收盘即判断”的纯因果版本，而是“实际决策时间可见信息”版本。回测必须按同一时间截面构造，不能直接拿T+1完整日K。</p></section>
<section><h2>结果对比</h2><div class='table'><table><thead><tr><th>区间</th><th>版本</th><th>严格准确率</th><th>2天容忍</th><th>3天容忍</th><th>Macro F1</th><th>上涨召回</th><th>震荡召回</th><th>下跌召回</th><th>切换数</th></tr></thead><tbody>{rows}</tbody></table></div></section>
<section><h2>逐年稳定性</h2><div class='table'><table><thead><tr><th>年份</th><th>版本</th><th>严格准确率</th><th>3天容忍</th><th>Macro F1</th><th>上涨召回</th><th>震荡召回</th><th>下跌召回</th><th>切换数</th></tr></thead><tbody>{yearly_rows}</tbody></table></div></section>
<section><h2>选中的规则</h2><div class='formula'>基础方向分数：20%短周期 + 40%中周期 + 40%长周期<br>最终方向分数：{1-selected['preview_weight']:.0%} × 基础方向 + {selected['preview_weight']:.0%} × 11小时预览方向<br>预览ATR缩放：{selected['preview_scale_atr']:.2f}<br>上涨门槛：{selected['up_score_threshold']:.0f}；下跌门槛：-{selected['down_score_threshold']:.0f}<br>趋势证据：≥ {selected['evidence_threshold']:.0f}；位移：≥ {selected['move_atr_min']:.2f} ATR；一致率：≥ {selected['vote_agreement_min']:.0%}<br>跨方向默认确认：连续 {selected['confirmation_days']} 天<br>快速确认：预览同向且分数 ≥ {selected['fast_confirmation_score']:.0f}、位移 ≥ {selected['fast_confirmation_move_atr']:.2f} ATR时，T日趋势与T+1前11小时视为两段连续证据</div><p>预览方向由四部分组成：相对T收盘的位移50%、11小时实体15%、上下最大位移差20%、是否收盘突破T日高低点15%。所有价格位移先除以T日ATR。</p></section>
<section><h2>确认期比较</h2><div class='table'><table><thead><tr><th>确认期</th><th>严格准确率</th><th>2天容忍</th><th>3天容忍</th><th>Macro F1</th><th>切换数</th></tr></thead><tbody>{confirmations}</tbody></table></div></section>
<section><h2>上线约束</h2><ul><li>必须凑齐UTC 00:00至10:00开盘的11根已收盘小时K；缺一根就不生成结果。</li><li>历史回放、定时任务和人工审核必须使用同一时间口径。</li><li>先写入独立算法字段并行观察，不覆盖人工标准标签。</li><li>六分类准确率为 {_pct(metadata['six_class_accuracy'])}，仅作辅助指标。</li></ul></section></main></body></html>"""


def _pct(value):
    return f"{float(value):.1%}"


def _pp(value):
    return f"{float(value) * 100:+.1f}个百分点"


def _confirmation_label(name: str) -> str:
    return "2天 + 强预览双证据" if name == "2d_preview" else f"{name[:-1]}天"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tune V2 direction using T+1 first 11 hours")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_preview_study(
        bars_path=args.bars,
        hourly_path=args.hourly,
        reference_path=args.reference,
        base_config_path=args.base_config,
        output_dir=args.output_dir,
    )
    print(json.dumps(result["metadata"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
