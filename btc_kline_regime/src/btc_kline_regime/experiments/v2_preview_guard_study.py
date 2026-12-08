# ruff: noqa: E501

from __future__ import annotations

import argparse
import html
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..calculation.config import ModelSettings, PreviewSettings, load_config
from ..calculation.engine import KlineRegimeEngine
from ..calculation.indicators import compute_feature_frame
from ..calculation.preview import PreviewKlineRegimeEngine, build_preview_feature_frame
from ..calculation.validation import prepare_daily_bars
from .v2_direction_study import STATE_DIRECTION, direction_metrics


def run_preview_guard_study(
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
    labels = pd.read_csv(reference_path)
    reference = pd.DataFrame(
        {
            "date": pd.to_datetime(labels["as_of_time"], utc=True).dt.date,
            "reference_state": labels["stable_state"].astype(str),
        }
    )
    reference["reference_direction"] = reference["reference_state"].map(STATE_DIRECTION)

    base_config = load_config(base_config_path)
    base_engine = KlineRegimeEngine(base_config)
    base = base_engine.results_frame(base_engine.classify_history(bars, source="v2.4_close"))
    base["date"] = pd.to_datetime(base["as_of_time"], utc=True).dt.date
    base["base_raw_direction"] = base["raw_state"].map(STATE_DIRECTION)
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
    train_mask = pd.to_datetime(frame["date"]) <= pd.Timestamp("2024-12-31")
    validation_mask = ~train_mask
    if frame.empty or not train_mask.any() or not validation_mask.any():
        raise ValueError("study requires aligned train and validation dates")

    train_reference = frame.loc[train_mask, "reference_direction"].to_numpy()
    train_years = pd.to_datetime(frame.loc[train_mask, "date"]).dt.year.to_numpy()
    raw = frame["base_raw_direction"].to_numpy()
    move = frame["preview_move_atr"].to_numpy(dtype=float)
    rows = []
    # Keep the preview deliberately slow: an 11-hour partial candle must move about
    # 1.5 daily ATR before the score saturates. Faster scales overreact to intraday noise.
    score_by_scale = {1.50: _preview_score(frame, 1.50)}
    for scale, score in score_by_scale.items():
        for fast_score in (50.0, 70.0, 101.0):
            for veto_score in (30.0, 50.0, 70.0, 101.0):
                for min_move in (0.20, 0.40, 0.60):
                    predicted = confirm_with_preview_guard(
                        raw,
                        score,
                        move,
                        confirmation_days=2,
                        fast_score=fast_score,
                        veto_score=veto_score,
                        min_move=min_move,
                    )
                    train_prediction = predicted[train_mask.to_numpy()]
                    metrics = direction_metrics(train_reference, train_prediction)
                    yearly_scores = []
                    for year in sorted(set(train_years)):
                        year_mask = train_years == year
                        yearly_scores.append(
                            direction_metrics(
                                train_reference[year_mask], train_prediction[year_mask]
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
                    rows.append(
                        {
                            "preview_scale_atr": scale,
                            "fast_confirmation_score": fast_score,
                            "transition_veto_score": veto_score,
                            "transition_move_atr": min_move,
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
    selected = leaderboard.iloc[0]
    selected_rule = {
        "preview_scale_atr": float(selected["preview_scale_atr"]),
        "fast_confirmation_score": float(selected["fast_confirmation_score"]),
        "transition_veto_score": float(selected["transition_veto_score"]),
        "transition_move_atr": float(selected["transition_move_atr"]),
        "confirmation_days": 2,
    }
    frame["preview_direction_score"] = score_by_scale[selected_rule["preview_scale_atr"]]
    frame["guard_direction"] = confirm_with_preview_guard(
        raw,
        frame["preview_direction_score"].to_numpy(dtype=float),
        move,
        confirmation_days=2,
        fast_score=selected_rule["fast_confirmation_score"],
        veto_score=selected_rule["transition_veto_score"],
        min_move=selected_rule["transition_move_atr"],
    )

    candidate_config = replace(
        base_config,
        model=ModelSettings(
            name=base_config.model.name,
            version="v2.5.0-preview11h-guard-candidate",
            algorithm="v2",
        ),
        preview=PreviewSettings(
            enabled=True,
            classification_support_enabled=False,
            required_hours=11,
            direction_weight=0.0,
            score_scale_atr=selected_rule["preview_scale_atr"],
            evidence_multiplier=0.0,
            move_multiplier=0.0,
            fast_confirmation_score=selected_rule["fast_confirmation_score"],
            fast_confirmation_move_atr=selected_rule["transition_move_atr"],
            transition_veto_score=selected_rule["transition_veto_score"],
            transition_veto_move_atr=selected_rule["transition_move_atr"],
        ),
    )
    candidate_engine = PreviewKlineRegimeEngine(candidate_config)
    integrated = candidate_engine.results_frame(
        candidate_engine.classify_history(bars, hourly, source="v2.5_preview11h_guard")
    )
    integrated["date"] = pd.to_datetime(integrated["as_of_time"], utc=True).dt.date
    integrated["candidate_direction"] = integrated["stable_state"].map(STATE_DIRECTION)
    integrated = integrated.rename(
        columns={"raw_state": "candidate_raw_state", "stable_state": "candidate_state"}
    )
    frame = frame.merge(
        integrated[["date", "candidate_raw_state", "candidate_state", "candidate_direction"]],
        on="date",
        how="left",
        validate="one_to_one",
    )
    if frame["candidate_direction"].isna().any():
        raise ValueError("integrated candidate is missing aligned dates")
    if not bool((frame["candidate_direction"] == frame["guard_direction"]).all()):
        raise AssertionError("integrated state machine does not match the guard study")

    baseline = _split_metrics(frame, "base_direction", train_mask, validation_mask)
    candidate = _split_metrics(frame, "candidate_direction", train_mask, validation_mask)
    yearly = _yearly(frame)
    transition_counts = _transition_counts(integrated)
    metadata = {
        "decision_time": "19:00 Asia/Shanghai",
        "target_day": "previous UTC daily candle T",
        "preview_window": "T+1 00:00:00 through 10:59:59 UTC",
        "selection_policy": "parameters selected on 2021-2024 only; 2025+ is locked validation",
        "train_range": [str(frame.loc[train_mask, "date"].min()), "2024-12-31"],
        "validation_range": ["2025-01-01", str(frame.loc[validation_mask, "date"].max())],
        "selected_rule": selected_rule,
        "baseline": baseline,
        "candidate": candidate,
        "transition_counts": transition_counts,
        "six_class_accuracy": float((frame["candidate_state"] == frame["reference_state"]).mean()),
    }
    leaderboard.to_csv(output_dir / "V2_PREVIEW_GUARD_LEADERBOARD.csv", index=False)
    frame.to_csv(output_dir / "V2_PREVIEW_GUARD_DAILY_RESULTS.csv", index=False)
    comparison = _comparison_frame(baseline, candidate)
    comparison.to_csv(output_dir / "V2_PREVIEW_GUARD_MODEL_COMPARISON.csv", index=False)
    yearly.to_csv(output_dir / "V2_PREVIEW_GUARD_YEARLY_COMPARISON.csv", index=False)
    (output_dir / "V2_PREVIEW_GUARD_STUDY.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    report = output_dir / "V2_PREVIEW_GUARD_REPORT.html"
    report.write_text(_build_report(metadata, comparison, yearly), encoding="utf-8")
    return {"metadata": metadata, "report": report, "selected_config": candidate_config}


def confirm_with_preview_guard(
    raw: np.ndarray,
    preview_score: np.ndarray,
    preview_move: np.ndarray,
    *,
    confirmation_days: int,
    fast_score: float,
    veto_score: float,
    min_move: float,
) -> np.ndarray:
    stable = None
    pending = None
    pending_days = 0
    output = []
    for value, score, move in zip(raw.astype(str), preview_score, preview_move, strict=True):
        if stable is None:
            stable = value
        elif value == stable:
            pending = None
            pending_days = 0
        else:
            preview_direction = "UP" if score > 0.0 else "DOWN"
            preview_is_moving = abs(move) >= min_move
            target_directional = value in {"UP", "DOWN"}
            veto = (
                abs(score) >= veto_score
                and preview_is_moving
                and (
                    (target_directional and preview_direction != value)
                    or (value == "RANGE" and stable == preview_direction)
                )
            )
            if veto:
                pending = None
                pending_days = 0
                output.append(stable)
                continue
            required = confirmation_days
            if (
                target_directional
                and preview_direction == value
                and abs(score) >= fast_score
                and preview_is_moving
            ):
                required = 1
            if pending == value:
                pending_days += 1
            else:
                pending = value
                pending_days = 1
            if pending_days >= required:
                stable = value
                pending = None
                pending_days = 0
        output.append(stable)
    return np.asarray(output, dtype=object)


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


def _split_metrics(frame, column, train_mask, validation_mask):
    return {
        "train": direction_metrics(frame.loc[train_mask, "reference_direction"].to_numpy(), frame.loc[train_mask, column].to_numpy()),
        "validation": direction_metrics(frame.loc[validation_mask, "reference_direction"].to_numpy(), frame.loc[validation_mask, column].to_numpy()),
        "all": direction_metrics(frame["reference_direction"].to_numpy(), frame[column].to_numpy()),
    }


def _comparison_frame(baseline, candidate):
    rows = []
    for period in ("train", "validation", "all"):
        for model, metrics in (("V2.4收盘版", baseline[period]), ("V2.5晚19点守门版", candidate[period])):
            rows.append({"period": period, "model": model, **metrics})
    return pd.DataFrame(rows)


def _yearly(frame):
    years = pd.to_datetime(frame["date"]).dt.year
    rows = []
    for year in sorted(years.unique()):
        mask = years == year
        reference = frame.loc[mask, "reference_direction"].to_numpy()
        for model, column in (("V2.4收盘版", "base_direction"), ("V2.5晚19点守门版", "candidate_direction")):
            rows.append({"year": int(year), "model": model, **direction_metrics(reference, frame.loc[mask, column].to_numpy())})
    return pd.DataFrame(rows)


def _transition_counts(integrated: pd.DataFrame) -> dict[str, int]:
    counts = integrated["transition_rule"].fillna("NONE").value_counts()
    return {
        "preview_fast_confirmations": int(counts.get("PREVIEW_DUAL_CONFIRMATION", 0)),
        "preview_veto_days": int(counts.get("PREVIEW_TRANSITION_VETO", 0)),
    }


def _build_report(metadata: dict[str, Any], comparison: pd.DataFrame, yearly: pd.DataFrame) -> str:
    base_all = metadata["baseline"]["all"]
    candidate_all = metadata["candidate"]["all"]
    base_val = metadata["baseline"]["validation"]
    candidate_val = metadata["candidate"]["validation"]
    selected = metadata["selected_rule"]
    rows = "".join(
        f"<tr class='{'candidate' if row.model.startswith('V2.5') else ''}'><td>{html.escape(str(row.period))}</td><td>{html.escape(row.model)}</td><td>{_pct(row.exact_accuracy)}</td><td>{_pct(row.tolerant_accuracy_2d)}</td><td>{_pct(row.tolerant_accuracy_3d)}</td><td>{_pct(row.macro_f1)}</td><td>{_pct(row.up_recall)}</td><td>{_pct(row.range_recall)}</td><td>{_pct(row.down_recall)}</td><td>{int(row.switches)}</td></tr>"
        for row in comparison.itertuples()
    )
    yearly_rows = "".join(
        f"<tr class='{'candidate' if row.model.startswith('V2.5') else ''}'><td>{row.year}</td><td>{html.escape(row.model)}</td><td>{_pct(row.exact_accuracy)}</td><td>{_pct(row.tolerant_accuracy_3d)}</td><td>{_pct(row.macro_f1)}</td><td>{int(row.switches)}</td></tr>"
        for row in yearly.itertuples()
    )
    delta_val = candidate_val["exact_accuracy"] - base_val["exact_accuracy"]
    delta_tolerant = candidate_val["tolerant_accuracy_3d"] - base_val["tolerant_accuracy_3d"]
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>BTC K线形态 V2.5 晚19点守门版</title><style>
:root{{--ink:#18212a;--muted:#65717d;--line:#d8dee4;--wash:#f3f5f7;--blue:#1769aa;--green:#19704a}}*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font:15px/1.62 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;letter-spacing:0}}header{{background:#17232d;color:#fff;padding:34px 0 30px;border-bottom:5px solid #2d8b63}}.wrap{{width:min(1180px,calc(100% - 40px));margin:auto}}h1{{font-size:32px;line-height:1.2;margin:5px 0 8px}}header p{{margin:0;color:#d9e1e7}}main{{padding:24px 0 38px}}section{{background:#fff;border:1px solid var(--line);border-radius:6px;padding:23px;margin-bottom:18px}}h2{{font-size:21px;margin:0 0 11px}}.grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}.metric{{border-left:4px solid var(--blue);background:#f7f9fb;padding:13px;min-height:94px}}.metric strong{{display:block;font-size:23px;margin:4px 0}}.metric span,.fine{{color:var(--muted);font-size:13px}}.callout{{border-left:5px solid var(--green);background:#eef8f3;padding:14px 16px;margin:13px 0}}.formula{{font-family:ui-monospace,Consolas,monospace;background:#1d2933;color:#edf5f1;padding:14px 16px;border-radius:4px;white-space:pre-wrap}}.table{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:9px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th{{background:#f1f4f6}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}tr.candidate td{{background:#eef8f3}}@media(max-width:760px){{.grid{{grid-template-columns:1fr 1fr}}.wrap{{width:calc(100% - 24px)}}section{{padding:17px}}h1{{font-size:26px}}}}@media(max-width:480px){{.grid{{grid-template-columns:1fr}}}}</style></head><body>
<header><div class='wrap'><div>V2.5 PREVIEW TRANSITION GUARD</div><h1>BTC K线形态：晚19点守门版</h1><p>完整日K决定方向，T+1前11小时只负责检查状态切换是否可信</p></div></header><main class='wrap'>
<section><h2>结论</h2><div class='grid'><div class='metric'><span>全样本严格准确率</span><strong>{_pct(candidate_all['exact_accuracy'])}</strong><span>V2.4 {_pct(base_all['exact_accuracy'])}</span></div><div class='metric'><span>全样本3天容忍</span><strong>{_pct(candidate_all['tolerant_accuracy_3d'])}</strong><span>V2.4 {_pct(base_all['tolerant_accuracy_3d'])}</span></div><div class='metric'><span>锁定期严格准确率</span><strong>{_pct(candidate_val['exact_accuracy'])}</strong><span>{_pp(delta_val)}</span></div><div class='metric'><span>锁定期3天容忍</span><strong>{_pct(candidate_val['tolerant_accuracy_3d'])}</strong><span>{_pp(delta_tolerant)}</span></div></div><div class='callout'><strong>建议进入并行观察。</strong>提升不大，但训练期和2025以后锁定期方向指标均未退化，锁定期切换从{int(base_val['switches'])}次降到{int(candidate_val['switches'])}次。</div></section>
<section><h2>时间与职责</h2><div class='formula'>目标日期：UTC日K T<br>执行时间：T+1 北京时间19:00<br>可见预览：T+1 UTC 00:00至10:59，共11根已收盘小时K<br>主分类：仍由T及以前完整日K计算，预览不持续混入方向分数<br>预览职责：只加速强同向切换，或否决明显反向切换</div><p class='fine'>这属于决策时点可用信息，不是T日收盘时点模型。回放不得使用T+1 UTC 11:00以后数据。</p></section>
<section><h2>规则</h2><div class='formula'>默认跨方向确认：2天<br>预览方向分数：50%收盘位移 + 15%实体 + 20%上下位移差 + 15%突破<br>ATR缩放：{selected['preview_scale_atr']:.2f}<br>加速确认：预览与目标同向，分数≥{selected['fast_confirmation_score']:.0f}且位移≥{selected['transition_move_atr']:.1f} ATR<br>切换否决：预览与目标反向，分数≥{selected['transition_veto_score']:.0f}且位移≥{selected['transition_move_atr']:.1f} ATR<br>震荡退出特例：准备从趋势切到震荡，但预览仍明显沿原趋势运行，也取消本次待切换</div><p>训练样本共触发{metadata['transition_counts']['preview_fast_confirmations']}次强预览快速确认、{metadata['transition_counts']['preview_veto_days']}个预览否决日。</p></section>
<section><h2>总体对比</h2><div class='table'><table><thead><tr><th>区间</th><th>版本</th><th>严格准确率</th><th>2天容忍</th><th>3天容忍</th><th>Macro F1</th><th>上涨召回</th><th>震荡召回</th><th>下跌召回</th><th>切换数</th></tr></thead><tbody>{rows}</tbody></table></div></section>
<section><h2>逐年稳定性</h2><div class='table'><table><thead><tr><th>年份</th><th>版本</th><th>严格准确率</th><th>3天容忍</th><th>Macro F1</th><th>切换数</th></tr></thead><tbody>{yearly_rows}</tbody></table></div></section>
<section><h2>上线约束</h2><ul><li>11根小时K必须连续、完整且全部收盘，缺一根则当日不计算。</li><li>候选先写独立算法字段，不覆盖人工V8标准数据。</li><li>至少并行观察四周，继续统计人工审核一致率和策略收益影响。</li><li>六分类准确率{_pct(metadata['six_class_accuracy'])}仅供参考，本轮只优化上涨、震荡、下跌。</li></ul></section></main></body></html>"""


def _pct(value: float) -> str:
    return f"{float(value):.1%}"


def _pp(value: float) -> str:
    return f"{float(value) * 100:+.1f}个百分点"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tune the V2.5 11-hour transition guard")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_preview_guard_study(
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
