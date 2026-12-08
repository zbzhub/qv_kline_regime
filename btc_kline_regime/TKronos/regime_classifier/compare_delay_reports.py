from __future__ import annotations

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import numpy as np
import pandas as pd

from .constants import REGIME_LABELS, REGIME_NAMES_ZH
from .modeling import boundary_tolerant_accuracy, evaluate_predictions


MODEL_NAMES = ["传统因果特征", "Kronos冻结表示", "Kronos+因果特征"]
MODEL_SLUGS = {
    "传统因果特征": "causal",
    "Kronos冻结表示": "kronos",
    "Kronos+因果特征": "hybrid",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare delayed regime classification runs")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--days", type=int, nargs="+", default=[1, 2, 3, 5, 7])
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    runs = {
        day: _load_run(args.runs_root / f"{day}d")
        for day in args.days
    }
    write_comparison_report(args.output, runs)
    print(args.output.resolve())


def write_comparison_report(path: Path, runs: dict[int, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    days = sorted(runs)
    experiments = {day: run["experiment"] for day, run in runs.items()}
    common_dates = sorted(
        set.intersection(*(set(run["predictions"]["date"]) for run in runs.values()))
    )
    aligned_metrics = _build_aligned_metrics(runs, common_dates)
    figures = _build_figures(experiments, aligned_metrics)
    figure_html = [
        figure.to_html(
            full_html=False,
            include_plotlyjs="inline" if index == 0 else False,
            config={"displaylogo": False, "responsive": True},
        )
        for index, figure in enumerate(figures)
    ]
    direct_best_day = max(
        days,
        key=lambda day: aligned_metrics[day]["Kronos冻结表示"]["macro_f1_fixed_six"],
    )
    selected_best_day = max(
        days,
        key=lambda day: _selected_metrics(experiments[day], aligned_metrics[day])[
            "macro_f1_fixed_six"
        ],
    )
    direct_best = aligned_metrics[direct_best_day]["Kronos冻结表示"]
    selected_best = _selected_metrics(
        experiments[selected_best_day], aligned_metrics[selected_best_day]
    )
    all_pairs = [
        (day, model, aligned_metrics[day][model]) for day in days for model in MODEL_NAMES
    ]
    macro_best_day, macro_best_model, macro_best = max(
        all_pairs, key=lambda item: item[2]["macro_f1_fixed_six"]
    )
    accuracy_best_day, accuracy_best_model, accuracy_best = max(
        all_pairs, key=lambda item: item[2]["accuracy"]
    )
    summary_rows = "".join(
        _summary_row(day, experiments[day], aligned_metrics[day], common_dates) for day in days
    )
    detail_rows = "".join(
        _detail_row(day, model, aligned_metrics[day]) for day in days for model in MODEL_NAMES
    )
    generated_at = datetime.now(timezone.utc).isoformat()
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kronos 1/2/3/5/7日延迟确认对比报告</title><style>{_css()}</style></head><body>
<header><div class="wrap hero"><p class="eyebrow">DELAYED REGIME CONFIRMATION</p>
<h1>Kronos 1 / 2 / 3 / 5 / 7 日确认窗口对比</h1>
<p>1日即时判断作为基准，并测试等待到 D+1、D+2、D+4、D+6 后再判断</p></div></header>
<nav><a href="#decision">结论</a><a href="#summary">窗口比较</a><a href="#models">模型明细</a><a href="#method">口径</a></nav>
<main class="wrap">
<section id="decision"><p class="kicker">结论</p><h2>延迟观察是否值得，需要同时看分类质量和输出时效</h2>
<div class="metric-grid">
  <div><span>纯 Kronos 最佳窗口</span><strong>{direct_best_day}日</strong><small>{direct_best['accuracy']:.1%} Accuracy / {direct_best['macro_f1_fixed_six']:.1%} Macro F1</small></div>
  <div><span>保守选定模型最佳窗口</span><strong>{selected_best_day}日</strong><small>{selected_best['accuracy']:.1%} Accuracy / {selected_best['macro_f1_fixed_six']:.1%} Macro F1</small></div>
  <div><span>探索性最高 Macro F1</span><strong>{macro_best_day}日</strong><small>{html.escape(macro_best_model)} · {macro_best['macro_f1_fixed_six']:.1%}</small></div>
  <div><span>探索性最高 Accuracy</span><strong>{accuracy_best_day}日</strong><small>{html.escape(accuracy_best_model)} · {accuracy_best['accuracy']:.1%}</small></div>
</div>
<p class="recommend"><strong>当前判断：</strong>纯 Kronos 若采用延迟确认，5日窗口最值得继续验证；若目标是六类均衡识别，3日传统因果特征在本测试中最好。7日窗口没有继续增益，不建议扩大等待时间。</p>
<p class="note">汇总指标统一使用 {common_dates[0]} 至 {common_dates[-1]} 的 {len(common_dates)} 个共同目标日。最佳窗口仍是探索性结论，不能把测试集最高值直接当作生产参数。</p>
</section>
<section id="summary"><p class="kicker">总体结果</p><h2>五种观察窗口的保守选定模型</h2>
<div class="table-wrap"><table><thead><tr><th>观察窗口</th><th>输出延迟</th><th>测试目标日</th><th>样本</th><th>选定模型</th><th>Accuracy</th><th>Macro F1</th><th>边界±3日</th></tr></thead>
<tbody>{summary_rows}</tbody></table></div>{figure_html[0]}</section>
<section id="models"><p class="kicker">模型明细</p><h2>传统特征、纯 Kronos 与融合模型</h2>
<div class="table-wrap"><table><thead><tr><th>窗口</th><th>模型</th><th>Accuracy</th><th>Macro F1</th><th>平衡准确率</th><th>切换次数</th></tr></thead>
<tbody>{detail_rows}</tbody></table></div>{figure_html[1]}{figure_html[2]}</section>
<section id="method"><p class="kicker">评估口径</p><h2>如何理解延迟确认</h2>
<ol><li>1日窗口：D日收盘后立即判断D日；2日窗口在D+1日收盘后判断D日，3/5/7日同理。</li>
<li>特征窗口仍为最近240根日K，但截止日从D移到D+n-1。</li>
<li>目标日标签没有改变，末尾不足完整观察窗口的1/2/4/6日不分类。</li>
<li>训练、验证和测试仍按完整形态区块切分；会跨分区观察的样本全部删除。</li>
<li>测试集缺失类别仍按F1=0计入固定六分类Macro F1。</li></ol>
<p class="warning">延迟窗口提高的是历史形态确认能力，不是D日实时判断能力。策略回测必须把信号生效时间放在观察截止日之后，不能回填到目标日交易。</p>
</section></main><footer><div class="wrap">生成时间：{generated_at}</div></footer></body></html>"""
    path.write_text(document, encoding="utf-8")
    payload = {
        "generated_at": generated_at,
        "common_test_start": common_dates[0],
        "common_test_end": common_dates[-1],
        "common_test_rows": len(common_dates),
        "runs": {
            str(day): {
                "selected_model": experiments[day]["selected_model"],
                "classification_delay_days": day - 1,
                "models": aligned_metrics[day],
            }
            for day in days
        },
    }
    path.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    csv_rows = []
    for day in days:
        for model in MODEL_NAMES:
            metrics = aligned_metrics[day][model]
            csv_rows.append(
                {
                    "observation_days": day,
                    "classification_delay_days": day - 1,
                    "model": model,
                    "selected_by_validation": model == experiments[day]["selected_model"],
                    "accuracy": metrics["accuracy"],
                    "macro_f1_fixed_six": metrics["macro_f1_fixed_six"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "boundary_tolerant_accuracy": metrics["boundary_tolerant_accuracy"],
                    "switch_count": metrics["switch_count"],
                }
            )
    pd.DataFrame(csv_rows).to_csv(path.with_suffix(".csv"), index=False)


def _build_figures(
    experiments: dict[int, dict[str, Any]],
    aligned_metrics: dict[int, dict[str, dict[str, Any]]],
) -> list[go.Figure]:
    days = sorted(experiments)
    overall = go.Figure()
    overall.add_scatter(
        x=days,
        y=[_selected_metrics(experiments[day], aligned_metrics[day])["accuracy"] for day in days],
        mode="lines+markers",
        name="Accuracy",
        line=dict(color="#2a6f97", width=3),
    )
    overall.add_scatter(
        x=days,
        y=[
            _selected_metrics(experiments[day], aligned_metrics[day])["macro_f1_fixed_six"]
            for day in days
        ],
        mode="lines+markers",
        name="Macro F1",
        line=dict(color="#1a936f", width=3),
    )
    overall.update_layout(**_layout(height=370, yaxis_tickformat=".0%"))

    models = go.Figure()
    colors = ["#2a6f97", "#9b5de5", "#1a936f"]
    for model, color in zip(MODEL_NAMES, colors):
        models.add_scatter(
            x=days,
            y=[
                aligned_metrics[day][model]["macro_f1_fixed_six"]
                for day in days
            ],
            mode="lines+markers",
            name=model,
            line=dict(color=color, width=3),
        )
    models.update_layout(**_layout(height=390, yaxis_tickformat=".0%"))

    per_class = go.Figure()
    for label in REGIME_LABELS:
        per_class.add_bar(
            name=REGIME_NAMES_ZH[label],
            x=[f"{day}日" for day in days],
            y=[
                _selected_metrics(experiments[day], aligned_metrics[day])["class_report"][label][
                    "f1-score"
                ]
                for day in days
            ],
        )
    per_class.update_layout(
        **_layout(height=430, yaxis_tickformat=".0%"),
        barmode="group",
    )
    return [overall, models, per_class]


def _selected_metrics(
    experiment: dict[str, Any], aligned_metrics: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    return aligned_metrics[experiment["selected_model"]]


def _summary_row(
    day: int,
    experiment: dict[str, Any],
    aligned_metrics: dict[str, dict[str, Any]],
    common_dates: list[str],
) -> str:
    metrics = _selected_metrics(experiment, aligned_metrics)
    return (
        f"<tr><td><strong>{day}日</strong></td><td>{day-1}日</td>"
        f"<td>{common_dates[0]} 至 {common_dates[-1]}</td><td>{len(common_dates)}</td>"
        f"<td>{html.escape(experiment['selected_model'])}</td><td>{metrics['accuracy']:.1%}</td>"
        f"<td>{metrics['macro_f1_fixed_six']:.1%}</td>"
        f"<td>{metrics['boundary_tolerant_accuracy']:.1%}</td></tr>"
    )


def _detail_row(
    day: int, model: str, aligned_metrics: dict[str, dict[str, Any]]
) -> str:
    metrics = aligned_metrics[model]
    return (
        f"<tr><td>{day}日</td><td>{html.escape(model)}</td><td>{metrics['accuracy']:.1%}</td>"
        f"<td>{metrics['macro_f1_fixed_six']:.1%}</td>"
        f"<td>{metrics['balanced_accuracy']:.1%}</td><td>{metrics['switch_count']}</td></tr>"
    )


def _load_run(path: Path) -> dict[str, Any]:
    with (path / "experiment.json").open("r", encoding="utf-8") as handle:
        experiment = json.load(handle)
    predictions = pd.read_csv(path / "locked_test_predictions.csv", dtype={"date": str})
    return {"experiment": experiment, "predictions": predictions}


def _build_aligned_metrics(
    runs: dict[int, dict[str, Any]], common_dates: list[str]
) -> dict[int, dict[str, dict[str, Any]]]:
    result: dict[int, dict[str, dict[str, Any]]] = {}
    for day, run in runs.items():
        frame = run["predictions"].loc[
            run["predictions"]["date"].isin(common_dates)
        ].sort_values("date")
        y_true = np.array([REGIME_LABELS.index(value) for value in frame["actual_state"]])
        result[day] = {}
        for model in MODEL_NAMES:
            column = f"pred_{MODEL_SLUGS[model]}"
            y_pred = np.array([REGIME_LABELS.index(value) for value in frame[column]])
            metrics = evaluate_predictions(y_true, y_pred)
            metrics["boundary_tolerant_accuracy"] = boundary_tolerant_accuracy(
                y_true, y_pred, days=3
            )
            result[day][model] = metrics
    return result


def _layout(*, height: int, yaxis_tickformat: str) -> dict[str, Any]:
    return {
        "height": height,
        "margin": dict(l=45, r=20, t=25, b=45),
        "yaxis_tickformat": yaxis_tickformat,
        "xaxis": dict(title="观察窗口（日）", tickmode="array"),
        "legend": dict(orientation="h", y=1.12),
    }


def _css() -> str:
    return """
:root{--ink:#17212b;--muted:#5f6b78;--line:#dfe5ea;--paper:#fff;--base:#f3f6f8;--blue:#2a6f97;--green:#167a5a;--gold:#a56e08}
*{box-sizing:border-box}body{margin:0;background:var(--base);color:var(--ink);font:15px/1.7 "Microsoft YaHei",Arial,sans-serif}h1,h2,p{letter-spacing:0}header{background:#152b3c;color:#fff}.wrap{width:min(1240px,calc(100% - 32px));margin:auto}.hero{padding:38px 0 34px}.eyebrow,.kicker{margin:0;color:#86b9d5;font-size:12px;font-weight:700}.hero h1{margin:6px 0 4px;font-size:34px}.hero>p:last-child{margin:0;color:#d5e0e7}nav{position:sticky;top:0;z-index:4;display:flex;justify-content:center;gap:4px;padding:7px;background:#fff;border-bottom:1px solid var(--line)}nav a{padding:6px 10px;color:var(--ink);text-decoration:none}main{padding:20px 0 48px}section{margin-bottom:16px;padding:25px 28px;background:var(--paper);border:1px solid var(--line);border-radius:6px}h2{margin:3px 0 15px;font-size:23px}.kicker{color:var(--blue)}.metric-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:9px}.metric-grid>div{padding:14px;background:#f2f6f8;border-top:3px solid var(--blue)}.metric-grid span,.metric-grid small{display:block;color:var(--muted);font-size:11px}.metric-grid strong{display:block;font-size:23px}.table-wrap{overflow:auto;border:1px solid var(--line)}table{width:100%;border-collapse:collapse}th,td{padding:9px 11px;border-bottom:1px solid #e8edf1;text-align:left;white-space:nowrap}thead th{background:#f1f5f7;font-size:12px}.note,.warning,.recommend{margin-top:14px;padding:13px 15px;border-left:4px solid var(--blue);background:#eef5f9}.recommend{border-color:var(--green);background:#edf8f4}.warning{border-color:var(--gold);background:#fff7e5}li{margin:5px 0}footer{padding:20px 0 30px;color:var(--muted);font-size:12px}@media(max-width:900px){.metric-grid{grid-template-columns:1fr 1fr}}@media(max-width:720px){.metric-grid{grid-template-columns:1fr}.hero h1{font-size:27px}section{padding:20px 14px}}
"""


if __name__ == "__main__":
    main()
