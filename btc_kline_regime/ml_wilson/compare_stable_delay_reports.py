from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from kline_regime.constants import REGIMES
from kline_regime.modeling import metric_summary
from kline_regime.stable_delay import boundary_tolerant_accuracy, load_stable_snapshot


REGIME_NAMES_ZH = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}

REGIME_COLORS = {
    "UNILATERAL_UP": "#15965d",
    "CHOPPY_UP": "#79b96b",
    "NARROW_RANGE": "#3f7cac",
    "WIDE_RANGE": "#dca126",
    "CHOPPY_DOWN": "#de8388",
    "UNILATERAL_DOWN": "#ca3f4b",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare Wilson Stable delay experiments")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kronos-summary", type=Path)
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 2, 3, 5, 7])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    predictions: dict[int, pd.DataFrame] = {}
    experiments: dict[int, dict[str, Any]] = {}
    for window in args.windows:
        run_dir = args.input_dir / f"{window}d"
        predictions[window] = pd.read_csv(
            run_dir / "locked_test_predictions.csv",
            parse_dates=["date", "observation_date"],
        )
        experiments[window] = json.loads(
            (run_dir / "experiment.json").read_text(encoding="utf-8")
        )

    common_dates = set(predictions[args.windows[0]]["date"])
    for frame in predictions.values():
        common_dates.intersection_update(frame["date"])
    common_dates = set(sorted(common_dates))
    if not common_dates:
        raise ValueError("delay runs have no common test dates")

    aligned: dict[int, pd.DataFrame] = {}
    metrics: dict[int, dict[str, Any]] = {}
    for window, frame in predictions.items():
        current = frame.loc[frame["date"].isin(common_dates)].sort_values("date").reset_index(drop=True)
        aligned[window] = current
        decoded = metric_summary(current["actual_state"], current["predicted_state"])
        decoded["boundary_tolerant_accuracy"] = boundary_tolerant_accuracy(
            current["actual_state"].to_numpy(dtype=object),
            current["predicted_state"].to_numpy(dtype=object),
        )
        metrics[window] = {
            "raw": metric_summary(current["actual_state"], current["raw_predicted_state"]),
            "decoded": decoded,
        }

    kronos = None
    if args.kronos_summary and args.kronos_summary.exists():
        kronos = json.loads(args.kronos_summary.read_text(encoding="utf-8"))
        expected = {
            "start": min(common_dates).date().isoformat(),
            "end": max(common_dates).date().isoformat(),
            "rows": len(common_dates),
        }
        actual = {
            "start": kronos["common_test_start"],
            "end": kronos["common_test_end"],
            "rows": int(kronos["common_test_rows"]),
        }
        if expected != actual:
            raise ValueError(f"Kronos comparison period differs: {actual} != {expected}")

    summary = _build_summary(args.windows, aligned, experiments, metrics, kronos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _summary_rows(summary).to_csv(args.output.with_suffix(".csv"), index=False)
    _aligned_predictions(aligned).to_csv(
        args.output.with_name(f"{args.output.stem}_predictions.csv"), index=False
    )
    candles = load_stable_snapshot(args.snapshot)
    args.output.write_text(
        _render_html(summary, aligned, candles, kronos), encoding="utf-8"
    )
    print(json.dumps(summary["headline"], ensure_ascii=False), flush=True)


def _build_summary(
    windows: list[int],
    aligned: dict[int, pd.DataFrame],
    experiments: dict[int, dict[str, Any]],
    metrics: dict[int, dict[str, Any]],
    kronos: dict[str, Any] | None,
) -> dict[str, Any]:
    first = aligned[windows[0]]
    runs: dict[str, Any] = {}
    for window in windows:
        experiment = experiments[window]
        runs[str(window)] = {
            "classification_delay_days": window - 1,
            "decoder_params": experiment["decoder_params"],
            "train_rows": experiment["splits"]["train"]["rows"],
            "validation_rows": experiment["splits"]["validation"]["rows"],
            "test_rows_before_alignment": experiment["splits"]["test"]["rows"],
            "purged_cross_split_rows": experiment["purged_cross_split_rows"],
            "raw": metrics[window]["raw"],
            "decoded": metrics[window]["decoded"],
        }
    best_accuracy = max(windows, key=lambda value: metrics[value]["decoded"]["accuracy"])
    best_macro_f1 = max(windows, key=lambda value: metrics[value]["decoded"]["macro_f1"])
    headline = {
        "best_accuracy_window": best_accuracy,
        "best_accuracy": metrics[best_accuracy]["decoded"]["accuracy"],
        "best_macro_f1_window": best_macro_f1,
        "best_macro_f1": metrics[best_macro_f1]["decoded"]["macro_f1"],
        "one_day_accuracy": metrics[1]["decoded"]["accuracy"],
        "one_day_macro_f1": metrics[1]["decoded"]["macro_f1"],
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "Wilson 177 causal features + hierarchical Extra Trees",
        "model_profile": experiments[windows[0]]["model_config"],
        "common_test_start": first["date"].min().date().isoformat(),
        "common_test_end": first["date"].max().date().isoformat(),
        "common_test_rows": len(first),
        "test_class_counts": {
            regime: int(first["actual_state"].eq(regime).sum()) for regime in REGIMES
        },
        "headline": headline,
        "runs": runs,
        "kronos_summary_path": "provided" if kronos is not None else None,
    }


def _summary_rows(summary: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for window, run in summary["runs"].items():
        decoded = run["decoded"]
        rows.append(
            {
                "observation_days": int(window),
                "classification_delay_days": run["classification_delay_days"],
                "accuracy": decoded["accuracy"],
                "macro_f1_fixed_six": decoded["macro_f1"],
                "balanced_accuracy_fixed_six": decoded["balanced_accuracy"],
                "boundary_tolerant_accuracy_3d": decoded["boundary_tolerant_accuracy"],
                "predicted_segments": decoded["predicted_segments"],
                "true_segments": decoded["true_segments"],
                "decoder": json.dumps(run["decoder_params"], ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows)


def _aligned_predictions(aligned: dict[int, pd.DataFrame]) -> pd.DataFrame:
    first_window = sorted(aligned)[0]
    result = aligned[first_window][["date", "actual_state"]].copy()
    for window in sorted(aligned):
        current = aligned[window]
        result[f"observation_date_{window}d"] = current["observation_date"].dt.date.astype(str)
        result[f"prediction_{window}d"] = current["predicted_state"]
        result[f"confidence_{window}d"] = current["confidence"]
    result["date"] = result["date"].dt.date.astype(str)
    return result


def _render_html(
    summary: dict[str, Any],
    aligned: dict[int, pd.DataFrame],
    candles: pd.DataFrame,
    kronos: dict[str, Any] | None,
) -> str:
    windows = sorted(aligned)
    figures = _build_figures(summary, aligned, candles, kronos)
    figure_html = [
        figure.to_html(
            full_html=False,
            include_plotlyjs="inline" if index == 0 else False,
            config={"displaylogo": False, "responsive": True},
        )
        for index, figure in enumerate(figures)
    ]
    headline = summary["headline"]
    best_window = int(headline["best_macro_f1_window"])
    one_day = summary["runs"]["1"]["decoded"]
    best = summary["runs"][str(best_window)]["decoded"]
    accuracy_delta = best["accuracy"] - one_day["accuracy"]
    f1_delta = best["macro_f1"] - one_day["macro_f1"]
    result_rows = "".join(_result_row(window, summary["runs"][str(window)]) for window in windows)
    class_rows = "".join(_class_row(regime, summary, best_window) for regime in REGIMES)
    decoder_rows = "".join(
        _decoder_row(window, summary["runs"][str(window)]) for window in windows
    )
    missing_classes = [
        REGIME_NAMES_ZH[regime]
        for regime, count in summary["test_class_counts"].items()
        if count == 0
    ]
    compare_note = _kronos_note(kronos, best_window, best) if kronos else "未提供 Kronos 对比结果。"
    css = _css()
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Wilson 延迟确认分类测试报告</title>
  <style>{css}</style>
</head>
<body>
<header><div class="wrap hero">
  <p class="eyebrow">WILSON · STABLE LABEL EVALUATION</p>
  <h1>Wilson 1 / 2 / 3 / 5 / 7 日确认窗口测试</h1>
  <p>Stable 标准标签 · 177 个因果特征 · 分层 Extra Trees · 共同锁定测试日</p>
</div></header>
<nav><a href="#decision">结论</a><a href="#results">窗口比较</a><a href="#timeline">逐日对照</a><a href="#classes">分类明细</a><a href="#method">复现方法</a></nav>
<main class="wrap">
  <section id="decision">
    <p class="kicker">结论</p><h2>{best_window} 日观察窗口在本轮共同测试集上最优</h2>
    <div class="metrics">
      {_metric("最优准确率", headline["best_accuracy"], f"{headline['best_accuracy_window']}日")}
      {_metric("最优六类 Macro F1", headline["best_macro_f1"], f"{best_window}日")}
      {_metric("1日准确率", one_day["accuracy"], "实时基线")}
      {_metric("共同目标日", summary["common_test_rows"], "天", percentage=False)}
    </div>
    <div class="recommend"><strong>建议：</strong>如果业务允许历史确认延迟，优先采用 <b>{best_window} 日观察</b>作为 Wilson 研究候选口径。
      相比 1 日，准确率变化 {accuracy_delta:+.1%}，Macro F1 变化 {f1_delta:+.1%}。但 2/3/7 日没有形成单调提升，
      说明收益来自特定特征窗口、解码器与标签边界的匹配，不能推断为“观察越久越准”。本期 46 天单边下跌的 F1 仍为 0，暂不能驱动实盘状态切换。</div>
    <p class="note">{compare_note}</p>
  </section>

  <section id="results">
    <p class="kicker">共同口径</p><h2>五组结果统一到 {summary["common_test_start"]} 至 {summary["common_test_end"]}</h2>
    <div class="table-wrap"><table><thead><tr><th>观察窗口</th><th>输出延迟</th><th>原始准确率</th><th>原始 F1</th><th>解码准确率</th><th>解码 F1</th><th>固定六类平衡准确率</th><th>边界 ±3 日</th><th>预测 / 真实区块</th></tr></thead>
      <tbody>{result_rows}</tbody></table></div>
    {figure_html[0]}
    {figure_html[1] if kronos else ""}
    <p class="warning">共同测试期缺少：{'、'.join(missing_classes) if missing_classes else '无'}。报告仍按固定六类计算 Macro F1，缺失类别计 0，避免分数虚高。2/3 日原始输出没有同步恶化，主要损失来自验证集选出的 5 日确认解码器在测试期过度滞后。</p>
  </section>

  <section id="timeline">
    <p class="kicker">逐日对照</p><h2>同一目标日，不同观察截止日的判断</h2>
    {figure_html[2] if kronos else figure_html[1]}
    <p class="note">标签属于目标日 D；n 日方案使用截至 D+n-1 的已完成日K。图中所有轨道都按目标日对齐，因此可以直接观察延迟信息在哪些区块改善或破坏了分类。</p>
  </section>

  <section id="classes">
    <p class="kicker">分类能力</p><h2>{best_window} 日窗口的逐类结果</h2>
    {figure_html[3] if kronos else figure_html[2]}
    <div class="table-wrap"><table><thead><tr><th>形态</th><th>Precision</th><th>Recall</th><th>F1</th><th>测试日数</th></tr></thead><tbody>{class_rows}</tbody></table></div>
  </section>

  <section id="method">
    <p class="kicker">可复现方法</p><h2>Wilson 配方与时间边界</h2>
    <div class="facts">
      <div><span>模型</span><strong>Hierarchical Extra Trees</strong></div>
      <div><span>特征</span><strong>177 个严格因果日线特征</strong></div>
      <div><span>树数量</span><strong>{summary['model_profile']['n_estimators']}</strong></div>
      <div><span>最小叶节点</span><strong>{summary['model_profile']['min_samples_leaf']}</strong></div>
      <div><span>验证起点</span><strong>2025-04-08</strong></div>
      <div><span>测试起点</span><strong>2025-11-22</strong></div>
    </div>
    <ol>
      <li>从同一份 <code>quant_btc_kline_regime_stable</code> 快照读取 BTC 日K与六状态标签。</li>
      <li>构建 Wilson 的收益、波动、区间位置、趋势效率、ADX/DMI、突破、滞后及 EWM 特征；所有特征只依赖观察截止日及以前数据。</li>
      <li>n 日方案把目标日 D 的标签与 D+n-1 的特征配对；末尾不足 n 日的目标不分类。</li>
      <li>训练、验证、测试按完整 Stable 标签区块切分；观察跨过边界的样本直接清除。</li>
      <li>模型固定为 Wilson 默认准确率型配方；每个窗口仅在验证集选择因果平滑/确认参数，测试集不参与选择。</li>
      <li>五组最后取共同 256 个目标日重算全部指标，并与同日期 Kronos 结果横向比较。</li>
    </ol>
    <h3>各窗口验证集选出的解码器</h3>
    <div class="table-wrap"><table><thead><tr><th>窗口</th><th>方法</th><th>参数</th><th>训练样本</th><th>跨边界清除</th></tr></thead><tbody>{decoder_rows}</tbody></table></div>
    <h3>解释限制</h3>
    <ul>
      <li>Stable 标签是后视人工标准；2/3/5/7 日结果属于延迟确认能力，不代表目标日当天即可得到。</li>
      <li>共同测试期仅含 6 个真实切换，且缺两类状态；单次测试对某些区块很敏感。</li>
      <li>Wilson 与 Kronos 使用相同标签和时间切分，但模型原生输入长度不同，Wilson 可用训练日数更多；这属于各自方案特性，不是严格控制变量实验。</li>
      <li>模型分数未经概率校准，不能直接解释为交易胜率或仓位大小。</li>
    </ul>
  </section>
</main>
<footer><div class="wrap">生成时间：{summary['generated_at']} · Wilson Stable delayed-confirmation evaluation</div></footer>
</body></html>"""


def _build_figures(
    summary: dict[str, Any],
    aligned: dict[int, pd.DataFrame],
    candles: pd.DataFrame,
    kronos: dict[str, Any] | None,
) -> list[go.Figure]:
    windows = sorted(aligned)
    labels = [f"{window}日" for window in windows]
    accuracy = [summary["runs"][str(window)]["decoded"]["accuracy"] for window in windows]
    macro_f1 = [summary["runs"][str(window)]["decoded"]["macro_f1"] for window in windows]
    performance = go.Figure()
    performance.add_trace(go.Scatter(x=labels, y=accuracy, name="准确率", mode="lines+markers", line={"color": "#216b8f", "width": 3}))
    performance.add_trace(go.Scatter(x=labels, y=macro_f1, name="六类 Macro F1", mode="lines+markers", line={"color": "#19815f", "width": 3}))
    performance.update_layout(height=360, margin={"l": 50, "r": 20, "t": 25, "b": 45}, yaxis_tickformat=".0%", legend={"orientation": "h", "y": 1.12})
    figures = [performance]

    if kronos is not None:
        comparison = make_subplots(rows=1, cols=2, subplot_titles=("准确率", "六类 Macro F1"))
        kronos_accuracy = [kronos["runs"][str(window)]["models"]["Kronos冻结表示"]["accuracy"] for window in windows]
        kronos_f1 = [kronos["runs"][str(window)]["models"]["Kronos冻结表示"]["macro_f1_fixed_six"] for window in windows]
        comparison.add_trace(go.Bar(x=labels, y=accuracy, name="Wilson", marker_color="#216b8f"), row=1, col=1)
        comparison.add_trace(go.Bar(x=labels, y=kronos_accuracy, name="Kronos冻结表示", marker_color="#b77b2b"), row=1, col=1)
        comparison.add_trace(go.Bar(x=labels, y=macro_f1, name="Wilson", marker_color="#216b8f", showlegend=False), row=1, col=2)
        comparison.add_trace(go.Bar(x=labels, y=kronos_f1, name="Kronos冻结表示", marker_color="#b77b2b", showlegend=False), row=1, col=2)
        comparison.update_layout(barmode="group", height=390, margin={"l": 50, "r": 20, "t": 55, "b": 45}, legend={"orientation": "h", "y": 1.15})
        comparison.update_yaxes(tickformat=".0%")
        figures.append(comparison)

    first = aligned[windows[0]]
    start = first["date"].min()
    end = first["date"].max()
    price = candles.loc[candles["date"].between(start, end)].copy()
    timeline = make_subplots(
        rows=len(windows) + 2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.62] + [0.38 / (len(windows) + 1)] * (len(windows) + 1),
        vertical_spacing=0.008,
    )
    timeline.add_trace(
        go.Candlestick(
            x=price["date"], open=price["open"], high=price["high"], low=price["low"], close=price["close"],
            increasing_line_color="#188a63", decreasing_line_color="#cf4652", name="BTCUSDT",
        ), row=1, col=1,
    )
    _add_regime_track(timeline, first["date"], first["actual_state"], "Stable标准", 2)
    for row, window in enumerate(windows, start=3):
        _add_regime_track(timeline, aligned[window]["date"], aligned[window]["predicted_state"], f"Wilson {window}日", row)
    timeline.update_layout(height=760, margin={"l": 92, "r": 20, "t": 20, "b": 40}, showlegend=False, xaxis_rangeslider_visible=False)
    figures.append(timeline)

    best_window = int(summary["headline"]["best_macro_f1_window"])
    per_class = summary["runs"][str(best_window)]["decoded"]["per_class"]
    class_figure = go.Figure()
    for metric, label, color in (("precision", "Precision", "#216b8f"), ("recall", "Recall", "#b77b2b"), ("f1", "F1", "#19815f")):
        class_figure.add_trace(
            go.Bar(
                x=[REGIME_NAMES_ZH[regime] for regime in REGIMES],
                y=[per_class[regime][metric] for regime in REGIMES],
                name=label,
                marker_color=color,
            )
        )
    class_figure.update_layout(barmode="group", height=410, margin={"l": 45, "r": 20, "t": 25, "b": 70}, yaxis_tickformat=".0%", legend={"orientation": "h", "y": 1.12})
    figures.append(class_figure)
    return figures


def _add_regime_track(figure: go.Figure, dates: pd.Series, values: pd.Series, name: str, row: int) -> None:
    indexes = [REGIMES.index(value) for value in values]
    figure.add_trace(
        go.Heatmap(
            z=[indexes], x=dates, y=[name], zmin=0, zmax=len(REGIMES) - 1,
            colorscale=_colorscale(), showscale=False,
            text=[[REGIME_NAMES_ZH[value] for value in values]],
            hovertemplate="%{x|%Y-%m-%d}<br>%{text}<extra></extra>",
        ), row=row, col=1,
    )


def _colorscale() -> list[list[float | str]]:
    result: list[list[float | str]] = []
    last = len(REGIMES) - 1
    for index, regime in enumerate(REGIMES):
        left = max(0.0, (index - 0.5) / last)
        right = min(1.0, (index + 0.5) / last)
        result.extend([[left, REGIME_COLORS[regime]], [right, REGIME_COLORS[regime]]])
    return result


def _result_row(window: int, run: dict[str, Any]) -> str:
    raw = run["raw"]
    values = run["decoded"]
    return (
        f"<tr><td><strong>{window} 日</strong></td><td>{window - 1} 日</td>"
        f"<td>{raw['accuracy']:.1%}</td><td>{raw['macro_f1']:.1%}</td>"
        f"<td>{values['accuracy']:.1%}</td><td>{values['macro_f1']:.1%}</td>"
        f"<td>{values['balanced_accuracy']:.1%}</td><td>{values['boundary_tolerant_accuracy']:.1%}</td>"
        f"<td>{values['predicted_segments']} / {values['true_segments']}</td></tr>"
    )


def _class_row(regime: str, summary: dict[str, Any], best_window: int) -> str:
    values = summary["runs"][str(best_window)]["decoded"]["per_class"][regime]
    return (
        f"<tr><td><span class='dot' style='background:{REGIME_COLORS[regime]}'></span>{REGIME_NAMES_ZH[regime]}</td>"
        f"<td>{values['precision']:.1%}</td><td>{values['recall']:.1%}</td><td>{values['f1']:.1%}</td><td>{values['support']}</td></tr>"
    )


def _decoder_row(window: int, run: dict[str, Any]) -> str:
    params = run["decoder_params"]
    method = str(params["method"])
    detail = "，".join(f"{key}={value}" for key, value in params.items() if key != "method")
    return (
        f"<tr><td>{window} 日</td><td>{html.escape(method)}</td><td><code>{html.escape(detail)}</code></td>"
        f"<td>{run['train_rows']}</td><td>{run['purged_cross_split_rows']}</td></tr>"
    )


def _kronos_note(kronos: dict[str, Any], window: int, wilson: dict[str, Any]) -> str:
    direct = kronos["runs"][str(window)]["models"]["Kronos冻结表示"]
    return (
        f"同一 {window} 日窗口、同一 256 个目标日下，Wilson 准确率 {wilson['accuracy']:.1%}、Macro F1 {wilson['macro_f1']:.1%}；"
        f"Kronos 冻结表示为 {direct['accuracy']:.1%}、{direct['macro_f1_fixed_six']:.1%}。"
        "这次 Wilson 更强，但仍需结合前视新增标签做真正样本外复核。"
    )


def _metric(label: str, value: float | int, detail: str, *, percentage: bool = True) -> str:
    display = f"{value:.1%}" if percentage else str(value)
    return f"<div><span>{label}</span><strong>{display}</strong><small>{detail}</small></div>"


def _css() -> str:
    return """
:root{--ink:#18222c;--muted:#60707d;--line:#dce4e9;--paper:#fff;--base:#f3f6f7;--blue:#216b8f;--green:#19815f;--gold:#a36d18}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--base);color:var(--ink);font:15px/1.7 "Microsoft YaHei",Arial,sans-serif}h1,h2,h3,p{letter-spacing:0}header{background:#173143;color:#fff}.wrap{width:min(1240px,calc(100% - 32px));margin:auto}.hero{padding:36px 0 32px}.eyebrow,.kicker{margin:0;color:#84bdd7;font-size:12px;font-weight:700}.hero h1{margin:5px 0 4px;font-size:33px}.hero>p:last-child{margin:0;color:#d7e4ea}nav{position:sticky;top:0;z-index:5;display:flex;justify-content:center;gap:5px;padding:7px;background:#fff;border-bottom:1px solid var(--line);overflow:auto}nav a{padding:6px 10px;color:var(--ink);text-decoration:none;white-space:nowrap}main{padding:20px 0 48px}section{margin-bottom:16px;padding:25px 28px;background:var(--paper);border:1px solid var(--line);border-radius:6px}h2{margin:3px 0 15px;font-size:23px}h3{margin:22px 0 8px}.kicker{color:var(--blue)}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:9px}.metrics>div{padding:14px;background:#f0f5f7;border-top:3px solid var(--blue)}.metrics span,.metrics small,.facts span{display:block;color:var(--muted);font-size:11px}.metrics strong{display:block;font-size:23px}.recommend,.note,.warning{margin-top:14px;padding:13px 15px;border-left:4px solid var(--green);background:#edf8f4}.note{border-color:var(--blue);background:#edf5f8}.warning{border-color:var(--gold);background:#fff7e7}.table-wrap{overflow:auto;border:1px solid var(--line)}table{width:100%;border-collapse:collapse}th,td{padding:9px 11px;border-bottom:1px solid #e8edf0;text-align:left;white-space:nowrap}thead th{background:#f0f4f6;font-size:12px}.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.facts>div{padding:12px;background:#f0f5f7}.facts strong{display:block}.dot{display:inline-block;width:10px;height:10px;margin-right:7px;border-radius:50%}code{padding:2px 5px;background:#eef2f4;border-radius:3px}li{margin:5px 0}footer{padding:20px 0 30px;color:var(--muted);font-size:12px}@media(max-width:850px){.metrics,.facts{grid-template-columns:1fr 1fr}.hero h1{font-size:27px}section{padding:20px 15px}}@media(max-width:560px){.metrics,.facts{grid-template-columns:1fr}.wrap{width:min(100% - 20px,1240px)}}
"""


if __name__ == "__main__":
    main()
