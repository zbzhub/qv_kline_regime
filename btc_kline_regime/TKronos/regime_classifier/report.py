from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .constants import REGIME_COLORS, REGIME_LABELS, REGIME_NAMES_ZH


def write_html_report(
    path: Path,
    *,
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    experiment: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figures = _build_figures(frame, predictions, experiment)
    figure_html = []
    for index, figure in enumerate(figures):
        figure_html.append(
            figure.to_html(
                full_html=False,
                include_plotlyjs="inline" if index == 0 else False,
                config={"displaylogo": False, "responsive": True},
            )
        )
    selected = experiment["selected_model"]
    selected_result = experiment["models"][selected]
    raw = selected_result["test_raw"]
    decoded = selected_result["test_decoded"]
    latest = predictions.iloc[-1]
    observation_days = int(experiment.get("observation_days", 1))
    direct_kronos = experiment["models"]["Kronos冻结表示"]["test_decoded"]
    direct_latest = experiment["latest_predictions"]["Kronos冻结表示"]
    class_rows = "".join(
        _class_metric_row(label, decoded["class_report"][label]) for label in REGIME_LABELS
    )
    model_rows = "".join(
        _model_row(name, values, selected) for name, values in experiment["models"].items()
    )
    split_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{values['start']}</td><td>{values['end']}</td>"
        f"<td>{values['rows']}</td><td>{values['segments']}</td></tr>"
        for name, values in experiment["splits"].items()
    )
    missing_test_classes = [
        REGIME_NAMES_ZH[label]
        for label, count in experiment["test_class_counts"].items()
        if count == 0
    ]
    missing_note = "、".join(missing_test_classes) if missing_test_classes else "无"
    css = _css()
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kronos BTC K线形态分类测试报告</title>
  <style>{css}</style>
</head>
<body>
<header>
  <div class="wrap hero">
    <p class="eyebrow">KRONOS · CAUSAL REGIME CLASSIFICATION</p>
    <h1>Kronos BTC 日K形态分类测试报告</h1>
    <p>Stable 标准标签 · {observation_days}日延迟确认 · 完整形态区块时间切分 · GPU 特征提取</p>
  </div>
</header>
<nav>
  <a href="#decision">结论</a><a href="#results">测试结果</a><a href="#timeline">逐日对照</a>
  <a href="#classes">分类明细</a><a href="#method">方法与限制</a>
</nav>
<main class="wrap">
  <section id="decision">
    <p class="kicker">结论</p>
    <h2>当前版本适合作为研究基线，暂不建议直接驱动实盘切换</h2>
    <div class="metric-grid four">
      {_metric("锁定测试准确率", decoded['accuracy'])}
      {_metric("六分类 Macro F1", decoded['macro_f1_fixed_six'])}
      {_metric("平衡准确率", decoded['balanced_accuracy'])}
      {_metric("边界±3日容忍准确率", selected_result['boundary_tolerant_accuracy'])}
    </div>
    <div class="callout">
      <strong>最新目标日：{latest['date']} · 观察截止日：{latest['observation_date']}</strong>
      实际为“{REGIME_NAMES_ZH[latest['actual_state']]}”。直接 Kronos 分类头判断为“{REGIME_NAMES_ZH[direct_latest['state']]}”
      （分数 {direct_latest['confidence']:.1%}）；最终保守选定的“{selected}”判断为“{REGIME_NAMES_ZH[latest['predicted_state']]}”
      （分数 {latest['confidence']:.1%}）。两者都没有使用当天标签训练。
    </div>
    <p class="note">直接 Kronos 分类头在锁定测试期达到 {direct_kronos['accuracy']:.1%} 准确率、
      {direct_kronos['macro_f1_fixed_six']:.1%} 六分类 Macro F1，未超过传统因果特征基线。
      Kronos 方案需在验证集至少提升 {experiment['selection_guard_macro_f1']:.0%} 才替换基线，本轮未达到。</p>
  </section>

  <section id="results">
    <p class="kicker">模型比较</p><h2>三条技术路线使用同一训练、验证和锁定测试区间</h2>
    <div class="table-wrap"><table><thead><tr><th>方案</th><th>验证 Macro F1</th><th>测试准确率</th>
      <th>测试 Macro F1</th><th>预测切换次数</th><th>结论</th></tr></thead><tbody>{model_rows}</tbody></table></div>
    {figure_html[0]}
    <p class="note">模型选择只看验证集，锁定测试集不参与参数选择。原始预测与因果平滑预测均保留在 CSV 中。</p>
  </section>

  <section id="timeline">
    <p class="kicker">逐日对照</p><h2>BTC 日K、Stable 标签与模型预测</h2>
    {figure_html[1]}
  </section>

  <section id="classes">
    <p class="kicker">分类明细</p><h2>混淆矩阵与每类表现</h2>
    <div class="chart-pair">{figure_html[2]}{figure_html[3]}</div>
    <div class="table-wrap"><table><thead><tr><th>形态</th><th>Precision</th><th>Recall</th><th>F1</th><th>测试样本</th></tr></thead>
      <tbody>{class_rows}</tbody></table></div>
    <p class="warning">锁定测试集缺失的类别：{missing_note}。缺失类别按 F1=0 纳入固定六分类 Macro F1，避免结果被高估。</p>
  </section>

  <section id="method">
    <p class="kicker">可复现方法</p><h2>数据、特征、切分和计算边界</h2>
    <div class="facts">
      <div><span>数据源</span><strong>{html.escape(experiment['data_source'])}</strong></div>
      <div><span>数据覆盖</span><strong>{experiment['first_date']} 至 {experiment['last_date']}</strong></div>
      <div><span>样本与区块</span><strong>{experiment['rows']} 日 / {experiment['segments']} 区块</strong></div>
      <div><span>Kronos 主干</span><strong>{experiment['kronos']['model_id']}</strong></div>
      <div><span>观察窗口</span><strong>{experiment['lookback']} 根已完成日K</strong></div>
      <div><span>延迟确认</span><strong>观察 {observation_days} 日，延迟 {experiment['classification_delay_days']} 日输出</strong></div>
      <div><span>运行设备</span><strong>{html.escape(experiment['gpu_name'] or experiment['kronos']['device'])}</strong></div>
    </div>
    <h3>时间切分</h3>
    <div class="table-wrap"><table><thead><tr><th>数据集</th><th>开始</th><th>结束</th><th>样本</th><th>区块</th></tr></thead>
      <tbody>{split_rows}</tbody></table></div>
    <h3>计算过程</h3>
    <ol>
      <li>从 <code>quant_btc_kline_regime_stable</code> 获取 BTCUSDT 日K和六状态标准标签。</li>
      <li>标签属于目标日 D；模型等待至 D+{experiment['classification_delay_days']}，再使用截至该日的最近 {experiment['lookback']} 根K线进行分类。</li>
      <li>每个样本不使用观察截止日之后的数据；训练、验证、测试边界附近不能完整观察的 {experiment['purged_cross_split_rows']} 条样本已清除。</li>
      <li>Kronos-small 与 Tokenizer 按固定 revision 加载并冻结，在 GPU 上提取最后1/5/20/60/120/240日的多尺度表示。</li>
      <li>比较传统因果特征、Kronos 表示、两者融合，验证集选择正则强度和因果平滑参数。</li>
      <li>按完整标签区块切分，测试期在模型和参数锁定后一次性评分。</li>
    </ol>
    <h3>需要正视的限制</h3>
    <ul>
      <li>Stable 标签来自完整历史图形；延迟模型最多只多看 {experiment['classification_delay_days']} 天，拐点附近仍可能存在信息差。</li>
      <li>该实验允许查看目标日之后 {experiment['classification_delay_days']} 天，因此结果适合历史标签确认，不等同于目标日实时判断。</li>
      <li>数据末尾不足 {observation_days} 日的目标不分类，本次自然跳过最后 {experiment['unclassified_tail_rows']} 日。</li>
      <li>仅有 {experiment['segments']} 个独立区块，单边形态样本少；日样本数量不能等同于独立样本数量。</li>
      <li>Kronos 预训练数据截止时间未公开，历史测试可能存在基础模型预训练覆盖风险；本报告明确记录模型 revision。</li>
      <li>“置信分数”是分类器相对分数，尚未做概率校准，不应解释为交易胜率。</li>
    </ul>
    <h3>建议的下一步</h3>
    <ol>
      <li>优先补充独立形态区块，而不只是增加相邻日期；当前单边上涨仅 {experiment['all_class_counts']['UNILATERAL_UP']} 日，且集中在早期少数区块。</li>
      <li>把任务拆成“是否发生拐点”和“区块属于哪类形态”两层，Kronos 表示用于区块级分类，传统因果特征负责当日确认。</li>
      <li>积累前视人工标签：标注者只能看到观察日及以前K线，专门衡量模型与真实在线判断之间的差距。</li>
      <li>样本区块充足后再尝试 LoRA 或解冻最后一层；当前 42 个区块不足以支撑主干微调。</li>
    </ol>
  </section>
</main>
<footer><div class="wrap">生成时间：{experiment['generated_at']} · 运行 ID：{experiment['run_id']}</div></footer>
</body></html>"""
    path.write_text(document, encoding="utf-8")


def _build_figures(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    experiment: dict[str, Any],
) -> list[go.Figure]:
    model_names = list(experiment["models"])
    comparison = go.Figure()
    comparison.add_bar(
        name="准确率",
        x=model_names,
        y=[experiment["models"][name]["test_decoded"]["accuracy"] for name in model_names],
        marker_color="#2a6f97",
    )
    comparison.add_bar(
        name="Macro F1",
        x=model_names,
        y=[
            experiment["models"][name]["test_decoded"]["macro_f1_fixed_six"]
            for name in model_names
        ],
        marker_color="#2d936c",
    )
    comparison.update_layout(
        barmode="group", height=340, margin=dict(l=35, r=20, t=20, b=50), yaxis_tickformat=".0%"
    )

    test_frame = frame.loc[frame["date"].isin(pd.to_datetime(predictions["date"], utc=True))]
    state_number = {label: index for index, label in enumerate(REGIME_LABELS)}
    timeline = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.76, 0.12, 0.12],
        vertical_spacing=0.025,
    )
    timeline.add_trace(
        go.Candlestick(
            x=test_frame["date"],
            open=test_frame["open"],
            high=test_frame["high"],
            low=test_frame["low"],
            close=test_frame["close"],
            name="BTCUSDT",
            increasing_line_color="#1a936f",
            decreasing_line_color="#d64550",
        ),
        row=1,
        col=1,
    )
    colorscale = _discrete_colorscale()
    actual = [state_number[value] for value in predictions["actual_state"]]
    predicted = [state_number[value] for value in predictions["predicted_state"]]
    timeline.add_trace(
        go.Heatmap(
            z=[actual],
            x=predictions["date"],
            y=["Stable标准"],
            colorscale=colorscale,
            zmin=0,
            zmax=5,
            showscale=False,
            text=[[REGIME_NAMES_ZH[value] for value in predictions["actual_state"]]],
            hovertemplate="%{x}<br>%{text}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    timeline.add_trace(
        go.Heatmap(
            z=[predicted],
            x=predictions["date"],
            y=["选定模型预测"],
            colorscale=colorscale,
            zmin=0,
            zmax=5,
            showscale=False,
            text=[[REGIME_NAMES_ZH[value] for value in predictions["predicted_state"]]],
            hovertemplate="%{x}<br>%{text}<br>分数 %{customdata:.1%}<extra></extra>",
            customdata=[predictions["confidence"].to_list()],
        ),
        row=3,
        col=1,
    )
    timeline.update_layout(
        height=670,
        margin=dict(l=70, r=20, t=20, b=40),
        xaxis_rangeslider_visible=False,
        showlegend=False,
    )

    selected = experiment["selected_model"]
    confusion = np.asarray(experiment["models"][selected]["test_decoded"]["confusion_matrix"])
    short_names = [REGIME_NAMES_ZH[label] for label in REGIME_LABELS]
    confusion_figure = go.Figure(
        go.Heatmap(
            z=confusion,
            x=short_names,
            y=short_names,
            colorscale=[[0, "#f4f7f9"], [1, "#2a6f97"]],
            text=confusion,
            texttemplate="%{text}",
            hovertemplate="实际 %{y}<br>预测 %{x}<br>%{z}日<extra></extra>",
        )
    )
    confusion_figure.update_layout(
        height=410,
        margin=dict(l=80, r=20, t=25, b=80),
        xaxis_title="预测",
        yaxis_title="实际",
    )

    class_report = experiment["models"][selected]["test_decoded"]["class_report"]
    class_figure = go.Figure()
    class_figure.add_bar(
        name="Precision", x=short_names, y=[class_report[label]["precision"] for label in REGIME_LABELS]
    )
    class_figure.add_bar(
        name="Recall", x=short_names, y=[class_report[label]["recall"] for label in REGIME_LABELS]
    )
    class_figure.add_bar(
        name="F1", x=short_names, y=[class_report[label]["f1-score"] for label in REGIME_LABELS]
    )
    class_figure.update_layout(
        barmode="group", height=410, margin=dict(l=40, r=20, t=25, b=80), yaxis_tickformat=".0%"
    )
    return [comparison, timeline, confusion_figure, class_figure]


def _metric(label: str, value: float) -> str:
    return f'<div><span>{label}</span><strong>{value:.1%}</strong></div>'


def _class_metric_row(label: str, values: dict[str, float]) -> str:
    return (
        f"<tr><td><span class='dot' style='background:{REGIME_COLORS[label]}'></span>"
        f"{REGIME_NAMES_ZH[label]}</td><td>{values['precision']:.1%}</td>"
        f"<td>{values['recall']:.1%}</td><td>{values['f1-score']:.1%}</td>"
        f"<td>{int(values['support'])}</td></tr>"
    )


def _model_row(name: str, values: dict[str, Any], selected: str) -> str:
    conclusion = "验证集最优" if name == selected else "对照"
    return (
        f"<tr><td><strong>{html.escape(name)}</strong></td>"
        f"<td>{values['validation_decoded']['macro_f1_fixed_six']:.1%}</td>"
        f"<td>{values['test_decoded']['accuracy']:.1%}</td>"
        f"<td>{values['test_decoded']['macro_f1_fixed_six']:.1%}</td>"
        f"<td>{values['test_decoded']['switch_count']}</td><td>{conclusion}</td></tr>"
    )


def _discrete_colorscale() -> list[list[float | str]]:
    result: list[list[float | str]] = []
    for index, label in enumerate(REGIME_LABELS):
        left = max(0.0, (index - 0.5) / 5)
        right = min(1.0, (index + 0.5) / 5)
        result.extend([[left, REGIME_COLORS[label]], [right, REGIME_COLORS[label]]])
    return result


def _css() -> str:
    return """
:root{--ink:#17212b;--muted:#5f6b78;--line:#dfe5ea;--paper:#fff;--base:#f3f6f8;--blue:#2a6f97;--green:#167a5a;--gold:#b07a11}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--base);color:var(--ink);font:15px/1.7 "Microsoft YaHei",Arial,sans-serif}h1,h2,h3,p{letter-spacing:0}header{background:#152b3c;color:#fff}.wrap{width:min(1240px,calc(100% - 32px));margin:auto}.hero{padding:38px 0 34px}.eyebrow,.kicker{margin:0;color:#86b9d5;font-size:12px;font-weight:700}.hero h1{margin:6px 0 4px;font-size:34px}.hero>p:last-child{margin:0;color:#d5e0e7}nav{position:sticky;top:0;z-index:4;display:flex;justify-content:center;gap:4px;padding:7px;background:#fff;border-bottom:1px solid var(--line);overflow:auto}nav a{padding:6px 10px;color:var(--ink);text-decoration:none;white-space:nowrap}main{padding:20px 0 48px}section{margin-bottom:16px;padding:25px 28px;background:var(--paper);border:1px solid var(--line);border-radius:6px}h2{margin:3px 0 15px;font-size:23px}h3{margin:22px 0 8px}.kicker{color:var(--blue)}.metric-grid{display:grid;gap:9px}.metric-grid.four{grid-template-columns:repeat(4,1fr)}.metric-grid>div{padding:14px;background:#f2f6f8;border-top:3px solid var(--blue)}.metric-grid span,.facts span{display:block;color:var(--muted);font-size:11px}.metric-grid strong{font-size:23px}.callout,.note,.warning{margin-top:14px;padding:13px 15px;border-left:4px solid var(--green);background:#edf8f4}.callout strong{display:block}.note{border-color:var(--blue);background:#eef5f9}.warning{border-color:var(--gold);background:#fff7e5}.table-wrap{overflow:auto;border:1px solid var(--line)}table{width:100%;border-collapse:collapse}th,td{padding:9px 11px;border-bottom:1px solid #e8edf1;text-align:left;white-space:nowrap}thead th{background:#f1f5f7;font-size:12px}.chart-pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.facts>div{min-width:0;padding:12px;background:#f2f6f8}.facts strong{display:block;overflow-wrap:anywhere}.dot{display:inline-block;width:10px;height:10px;margin-right:7px;border-radius:50%}code{padding:2px 5px;background:#eef2f4;border-radius:3px}li{margin:5px 0}footer{padding:20px 0 30px;color:var(--muted);font-size:12px}@media(max-width:820px){.metric-grid.four,.facts,.chart-pair{grid-template-columns:1fr 1fr}.hero h1{font-size:28px}section{padding:20px 15px}}@media(max-width:560px){.metric-grid.four,.facts,.chart-pair{grid-template-columns:1fr}.wrap{width:min(100% - 20px,1240px)}}
"""
