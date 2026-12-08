from __future__ import annotations

# ruff: noqa: E501
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STATE_TEXT = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}
STATE_COLORS = ["#16835d", "#60a561", "#3e78b2", "#d19a2a", "#d06c67", "#b93645"]


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _table(frame: pd.DataFrame, columns: list[tuple[str, str]], *, limit: int | None = None) -> str:
    shown = frame.head(limit) if limit else frame
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    rows = []
    for _, row in shown.iterrows():
        cells = "".join(f"<td>{html.escape(str(row[key]))}</td>" for key, _ in columns)
        rows.append(f"<tr>{cells}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _plot_div(figure: Any, *, include_plotlyjs: bool) -> str:
    import plotly.io as pio

    return pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs="inline" if include_plotlyjs else False,
        config={"displaylogo": False, "responsive": True},
    )


def _discrete_colorscale() -> list[list[Any]]:
    scale: list[list[Any]] = []
    for index, color in enumerate(STATE_COLORS):
        start = index / len(STATE_COLORS)
        end = (index + 1) / len(STATE_COLORS)
        scale.extend([[start, color], [end, color]])
    return scale


def build_html_report(context: dict[str, Any], output_path: str | Path) -> Path:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    classes: list[str] = context["classes"]
    label_name = str(context.get("label_name", "V7"))
    experiments: pd.DataFrame = context["experiments"].copy()
    predictions: pd.DataFrame = context["predictions"].copy()
    per_class: pd.DataFrame = context["per_class"].copy()
    quarterly: pd.DataFrame = context["quarterly"].copy()
    confusion = np.asarray(context["confusion"], dtype=int)
    summary = context["summary"]
    run_meta = context["run_meta"]
    feature_importance = context["feature_importance"]
    report_subtitle = str(
        context.get(
            "report_subtitle",
            "严格按时间前80%训练、后20%测试 · 仅使用截至当日可获得的K线派生特征",
        )
    )

    ranked = experiments.sort_values(
        ["validation_macro_f1_mean", "validation_macro_f1_std"],
        ascending=[False, True],
    ).head(24)
    ranked = ranked.sort_values("validation_macro_f1_mean")
    ranking_figure = px.bar(
        ranked,
        x="validation_macro_f1_mean",
        y="display_name",
        orientation="h",
        color="model_family",
        labels={
            "validation_macro_f1_mean": "时序验证 Macro F1",
            "display_name": "实验",
            "model_family": "模型",
        },
        color_discrete_sequence=["#3e78b2", "#16835d", "#d19a2a", "#b93645", "#7656a8"],
    )
    ranking_figure.update_layout(
        height=max(560, len(ranked) * 25),
        margin=dict(l=18, r=18, t=18, b=40),
        paper_bgcolor="#fff",
        plot_bgcolor="#fff",
        legend=dict(orientation="h", y=1.04),
    )
    ranking_figure.update_xaxes(tickformat=".0%", gridcolor="#e8edf3")

    normalized_confusion = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    confusion_figure = go.Figure(
        go.Heatmap(
            z=normalized_confusion,
            x=[STATE_TEXT[item] for item in classes],
            y=[STATE_TEXT[item] for item in classes],
            colorscale="Blues",
            zmin=0,
            zmax=1,
            text=np.vectorize(lambda value: f"{value:.1%}")(normalized_confusion),
            texttemplate="%{text}",
            hovertemplate="真实 %{y}<br>预测 %{x}<br>比例 %{z:.2%}<extra></extra>",
        )
    )
    confusion_figure.update_layout(
        height=510,
        margin=dict(l=85, r=20, t=18, b=80),
        xaxis_title="预测形态",
        yaxis_title="真实形态",
        paper_bgcolor="#fff",
    )

    timeline = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.72, 0.14, 0.14],
    )
    timeline.add_trace(
        go.Scatter(
            x=predictions["timestamp"],
            y=predictions["close"],
            mode="lines",
            line=dict(color="#172033", width=1.4),
            name="BTC收盘价",
            hovertemplate="%{x|%Y-%m-%d}<br>$%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    colorscale = _discrete_colorscale()
    for row, field, label in (
        (2, "true_index", f"{label_name}真实"),
        (3, "pred_index", "模型预测"),
    ):
        timeline.add_trace(
            go.Heatmap(
                x=predictions["timestamp"],
                y=[label],
                z=[predictions[field].to_numpy()],
                zmin=-0.5,
                zmax=len(classes) - 0.5,
                colorscale=colorscale,
                showscale=False,
                customdata=[
                    [STATE_TEXT[classes[int(value)]] for value in predictions[field].to_numpy()]
                ],
                hovertemplate="%{x|%Y-%m-%d}<br>%{customdata}<extra></extra>",
            ),
            row=row,
            col=1,
        )
    timeline.update_yaxes(type="log", tickprefix="$", row=1, col=1)
    timeline.update_layout(
        height=620,
        margin=dict(l=70, r=24, t=18, b=45),
        paper_bgcolor="#fff",
        plot_bgcolor="#fff",
        showlegend=False,
        hovermode="x unified",
    )
    timeline.update_xaxes(gridcolor="#e8edf3")

    quarterly_figure = go.Figure()
    quarterly_figure.add_trace(
        go.Bar(
            x=quarterly["quarter"],
            y=quarterly["accuracy"],
            name="准确率",
            marker_color="#3e78b2",
        )
    )
    quarterly_figure.add_trace(
        go.Scatter(
            x=quarterly["quarter"],
            y=quarterly["macro_f1_observed"],
            mode="lines+markers",
            name="当季已出现类别 Macro F1",
            line=dict(color="#b93645", width=2),
        )
    )
    quarterly_figure.update_layout(
        height=390,
        margin=dict(l=45, r=20, t=18, b=50),
        paper_bgcolor="#fff",
        plot_bgcolor="#fff",
        yaxis=dict(tickformat=".0%", range=[0, 1], gridcolor="#e8edf3"),
        legend=dict(orientation="h", y=1.05),
    )

    importance_frame = pd.DataFrame(feature_importance[:30], columns=["feature", "importance"])
    if importance_frame.empty:
        importance_frame = pd.DataFrame(
            [("当前模型不提供重要性", 0.0)], columns=["feature", "importance"]
        )
    importance_figure = px.bar(
        importance_frame.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        labels={"importance": "归一化重要性", "feature": "特征"},
        color_discrete_sequence=["#16835d"],
    )
    importance_figure.update_layout(
        height=670,
        margin=dict(l=18, r=20, t=18, b=45),
        paper_bgcolor="#fff",
        plot_bgcolor="#fff",
    )
    importance_figure.update_xaxes(gridcolor="#e8edf3")

    per_class_display = per_class.copy()
    per_class_display["形态"] = per_class_display["class"].map(STATE_TEXT)
    for field in ("precision", "recall", "f1"):
        per_class_display[field] = per_class_display[field].map(_pct)
    per_class_display["support"] = per_class_display["support"].astype(int)

    top_experiments = experiments.sort_values(
        ["validation_macro_f1_mean", "validation_macro_f1_std"],
        ascending=[False, True],
    ).head(20)
    experiment_display = top_experiments.copy()
    experiment_display["验证Macro F1"] = experiment_display["validation_macro_f1_mean"].map(_pct)
    experiment_display["折间波动"] = experiment_display["validation_macro_f1_std"].map(_pct)
    experiment_display["验证准确率"] = experiment_display["validation_accuracy_mean"].map(_pct)
    experiment_display["平滑"] = experiment_display.apply(
        lambda row: (
            f"{row['decoder']} / EMA {row['ema_alpha']:.2f} / "
            f"Markov {row['transition_weight']:.2f} / "
            f"确认 {int(row['confirmation_days'])}天"
        ),
        axis=1,
    )

    errors = predictions.loc[~predictions["correct"]].copy()
    errors = errors.sort_values("confidence", ascending=False).head(30)
    errors["日期"] = errors["timestamp"].dt.strftime("%Y-%m-%d")
    errors["真实"] = errors["true_state"].map(STATE_TEXT)
    errors["预测"] = errors["pred_state"].map(STATE_TEXT)
    errors["置信度"] = errors["confidence"].map(_pct)
    errors["距边界"] = errors["boundary_distance"].map(lambda value: f"{int(value)}天")

    absent = [STATE_TEXT[item] for item in summary["test_absent_classes"]]
    absent_notice = "、".join(absent) if absent else "无"
    metric_cards = [
        ("测试准确率", _pct(summary["test_accuracy"])),
        ("六类 Macro F1", _pct(summary["test_macro_f1"])),
        ("测试已出现类别 Macro F1", _pct(summary["test_macro_f1_observed"])),
        ("多数类基线准确率", _pct(summary["baseline_accuracy"])),
        ("验证 Macro F1", _pct(summary["validation_macro_f1"])),
        ("验证预测/真实区块比", f"{summary['validation_run_ratio']:.2f}"),
        ("预测区块 / 真实区块", f"{summary['predicted_runs']} / {summary['true_runs']}"),
    ]
    cards = "".join(
        f'<div class="metric"><span>{html.escape(label)}</span><strong>{html.escape(value)}</strong></div>'
        for label, value in metric_cards
    )

    metadata_json = html.escape(json.dumps(run_meta, ensure_ascii=False, indent=2))
    report = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>BTC {html.escape(label_name)} K线形态六分类训练报告</title>
  <style>
    :root{{--ink:#172033;--muted:#667085;--line:#d8e0e9;--base:#f3f6f9;--paper:#fff;--blue:#1456d9;--green:#087f5b;--red:#b93645}}
    *{{box-sizing:border-box}} body{{margin:0;background:var(--base);color:var(--ink);font:14px/1.55 "Microsoft YaHei",Arial,sans-serif}}
    header{{padding:22px 28px;background:#172033;color:#fff}} h1{{margin:0;font-size:24px;letter-spacing:0}} header p{{margin:7px 0 0;color:#cbd5e1}}
    main{{max-width:1500px;margin:0 auto;padding:20px}} section{{margin-bottom:18px;padding:20px;border:1px solid var(--line);border-radius:6px;background:var(--paper)}}
    h2{{margin:0 0 14px;font-size:18px}} h3{{margin:18px 0 10px;font-size:15px}} p{{margin:8px 0}} .muted{{color:var(--muted)}}
    .metrics{{display:grid;grid-template-columns:repeat(6,minmax(130px,1fr));gap:10px}} .metric{{padding:13px;border-left:3px solid var(--blue);background:#f6f8fb}}
    .metric span{{display:block;color:var(--muted);font-size:12px}} .metric strong{{display:block;margin-top:4px;font-size:20px}}
    .notice{{padding:12px 14px;border-left:4px solid #d19a2a;background:#fff8e6}} .good{{border-color:var(--green);background:#effaf6}}
    .grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}} .table-wrap{{overflow:auto;border:1px solid var(--line)}} table{{width:100%;border-collapse:collapse;white-space:nowrap}}
    th,td{{padding:8px 10px;border-bottom:1px solid #e8edf3;text-align:left}} th{{position:sticky;top:0;background:#f4f7fa;font-size:12px}} td{{font-size:12px}}
    code,pre{{font-family:Consolas,monospace}} pre{{overflow:auto;padding:13px;background:#f4f7fa;font-size:12px}} .chart{{min-width:0}}
    ul{{padding-left:20px}} li{{margin:5px 0}} @media(max-width:1000px){{.metrics{{grid-template-columns:repeat(2,1fr)}}.grid-2{{grid-template-columns:1fr}}}}
  </style>
</head>
<body>
<header><h1>BTC {html.escape(label_name)} K线形态六分类训练报告</h1><p>{html.escape(report_subtitle)}</p></header>
<main>
  <section>
    <h2>结论摘要</h2>
    <div class="metrics">{cards}</div>
    <p class="notice"><strong>测试覆盖提示：</strong>后20%测试区间没有“{absent_notice}”真实样本，因此六类Macro F1按缺失类别F1=0计算；“测试已出现类别Macro F1”更适合衡量该时间段，但不能替代未来六类验证。</p>
    <p class="notice good"><strong>推荐方案：</strong>{html.escape(summary["best_display_name"])}，使用 {summary["selected_feature_count"]} 个特征，因果解码为{summary["decoder"]}、EMA α={summary["ema_alpha"]:.2f}、Markov权重{summary["transition_weight"]:.2f}、切换确认{summary["confirmation_days"]}天。测试集相对多数类基线准确率提升 {_pct(summary["test_accuracy"] - summary["baseline_accuracy"])}。</p>
  </section>
  <section><h2>数据与验证边界</h2>
    <div class="grid-2"><div><h3>训练集</h3><p>{summary["train_start"]} 至 {summary["train_end"]}，{summary["train_rows"]}天，占完整标注的80%。</p></div><div><h3>测试集</h3><p>{summary["test_start"]} 至 {summary["test_end"]}，{summary["test_rows"]}天，占完整标注的20%，只在模型选择完成后评估一次。</p></div></div>
    <ul><li>标签来自{html.escape(label_name)}历史分段；原始K线从{summary["bars_start"]}开始，标签共{summary["sample_rows"]}天。</li><li>内部选择使用4折扩展窗口时序验证，每折训练与验证之间留5天空档。</li><li>解码器先满足验证预测/真实区块比0.50至2.00，再按Macro F1选优，防止用频繁切换换取表面准确率。</li><li>没有使用标签文件中的 segment_return、segment_r2、边界分数等后视字段；特征策略为{html.escape(summary["feature_policy"])}。</li><li>80/20切分点按日期固定，不根据测试成绩移动分界。</li></ul>
  </section>
  <section><h2>模型与特征组合比较</h2><div class="chart">{_plot_div(ranking_figure, include_plotlyjs=True)}</div>
    {_table(experiment_display, [("display_name", "实验"), ("验证Macro F1", "验证Macro F1"), ("折间波动", "折间波动"), ("验证准确率", "验证准确率"), ("平滑", "因果平滑")])}
  </section>
  <section><h2>独立测试集形态对照</h2><div class="chart">{_plot_div(timeline, include_plotlyjs=False)}</div></section>
  <section><h2>分类结果</h2><div class="grid-2"><div class="chart">{_plot_div(confusion_figure, include_plotlyjs=False)}</div><div>
    <h3>逐类指标</h3>{_table(per_class_display, [("形态", "形态"), ("precision", "精确率"), ("recall", "召回率"), ("f1", "F1"), ("support", "样本数")])}
    <p class="muted">靠近真实状态切换点3天内准确率：{_pct(summary["boundary_accuracy"])}；区块内部准确率：{_pct(summary["interior_accuracy"])}。这可以区分边界日期偏差和整段方向判断错误。</p>
  </div></div></section>
  <section><h2>时间稳定性</h2><div class="chart">{_plot_div(quarterly_figure, include_plotlyjs=False)}</div></section>
  <section><h2>最优模型特征重要性</h2><div class="chart">{_plot_div(importance_figure, include_plotlyjs=False)}</div><p class="muted">重要性用于解释模型依赖，不代表单个特征具有因果关系。</p></section>
  <section><h2>高置信度错误样本</h2>{_table(errors, [("日期", "日期"), ("真实", f"{label_name}真实"), ("预测", "模型预测"), ("置信度", "模型置信度"), ("距边界", "距最近真实切换")])}</section>
  <section><h2>落地建议</h2><ol><li>当前模型适合作为{html.escape(label_name)}标签的自动初筛器，不应直接替代人工定义；测试缺失的类别必须继续补充时间外验证。</li><li>上线推理必须复用同一特征代码、模型文件和因果平滑参数，不得使用未来K线重算历史状态。</li><li>建议持续积累后续盲标数据，以季度为单位监测逐类召回率、切换延迟和预测区块数量。</li><li>当前共{summary["sample_rows"]}条日线标签，树模型仍是主基线；只有在独立区块数量显著增加后再评估深度序列模型。</li></ol></section>
  <section><h2>复现信息</h2><pre>{metadata_json}</pre></section>
</main></body></html>"""
    output.write_text(report, encoding="utf-8")
    return output
