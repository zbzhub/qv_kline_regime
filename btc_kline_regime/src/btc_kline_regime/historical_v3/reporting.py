# ruff: noqa: E501

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

STATE_TEXT = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}
STATE_COLORS = {
    "UNILATERAL_UP": "#16835d",
    "CHOPPY_UP": "#72ad69",
    "NARROW_RANGE": "#4f86c6",
    "WIDE_RANGE": "#d6a33d",
    "CHOPPY_DOWN": "#d77870",
    "UNILATERAL_DOWN": "#b93645",
}
STATE_INDEX = {state: index for index, state in enumerate(STATE_TEXT)}


def build_v3_segmentation_report(
    bars: pd.DataFrame,
    daily: pd.DataFrame,
    segments: pd.DataFrame,
    metadata: dict[str, Any],
    output_path: str | Path,
) -> Path:
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    bars = bars.copy()
    daily = daily.copy()
    segments = segments.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    daily_time = "as_of_time" if "as_of_time" in daily else "timestamp"
    daily[daily_time] = pd.to_datetime(daily[daily_time], utc=True)
    segments["start_time"] = pd.to_datetime(segments["start_time"], utc=True)
    segments["end_time"] = pd.to_datetime(segments["end_time"], utc=True)
    visible_bars = bars.loc[bars["timestamp"].ge(daily[daily_time].iloc[0])].copy()

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.86, 0.14],
    )
    figure.add_trace(
        go.Candlestick(
            x=visible_bars["timestamp"],
            open=visible_bars["open"],
            high=visible_bars["high"],
            low=visible_bars["low"],
            close=visible_bars["close"],
            increasing_line_color="#16835d",
            decreasing_line_color="#b93645",
            name="BTC日K",
            hovertemplate="%{x|%Y-%m-%d}<br>开 %{open:,.2f}<br>高 %{high:,.2f}<br>低 %{low:,.2f}<br>收 %{close:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    states = daily["stable_state"].astype(str)
    figure.add_trace(
        go.Heatmap(
            x=daily[daily_time],
            y=["V3.4形态"],
            z=[[STATE_INDEX[state] for state in states]],
            zmin=-0.5,
            zmax=len(STATE_TEXT) - 0.5,
            colorscale=_discrete_colorscale(),
            showscale=False,
            customdata=[[STATE_TEXT[state] for state in states]],
            hovertemplate="%{x|%Y-%m-%d}<br>%{customdata}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    for segment in segments.itertuples(index=False):
        figure.add_vrect(
            x0=segment.start_time,
            x1=segment.end_time + pd.Timedelta(days=1),
            fillcolor=STATE_COLORS[segment.state],
            opacity=0.10,
            line_width=0,
            layer="below",
            row=1,
            col=1,
        )
    figure.update_yaxes(type="log", tickprefix="$", row=1, col=1)
    figure.update_xaxes(rangeslider_visible=False, gridcolor="#e7ecf2", row=1, col=1)
    figure.update_xaxes(
        rangeselector={
            "buttons": [
                {"count": 1, "label": "1年", "step": "year", "stepmode": "backward"},
                {"count": 3, "label": "3年", "step": "year", "stepmode": "backward"},
                {"count": 5, "label": "5年", "step": "year", "stepmode": "backward"},
                {"step": "all", "label": "全部"},
            ]
        },
        row=1,
        col=1,
    )
    figure.update_layout(
        height=720,
        margin={"l": 70, "r": 24, "t": 22, "b": 48},
        paper_bgcolor="#fff",
        plot_bgcolor="#fff",
        showlegend=False,
        hovermode="x unified",
    )
    chart = pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs="inline",
        config={"displaylogo": False, "responsive": True, "scrollZoom": True},
    )

    state_rows = []
    for state, label in STATE_TEXT.items():
        state_days = int(states.eq(state).sum())
        state_segments = int(segments["state"].eq(state).sum())
        durations = segments.loc[segments["state"].eq(state), "duration"].astype(int)
        median = "-" if durations.empty else f"{durations.median():.0f}天"
        state_rows.append(
            f"<tr><td><i style='background:{STATE_COLORS[state]}'></i>{label}</td><td>{state_days}</td><td>{state_days / len(daily):.1%}</td><td>{state_segments}</td><td>{median}</td></tr>"
        )

    years = daily.assign(year=daily[daily_time].dt.year)
    yearly_rows = []
    for year, frame in years.groupby("year", sort=True):
        runs = int(1 + frame["stable_state"].ne(frame["stable_state"].shift()).iloc[1:].sum())
        yearly_rows.append(
            f"<tr><td>{year}</td><td>{len(frame)}</td><td>{runs}</td><td>{frame['stable_state'].nunique()}</td><td>{STATE_TEXT[frame['stable_state'].mode().iloc[0]]}</td></tr>"
        )

    segment_rows = []
    for segment in segments.itertuples(index=False):
        segment_rows.append(
            "<tr>"
            f"<td>{int(segment.segment_id)}</td>"
            f"<td>{segment.start_time.date()}</td>"
            f"<td>{segment.end_time.date()}</td>"
            f"<td>{int(segment.duration)}</td>"
            f"<td><i style='background:{STATE_COLORS[segment.state]}'></i>{STATE_TEXT[segment.state]}</td>"
            f"<td>{float(segment.cumulative_return):.1%}</td>"
            f"<td>{float(segment.atr_move):.2f}</td>"
            f"<td>{float(segment.confidence):.1%}</td>"
            "</tr>"
        )

    join = metadata["join"]
    metric_cards = [
        ("标签天数", f"{len(daily):,}"),
        ("六状态区块", str(len(segments))),
        ("三方向大区块", str(metadata["macro_runs"])),
        ("中位持续期", f"{metadata['median_segment_days']:.0f}天"),
        ("平均年度切换", f"{metadata['switches_per_year']:.2f}"),
        ("最短区块", f"{metadata['minimum_segment_days']}天"),
    ]
    cards = "".join(
        f"<div><span>{label}</span><strong>{value}</strong></div>" for label, value in metric_cards
    )
    metadata_text = html.escape(json.dumps(metadata, ensure_ascii=False, indent=2))
    report = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC V3.4分层全历史形态报告</title><style>
:root{{--ink:#172033;--muted:#667085;--line:#d8e0e9;--base:#f3f6f9;--paper:#fff;--blue:#3e78b2;--green:#16835d;--gold:#d19a2a}}*{{box-sizing:border-box}}body{{margin:0;background:var(--base);color:var(--ink);font:14px/1.65 "Microsoft YaHei",Arial,sans-serif}}header{{padding:28px;background:#172033;color:#fff}}header>div,main{{max-width:1460px;margin:auto}}h1{{margin:0;font-size:26px;letter-spacing:0}}header p{{margin:6px 0 0;color:#cbd5e1}}main{{padding:20px}}section{{margin-bottom:18px;padding:20px 22px;border:1px solid var(--line);border-radius:6px;background:var(--paper)}}h2{{margin:0 0 13px;font-size:19px}}h3{{margin:18px 0 8px;font-size:15px}}p{{margin:7px 0}}.metrics{{display:grid;grid-template-columns:repeat(6,1fr);gap:9px}}.metrics>div{{padding:12px;border-left:3px solid var(--blue);background:#f5f7fa}}.metrics span{{display:block;color:var(--muted);font-size:11px}}.metrics strong{{display:block;font-size:20px}}.flow{{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}}.flow div{{padding:12px;background:#f5f7fa;text-align:center}}.flow b,.flow span{{display:block}}.flow span{{color:var(--muted);font-size:11px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.table-wrap{{max-height:560px;overflow:auto;border:1px solid var(--line)}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}th,td{{padding:8px 10px;border-bottom:1px solid #e8edf3;text-align:left}}th{{position:sticky;top:0;background:#f4f7fa;font-size:12px}}td{{font-size:12px}}td i{{display:inline-block;width:10px;height:10px;margin-right:7px}}.notice{{padding:12px 14px;border-left:4px solid var(--green);background:#eff9f5}}.source{{border-color:var(--gold);background:#fff8e8}}pre{{max-height:380px;overflow:auto;padding:13px;background:#f4f7fa;font:11px/1.5 Consolas,monospace}}@media(max-width:900px){{.metrics{{grid-template-columns:repeat(2,1fr)}}.flow,.grid{{grid-template-columns:1fr}}main{{padding:10px}}section{{padding:16px 13px}}}}
</style></head><body><header><div><h1>BTC V3.4分层全历史形态报告</h1><p>2016-01-01 至 {metadata["cutoff_date"]} · 全量后视分段 · 方向优先、强弱细分、状态延续</p></div></header><main>
<section><h2>结果概览</h2><div class="metrics">{cards}</div><p class="notice"><strong>当前结果：</strong>先稳定三方向大区块，再在区块内部细分六状态。相邻同状态自动合并，短暂夹心状态只有在合并后整体方向仍一致时才会被吸收；强位移短段会保留。</p></section>
<section><h2>完整历史与形态轨道</h2>{chart}<p class="notice source"><strong>数据拼接：</strong>2015-07-20起使用Coinbase BTC-USD作为暖机和早期历史，2020-01-01起使用Binance BTCUSDT；30日重叠中位尺度系数为{join["coinbase_scale_to_binance"]:.6f}，中位相对差{join["overlap_median_absolute_relative_difference"]:.3%}，拼接日隔夜变化{join["join_overnight_gap"]:.3%}。</p></section>
<section><h2>两层判断流程</h2><div class="flow"><div><b>1. 全量加载</b><span>允许右侧数据确认拐点</span></div><div><b>2. 候选边界</b><span>PELT + ATR ZigZag</span></div><div><b>3. 三方向稳定</b><span>上涨 / 震荡 / 下跌</span></div><div><b>4. 六状态细分</b><span>单边/震荡、宽幅/窄幅</span></div><div><b>5. 延续约束</b><span>同态合并和短夹心吸收</span></div></div></section>
<section><h2>分布与年度稳定性</h2><div class="grid"><div><h3>六状态分布</h3><div class="table-wrap"><table><thead><tr><th>形态</th><th>天数</th><th>占比</th><th>区块</th><th>中位持续</th></tr></thead><tbody>{"".join(state_rows)}</tbody></table></div></div><div><h3>逐年切换</h3><div class="table-wrap"><table><thead><tr><th>年份</th><th>天数</th><th>区块数</th><th>出现状态</th><th>主要形态</th></tr></thead><tbody>{"".join(yearly_rows)}</tbody></table></div></div></div></section>
<section><h2>全部区块明细</h2><div class="table-wrap"><table><thead><tr><th>ID</th><th>开始</th><th>结束</th><th>天数</th><th>形态</th><th>收益</th><th>ATR位移</th><th>置信度</th></tr></thead><tbody>{"".join(segment_rows)}</tbody></table></div></section>
<section><h2>复现元数据</h2><pre>{metadata_text}</pre></section></main></body></html>"""
    output.write_text(report, encoding="utf-8")
    return output


def _discrete_colorscale() -> list[list[Any]]:
    colors = list(STATE_COLORS.values())
    scale: list[list[Any]] = []
    for index, color in enumerate(colors):
        start = index / len(colors)
        end = (index + 1) / len(colors)
        scale.extend([[start, color], [end, color]])
    return scale
