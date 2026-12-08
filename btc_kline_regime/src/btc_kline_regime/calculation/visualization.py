from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path

import pandas as pd

from .config import RegimeConfig
from .engine import KlineRegimeEngine
from .models import RegimeResult, RegimeState
from .validation import prepare_daily_bars


@dataclass(frozen=True)
class StateStyle:
    label: str
    color: str
    code: int


STATE_STYLES = {
    RegimeState.UNILATERAL_UP.value: StateStyle("单边上涨", "#16835D", 0),
    RegimeState.CHOPPY_UP.value: StateStyle("震荡上涨", "#60A561", 1),
    RegimeState.NARROW_RANGE.value: StateStyle("窄幅震荡", "#3E78B2", 2),
    RegimeState.WIDE_RANGE.value: StateStyle("宽幅震荡", "#D19A2A", 3),
    RegimeState.CHOPPY_DOWN.value: StateStyle("震荡下跌", "#D06C67", 4),
    RegimeState.UNILATERAL_DOWN.value: StateStyle("单边下跌", "#B93645", 5),
}


def build_chart_frame(
    bars: pd.DataFrame,
    results: Iterable[RegimeResult],
    config: RegimeConfig,
) -> pd.DataFrame:
    prepared = prepare_daily_bars(bars, config)
    result_frame = KlineRegimeEngine.results_frame(results)
    if result_frame.empty:
        raise ValueError("no regime results are available for visualization")

    result_frame["timestamp"] = pd.to_datetime(result_frame["as_of_time"], utc=True, errors="raise")
    chart = prepared.merge(result_frame, on="timestamp", how="inner", validate="one_to_one")
    if chart.empty:
        raise ValueError("K-line timestamps do not match regime result timestamps")

    chart["stable_state_label"] = chart["stable_state"].map(_state_label)
    chart["raw_state_label"] = chart["raw_state"].map(_state_label)
    chart["state_code"] = chart["stable_state"].map(lambda state: STATE_STYLES[str(state)].code)
    chart["state_color"] = chart["stable_state"].map(lambda state: STATE_STYLES[str(state)].color)
    chart["raw_confidence_pct"] = chart["raw_confidence"].astype(float) * 100.0
    chart["confidence_pct"] = chart["confidence"].astype(float) * 100.0
    chart["transition_risk"] = chart["transition_risk"].astype(float)
    return chart.sort_values("timestamp", kind="stable").reset_index(drop=True)


def render_regime_report(
    bars: pd.DataFrame,
    results: Iterable[RegimeResult],
    output: str | Path,
    *,
    config: RegimeConfig,
    title: str | None = None,
    view_days: int = 365,
    table_days: int = 30,
    plotly_js: str = "inline",
) -> Path:
    if view_days < 1:
        raise ValueError("view_days must be positive")
    if table_days < 1:
        raise ValueError("table_days must be positive")
    if plotly_js not in {"inline", "cdn"}:
        raise ValueError("plotly_js must be 'inline' or 'cdn'")

    chart = build_chart_frame(bars, list(results), config)
    report_title = title or f"{chart['symbol'].iloc[-1]} 日K形态识别"
    figure = _build_figure(chart, view_days)

    try:
        import plotly.io as pio
    except ImportError as exc:
        raise RuntimeError(
            'HTML visualization requires the optional dependency: pip install -e ".[visual]"'
        ) from exc

    plot_html = pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=True if plotly_js == "inline" else "cdn",
        div_id="regime-chart",
        config={
            "displaylogo": False,
            "responsive": True,
            "scrollZoom": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )
    document = _compose_html(chart, plot_html, report_title, table_days, config)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path


def _build_figure(chart: pd.DataFrame, view_days: int):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise RuntimeError(
            'HTML visualization requires the optional dependency: pip install -e ".[visual]"'
        ) from exc

    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.70, 0.08, 0.22],
        vertical_spacing=0.035,
    )

    candle_hover = [
        (
            f"<b>{row.timestamp:%Y-%m-%d}</b><br>"
            f"开盘：{row.open:,.2f}<br>最高：{row.high:,.2f}<br>"
            f"最低：{row.low:,.2f}<br>收盘：{row.close:,.2f}<br>"
            f"稳定形态：{row.stable_state_label}<br>原始形态：{row.raw_state_label}<br>"
            f"输出置信度：{row.confidence_pct:.1f}%<br>"
            f"基础分类置信度：{row.raw_confidence_pct:.1f}%<br>"
            f"切换风险：{row.transition_risk:.1f}<br>"
            f"自适应趋势：{row.feature_trend_score:.1f}<br>"
            f"短/中/长趋势：{row.feature_short_trend_score:.1f} / "
            f"{row.feature_medium_trend_score:.1f} / {row.feature_long_trend_score:.1f}<br>"
            f"趋势证据：{row.feature_trend_evidence_score:.1f}<br>"
            f"摆动结构：{row.feature_swing_direction_score:.1f}<br>"
            f"宽度：{row.feature_width_score:.1f}"
        )
        for row in chart.itertuples(index=False)
    ]
    figure.add_trace(
        go.Candlestick(
            x=chart["timestamp"],
            open=chart["open"],
            high=chart["high"],
            low=chart["low"],
            close=chart["close"],
            increasing_line_color="#16835D",
            decreasing_line_color="#B93645",
            increasing_fillcolor="#16835D",
            decreasing_fillcolor="#B93645",
            name="BTC 日K",
            text=candle_hover,
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )

    for start, end, state in _state_segments(chart):
        figure.add_vrect(
            x0=start,
            x1=end,
            fillcolor=STATE_STYLES[state].color,
            opacity=0.055,
            line_width=0,
            layer="below",
            row=1,
            col=1,
        )

    changed = chart.loc[chart["state_changed"].astype(bool)]
    if not changed.empty:
        figure.add_trace(
            go.Scatter(
                x=changed["timestamp"],
                y=changed["high"] * 1.018,
                mode="markers",
                marker={
                    "symbol": "diamond",
                    "size": 8,
                    "color": changed["state_color"],
                    "line": {"color": "#FFFFFF", "width": 1},
                },
                customdata=changed[
                    ["stable_state_label", "change_reason", "transition_rule"]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{x|%Y-%m-%d} 状态切换</b><br>"
                    "新形态：%{customdata[0]}<br>原因：%{customdata[1]}<br>"
                    "规则：%{customdata[2]}<extra></extra>"
                ),
                name="状态切换",
                cliponaxis=False,
            ),
            row=1,
            col=1,
        )

    heatmap_custom = [
        [
            [
                row.stable_state_label,
                row.raw_state_label,
                row.confidence_pct,
                row.raw_confidence_pct,
                row.transition_risk,
            ]
            for row in chart.itertuples(index=False)
        ]
    ]
    figure.add_trace(
        go.Heatmap(
            x=chart["timestamp"],
            y=["每日形态"],
            z=[chart["state_code"].tolist()],
            zmin=-0.5,
            zmax=5.5,
            colorscale=_discrete_colorscale(),
            showscale=False,
            xgap=0.4,
            customdata=heatmap_custom,
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>稳定形态：%{customdata[0]}<br>"
                "原始形态：%{customdata[1]}<br>输出置信度：%{customdata[2]:.1f}%<br>"
                "基础分类置信度：%{customdata[3]:.1f}%<br>切换风险：%{customdata[4]:.1f}<extra></extra>"
            ),
            name="每日形态",
        ),
        row=2,
        col=1,
    )

    score_custom = chart[["stable_state_label", "raw_state_label"]].to_numpy()
    figure.add_trace(
        go.Scatter(
            x=chart["timestamp"],
            y=chart["confidence_pct"],
            mode="lines",
            line={"color": "#235789", "width": 1.8},
            customdata=score_custom,
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>输出置信度：%{y:.1f}%<br>"
                "稳定形态：%{customdata[0]}<extra></extra>"
            ),
            name="输出置信度",
        ),
        row=3,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=chart["timestamp"],
            y=chart["transition_risk"],
            mode="lines",
            line={"color": "#D19A2A", "width": 1.4, "dash": "dot"},
            customdata=score_custom,
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>切换风险：%{y:.1f}<br>"
                "原始形态：%{customdata[1]}<extra></extra>"
            ),
            name="切换风险",
        ),
        row=3,
        col=1,
    )

    last_time = chart["timestamp"].iloc[-1]
    first_visible = max(chart["timestamp"].iloc[0], last_time - pd.Timedelta(days=view_days - 1))
    range_end = last_time
    range_buttons = _fixed_range_buttons(chart, last_time, range_end)
    figure.update_layout(
        height=830,
        margin={"l": 70, "r": 28, "t": 76, "b": 48},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Arial, Microsoft YaHei, sans-serif", "size": 12, "color": "#1F2937"},
        hovermode="x",
        hoverlabel={"bgcolor": "#111827", "font_color": "#FFFFFF"},
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1.11,
            "xanchor": "left",
            "yanchor": "bottom",
            "bgcolor": "rgba(255,255,255,0)",
        },
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "buttons": range_buttons,
                "active": _range_button_active_index(view_days),
                "showactive": True,
                "x": 0,
                "xanchor": "left",
                "y": 1.18,
                "yanchor": "bottom",
                "bgcolor": "#F3F4F6",
                "bordercolor": "#D1D5DB",
                "borderwidth": 1,
                "pad": {"l": 2, "r": 2, "t": 2, "b": 2},
                "font": {"size": 12, "color": "#1F2937"},
            }
        ],
    )
    figure.update_xaxes(
        range=[_plotly_time(first_visible), _plotly_time(range_end)],
        rangeslider_visible=False,
        showgrid=True,
        gridcolor="#EEF0F3",
        showspikes=True,
        spikecolor="#9CA3AF",
        spikethickness=1,
        spikemode="across",
    )
    figure.update_yaxes(
        title_text="价格 (USDT)",
        tickformat=",.0f",
        gridcolor="#E5E7EB",
        zeroline=False,
        row=1,
        col=1,
    )
    figure.update_yaxes(showticklabels=False, fixedrange=True, row=2, col=1)
    figure.update_yaxes(
        title_text="分数",
        range=[0, 100],
        tickvals=[0, 25, 50, 75, 100],
        gridcolor="#E5E7EB",
        zeroline=False,
        row=3,
        col=1,
    )
    return figure


def _fixed_range_buttons(
    chart: pd.DataFrame, last_time: pd.Timestamp, range_end: pd.Timestamp
) -> list[dict[str, object]]:
    first_time = chart["timestamp"].iloc[0]
    definitions: list[tuple[str, int | None]] = [
        ("30天", 30),
        ("90天", 90),
        ("180天", 180),
        ("1年", 365),
        ("全部", None),
    ]
    buttons: list[dict[str, object]] = []
    for label, days in definitions:
        range_start = (
            first_time if days is None else max(first_time, last_time - pd.Timedelta(days=days - 1))
        )
        buttons.append(
            {
                "label": label,
                "method": "relayout",
                "args": [_xaxis_range_update(range_start, range_end)],
            }
        )
    return buttons


def _range_button_active_index(view_days: int) -> int:
    try:
        return {30: 0, 90: 1, 180: 2, 365: 3}[view_days]
    except KeyError:
        return -1


def _xaxis_range_update(start: pd.Timestamp, end: pd.Timestamp) -> dict[str, list[str]]:
    axis_range = [_plotly_time(start), _plotly_time(end)]
    return {
        "xaxis.range": axis_range,
        "xaxis2.range": axis_range,
        "xaxis3.range": axis_range,
    }


def _plotly_time(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).isoformat()


def _compose_html(
    chart: pd.DataFrame,
    plot_html: str,
    title: str,
    table_days: int,
    config: RegimeConfig,
) -> str:
    latest = chart.iloc[-1]
    latest_style = STATE_STYLES[str(latest["stable_state"])]
    current_run = _current_run_length(chart)
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    legend = "".join(
        (
            '<div class="legend-item">'
            f'<span class="swatch" style="background:{style.color}"></span>'
            f"<span>{escape(style.label)}</span>"
            "</div>"
        )
        for style in STATE_STYLES.values()
    )
    rows = "".join(_table_row(row) for _, row in chart.tail(table_days).iloc[::-1].iterrows())
    state_label = escape(latest_style.label)
    subtitle = (
        f"{escape(str(latest['symbol']))} · {escape(str(latest['market']))} · 日线 · "
        f"{chart['timestamp'].iloc[0]:%Y-%m-%d} 至 {latest['timestamp']:%Y-%m-%d}"
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #111827;
      --muted: #6B7280;
      --line: #E5E7EB;
      --panel: #FFFFFF;
      --page: #F5F7FA;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--page);
      color: var(--ink);
      font-family: Arial, "Microsoft YaHei", sans-serif;
      letter-spacing: 0;
    }}
    main {{ width: min(1560px, calc(100% - 32px)); margin: 0 auto; padding: 26px 0 36px; }}
    header {{ display: flex; justify-content: space-between; gap: 24px; align-items: flex-end; }}
    h1 {{ margin: 0; font-size: 26px; line-height: 1.25; font-weight: 700; }}
    .subtitle {{ margin: 8px 0 0; color: var(--muted); font-size: 14px; }}
    .asof {{ color: var(--muted); font-size: 13px; white-space: nowrap; }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(5, minmax(140px, 1fr));
      gap: 10px;
      margin: 20px 0 12px;
    }}
    .metric {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 13px 15px;
    }}
    .metric-label {{ color: var(--muted); font-size: 12px; margin-bottom: 7px; }}
    .metric-value {{
      font-size: 19px;
      line-height: 1.2;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }}
    .state-value {{ display: flex; align-items: center; gap: 8px; color: {latest_style.color}; }}
    .state-dot, .swatch {{ width: 10px; height: 10px; flex: 0 0 10px; display: inline-block; }}
    .state-dot {{ background: {latest_style.color}; }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px 22px;
      align-items: center;
      min-height: 42px;
      padding: 8px 2px;
      color: #374151;
      font-size: 13px;
    }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 7px; }}
    .chart-shell {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
      overflow: hidden;
    }}
    #regime-chart {{ width: 100%; min-height: 830px; }}
    .details {{ margin-top: 24px; }}
    .section-head {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      margin-bottom: 10px;
    }}
    h2 {{ margin: 0; font-size: 17px; line-height: 1.4; }}
    .section-note {{ color: var(--muted); font-size: 12px; }}
    .table-wrap {{
      overflow-x: auto;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
    }}
    table {{ width: 100%; border-collapse: collapse; min-width: 1120px; font-size: 13px; }}
    th, td {{
      padding: 10px 14px;
      text-align: right;
      border-bottom: 1px solid var(--line);
      white-space: nowrap;
    }}
    th {{ background: #F9FAFB; color: #4B5563; font-size: 12px; font-weight: 600; }}
    th:first-child, td:first-child,
    th:nth-child(3), td:nth-child(3),
    th:nth-child(4), td:nth-child(4) {{ text-align: left; }}
    tbody tr:last-child td {{ border-bottom: 0; }}
    tbody tr:hover {{ background: #F9FAFB; }}
    .table-state {{ display: inline-flex; align-items: center; gap: 7px; }}
    .change {{ color: #8A5A00; font-weight: 600; }}
    footer {{ margin-top: 16px; color: var(--muted); font-size: 12px; line-height: 1.7; }}
    @media (max-width: 900px) {{
      main {{ width: min(100% - 20px, 1560px); padding-top: 18px; }}
      header {{ align-items: flex-start; flex-direction: column; gap: 8px; }}
      .metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .metric:last-child {{ grid-column: 1 / -1; }}
      h1 {{ font-size: 22px; }}
      #regime-chart {{ min-height: 720px; }}
      .section-head {{ align-items: flex-start; flex-direction: column; gap: 4px; }}
      .section-note {{ line-height: 1.5; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>{escape(title)}</h1>
        <p class="subtitle">{subtitle}</p>
      </div>
      <div class="asof">报告生成：{generated_at}</div>
    </header>

    <section class="metrics" aria-label="最新状态摘要">
      <div class="metric">
        <div class="metric-label">当前稳定形态</div>
        <div class="metric-value state-value"><span class="state-dot"></span>{state_label}</div>
      </div>
      <div class="metric">
        <div class="metric-label">最新收盘</div>
        <div class="metric-value">{float(latest["close"]):,.2f}</div>
      </div>
      <div class="metric">
        <div class="metric-label">输出置信度</div>
        <div class="metric-value">{float(latest["confidence_pct"]):.1f}%</div>
      </div>
      <div class="metric">
        <div class="metric-label">切换风险</div>
        <div class="metric-value">{float(latest["transition_risk"]):.1f}</div>
      </div>
      <div class="metric">
        <div class="metric-label">当前形态持续</div>
        <div class="metric-value">{current_run} 天</div>
      </div>
    </section>

    <section class="legend" aria-label="六种形态图例">{legend}</section>
    <section class="chart-shell">{plot_html}</section>

    <section class="details">
      <div class="section-head">
        <h2>最近 {min(table_days, len(chart))} 天形态明细</h2>
        <span class="section-note">稳定形态用于跟踪，原始形态保留当日模型判断</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>日期</th><th>收盘</th><th>稳定形态</th><th>原始形态</th>
              <th>输出置信度</th><th>切换风险</th><th>趋势分</th><th>短期趋势</th>
              <th>趋势证据</th><th>摆动结构</th><th>宽度分</th><th>状态变化</th>
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
    </section>
    <footer>
      模型版本：{escape(config.model.version)} · 数据源：{escape(str(latest["data_source"]))} ·
      主形态窗口：{config.windows.shape} 根日K · 长周期背景：{config.windows.trend_context} 根日K。
      图中每个交易日均按当时可见数据计算，确认摆动仅在右侧K线完成后生效。
    </footer>
  </main>
</body>
</html>
"""


def _table_row(row: pd.Series) -> str:
    stable = STATE_STYLES[str(row["stable_state"])]
    raw = STATE_STYLES[str(row["raw_state"])]
    change = "切换" if bool(row["state_changed"]) else ""
    return (
        "<tr>"
        f"<td>{row['timestamp']:%Y-%m-%d}</td>"
        f"<td>{float(row['close']):,.2f}</td>"
        '<td><span class="table-state">'
        f'<span class="swatch" style="background:{stable.color}"></span>{escape(stable.label)}'
        "</span></td>"
        '<td><span class="table-state">'
        f'<span class="swatch" style="background:{raw.color}"></span>{escape(raw.label)}'
        "</span></td>"
        f"<td>{float(row['confidence_pct']):.1f}%</td>"
        f"<td>{float(row['transition_risk']):.1f}</td>"
        f"<td>{float(row['feature_trend_score']):.1f}</td>"
        f"<td>{float(row['feature_short_trend_score']):.1f}</td>"
        f"<td>{float(row['feature_trend_evidence_score']):.1f}</td>"
        f"<td>{float(row['feature_swing_direction_score']):.1f}</td>"
        f"<td>{float(row['feature_width_score']):.1f}</td>"
        f'<td class="change">{change}</td>'
        "</tr>"
    )


def _state_segments(chart: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    segments: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    start_index = 0
    states = chart["stable_state"].astype(str).tolist()
    timestamps = chart["timestamp"].tolist()
    for index in range(1, len(chart)):
        if states[index] == states[start_index]:
            continue
        segments.append(
            (
                timestamps[start_index] - pd.Timedelta(hours=12),
                timestamps[index] - pd.Timedelta(hours=12),
                states[start_index],
            )
        )
        start_index = index
    segments.append(
        (
            timestamps[start_index] - pd.Timedelta(hours=12),
            timestamps[-1] + pd.Timedelta(hours=12),
            states[start_index],
        )
    )
    return segments


def _discrete_colorscale() -> list[tuple[float, str]]:
    styles = sorted(STATE_STYLES.values(), key=lambda style: style.code)
    scale: list[tuple[float, str]] = []
    for index, style in enumerate(styles):
        scale.append((index / len(styles), style.color))
        scale.append(((index + 1) / len(styles), style.color))
    return scale


def _current_run_length(chart: pd.DataFrame) -> int:
    latest = str(chart["stable_state"].iloc[-1])
    count = 0
    for state in reversed(chart["stable_state"].astype(str).tolist()):
        if state != latest:
            break
        count += 1
    return count


def _state_label(state: object) -> str:
    return STATE_STYLES[str(state)].label
