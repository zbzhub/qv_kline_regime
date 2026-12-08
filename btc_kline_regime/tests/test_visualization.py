import pandas as pd
import pytest

from btc_kline_regime.cli import main
from btc_kline_regime.config import load_config
from btc_kline_regime.demo import generate_demo_bars
from btc_kline_regime.engine import KlineRegimeEngine
from btc_kline_regime.visualization import (
    STATE_STYLES,
    _build_figure,
    _current_run_length,
    _state_segments,
    build_chart_frame,
    render_regime_report,
)


def _chart_data(bars=180):
    config = load_config()
    frame = generate_demo_bars(bars)
    results = KlineRegimeEngine(config).classify_history(frame)
    return config, frame, results


def test_build_chart_frame_aligns_ohlc_and_daily_states():
    config, bars, results = _chart_data()
    chart = build_chart_frame(bars, results, config)

    assert len(chart) == len(results)
    assert chart["timestamp"].is_monotonic_increasing
    assert chart["stable_state_label"].notna().all()
    assert chart["state_code"].between(0, 5).all()
    assert chart["confidence_pct"].between(0, 100).all()
    assert set(chart["stable_state"]).issubset(STATE_STYLES)


def test_state_segments_cover_every_classified_day():
    config, bars, results = _chart_data()
    chart = build_chart_frame(bars, results, config)
    segments = _state_segments(chart)

    assert segments[0][0] == chart["timestamp"].iloc[0] - pd.Timedelta(hours=12)
    assert segments[-1][1] == chart["timestamp"].iloc[-1] + pd.Timedelta(hours=12)
    assert len(segments) == int(chart["stable_state"].ne(chart["stable_state"].shift()).sum())
    assert _current_run_length(chart) >= 1


def test_render_regime_report_is_browsable_html(tmp_path):
    pytest.importorskip("plotly")
    config, bars, results = _chart_data()
    output = tmp_path / "regime.html"

    path = render_regime_report(
        bars,
        results,
        output,
        config=config,
        view_days=90,
        table_days=10,
        plotly_js="cdn",
    )
    content = path.read_text(encoding="utf-8")
    assert '<html lang="zh-CN">' in content
    assert "Plotly.newPlot" in content
    assert "六种形态图例" in content
    assert "最近 10 天形态明细" in content
    assert "短期趋势" in content
    assert "确认摆动仅在右侧K线完成后生效" in content
    assert results[-1].as_of_time.strftime("%Y-%m-%d") in content


def test_range_buttons_are_clamped_to_latest_kline():
    pytest.importorskip("plotly")
    config, bars, results = _chart_data()
    chart = build_chart_frame(bars, results, config)

    figure = _build_figure(chart, view_days=90)
    latest = chart["timestamp"].iloc[-1].isoformat()
    first = chart["timestamp"].iloc[0].isoformat()
    expected_30_day_start = (chart["timestamp"].iloc[-1] - pd.Timedelta(days=29)).isoformat()

    buttons = list(figure.layout.updatemenus[0].buttons)
    assert len(buttons) == 5
    assert all(button.args[0]["xaxis.range"][1] == latest for button in buttons)
    assert buttons[0].label == "30天"
    assert buttons[0].args[0]["xaxis.range"][0] == expected_30_day_start
    assert buttons[-1].label == "全部"
    assert buttons[-1].args[0]["xaxis.range"][0] == first
    assert figure.layout.xaxis.range[1] == latest


def test_chart_cli_writes_html(tmp_path, capsys):
    pytest.importorskip("plotly")
    bars = generate_demo_bars(180)
    input_path = tmp_path / "bars.csv"
    output_path = tmp_path / "chart.html"
    bars.to_csv(input_path, index=False)

    code = main(
        [
            "chart",
            "--input",
            str(input_path),
            "--input-frequency",
            "1d",
            "--plotly-js",
            "cdn",
            "--output",
            str(output_path),
        ]
    )
    assert code == 0
    assert output_path.exists()
    assert '"latest_state"' in capsys.readouterr().out
