import json
from unittest.mock import patch

from btc_kline_regime.cli import main
from btc_kline_regime.demo import generate_demo_bars


def test_demo_cli_writes_history(tmp_path, capsys):
    output = tmp_path / "history.csv"
    code = main(["demo", "--bars", "180", "--output", str(output)])
    assert code == 0
    assert output.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["stable_state"]


def test_validate_and_classify_cli(tmp_path, capsys):
    bars = generate_demo_bars(180)
    input_path = tmp_path / "bars.csv"
    output_path = tmp_path / "latest.json"
    bars.to_csv(input_path, index=False)

    validate_code = main(
        [
            "validate",
            "--input",
            str(input_path),
            "--input-frequency",
            "1d",
            "--output-symbol",
            "BTCUSDT",
        ]
    )
    assert validate_code == 0
    assert json.loads(capsys.readouterr().out)["rows"] == 180

    classify_code = main(
        [
            "classify",
            "--input",
            str(input_path),
            "--input-frequency",
            "1d",
            "--output",
            str(output_path),
        ]
    )
    assert classify_code == 0
    assert json.loads(output_path.read_text(encoding="utf-8"))["stable_state"]


def test_history_cli_and_error_boundary(tmp_path, capsys):
    bars = generate_demo_bars(180)
    input_path = tmp_path / "bars.csv"
    output_path = tmp_path / "history.csv"
    bars.to_csv(input_path, index=False)
    code = main(
        [
            "history",
            "--input",
            str(input_path),
            "--input-frequency",
            "1d",
            "--output",
            str(output_path),
        ]
    )
    assert code == 0
    assert output_path.exists()
    assert json.loads(capsys.readouterr().out)["rows"] > 0

    error_code = main(["validate", "--input", str(tmp_path / "missing.csv")])
    assert error_code == 2
    assert "error:" in capsys.readouterr().err


def test_download_cli_uses_downloader(tmp_path, capsys):
    frame = generate_demo_bars(120).head(2)
    output = tmp_path / "download.csv"
    with patch("btc_kline_regime.cli.download_spot_daily_klines", return_value=frame):
        code = main(
            [
                "download-binance",
                "--symbol",
                "BTCUSDT",
                "--start",
                "2026-01-01",
                "--output",
                str(output),
            ]
        )
    assert code == 0
    assert output.exists()
    assert json.loads(capsys.readouterr().out)["rows"] == 2


def test_incremental_cli_only_publishes_the_newest_result(tmp_path, capsys):
    bars = generate_demo_bars(220, seed=31)
    input_path = tmp_path / "bars.csv"
    state_path = tmp_path / "calculation_state.json"
    output_path = tmp_path / "latest.json"
    bars.iloc[:-1].to_csv(input_path, index=False)

    first_code = main(
        [
            "incremental",
            "--input",
            str(input_path),
            "--input-frequency",
            "1d",
            "--state-file",
            str(state_path),
            "--output",
            str(output_path),
        ]
    )
    assert first_code == 0
    assert state_path.exists()
    assert json.loads(output_path.read_text(encoding="utf-8"))["as_of_time"] == (
        bars["timestamp"].iloc[-2].isoformat().replace("+00:00", "Z")
    )
    assert json.loads(capsys.readouterr().err)["incremental_mode"] == "bootstrap"

    bars.to_csv(input_path, index=False)
    second_code = main(
        [
            "incremental",
            "--input",
            str(input_path),
            "--input-frequency",
            "1d",
            "--state-file",
            str(state_path),
            "--output",
            str(output_path),
        ]
    )
    assert second_code == 0
    assert json.loads(output_path.read_text(encoding="utf-8"))["as_of_time"] == (
        bars["timestamp"].iloc[-1].isoformat().replace("+00:00", "Z")
    )
    assert json.loads(capsys.readouterr().err)["incremental_mode"] == "incremental"


def test_recompute_regime_requires_explicit_history_rewrite_confirmation(capsys):
    exit_code = main(
        [
            "--config",
            "configs/default.toml",
            "recompute-regime",
            "--runtime-dir",
            "runtime/regime-sync",
            "--database-config",
            "runtime/config/database.toml",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "requires --confirm-history-rewrite" in captured.err
