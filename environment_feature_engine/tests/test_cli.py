import json

from environment_features.cli import main


def test_cli_demo_validate_calculate_and_metadata(tmp_path, capsys):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"

    assert (
        main(["demo-data", "--days", "140", "--end", "2026-07-10", "--output-dir", str(input_dir)])
        == 0
    )
    demo_summary = json.loads(capsys.readouterr().out)
    assert demo_summary["series"]["rows"] > 0

    assert main(["validate", "--input-dir", str(input_dir)]) == 0
    validation = json.loads(capsys.readouterr().out)
    assert "total_oi_value" in validation["series"]["metrics"]

    assert (
        main(
            [
                "calculate",
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(output_dir),
                "--as-of",
                "2026-07-10T12:00:00Z",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["structured_scores"]["data_quality"] == 100.0
    assert (output_dir / "snapshots" / "2026-07-10.json").exists()

    metadata_path = tmp_path / "metadata.json"
    assert main(["metadata", "--output", str(metadata_path)]) == 0
    assert json.loads(metadata_path.read_text(encoding="utf-8"))["feature_count"] == 109
