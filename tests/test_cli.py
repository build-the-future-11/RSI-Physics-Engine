import json

from rsi_physics.cli import main


def test_demo_writes_report_and_trace(tmp_path):
    main(["demo", "--steps", "5", "--output", str(tmp_path)])
    report = json.loads((tmp_path / "demo.json").read_text())
    assert len(report["trace"]) == 5
    assert report["rmse"]["network"] < report["rmse"]["euler"]
    assert "__DATA__" not in (tmp_path / "report.html").read_text()
    assert len(report["trajectories"]["exact"]) == 6
