import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import phases  # noqa: E402


def run_dir(tmp_path, container_start):
    (tmp_path / "telemetry.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"pod": "p", "telemetry": "process", "process_start": 100.0, "imports_done": 104.0},
        {"pod": "p", "telemetry": "begin", "block": "block_00", "message": {"t_published": 90.0}},
        {"pod": "p", "telemetry": "phase", "phase": "load_data", "start": 104.5, "end": 106.0},
        {"pod": "p", "telemetry": "phase", "phase": "train", "start": 106.1, "end": 200.0}]))
    pods = {"p": {"created": 92.0, "scheduled": 92.1, "container_start": container_start}}
    return phases.training_rows(tmp_path, pods)[0]


def test_late_container_start_is_merged_into_imports(tmp_path):
    row = run_dir(tmp_path, container_start=100.4)
    assert row["runtime_start"] is None and row["runtime_merged"] == 1
    assert row["imports"] == 3.6
    assert row["unaccounted_s"] == 0


def test_container_start_before_process_keeps_runtime_start(tmp_path):
    row = run_dir(tmp_path, container_start=99.0)
    assert row["runtime_start"] == 1.0 and row["imports"] == 4.0 and row["runtime_merged"] == 0
