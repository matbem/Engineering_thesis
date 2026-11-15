#!/usr/bin/env python3
"""X4 (E5): end-to-end drift scenario (data/drift_schedule.yaml) through driver.py, trainer seeds back to back.
Each seed starts a new lineage (reset_pipeline.py) and gets its own result directory; the finished lineage stays
browsable in MLflow as registered model eurosat-<run id>.

  .venv/bin/python experiments/x4/run.py [--dry] [--seeds 0,1,2]
"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import gateway  # noqa: E402
from core import LIB, PY, RUN_DIRS, kube, results_dir, set_env  # noqa: E402

HERE = Path(__file__).resolve().parent


def run(a):
    for seed in [int(s) for s in a.seeds.split(",")]:
        run_seed(seed, a.blocks)


def run_seed(seed, blocks):
    run_id = f"x4-seed{seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = results_dir("x4") / run_id
    out.mkdir(parents=True)
    RUN_DIRS.append(out)
    _, _, custom = kube()
    set_env(custom, {"SEED": seed})
    subprocess.run([PY, str(HERE / "reset_pipeline.py")], check=True)
    watcher = subprocess.Popen([PY, str(LIB / "podwatch.py"), "--out", str(out)], stdout=subprocess.DEVNULL)
    try:
        subprocess.run([PY, str(HERE / "driver.py"), "--run-id", run_id, "--results-dir", str(out.parent),
                        "--blocks", blocks], check=True)
        subprocess.run([PY, str(HERE / "export_resources.py"), str(out)], check=True)
    finally:
        time.sleep(3)  # last watch events
        watcher.terminate()
    subprocess.run([PY, str(HERE / "reset_pipeline.py"), "--archive", str(out / "lineage"),
                    "--name", f"eurosat-{run_id}"], check=True)


def add_args(p):
    p.add_argument("--seeds", default="0,1,2", help="comma-separated trainer seeds, run back to back")
    p.add_argument("--blocks", default="0-20")


if __name__ == "__main__":
    gateway.main("x4", add_args, run, dry={"seeds": "0,1", "blocks": "0-2"}, need_champion=False)
