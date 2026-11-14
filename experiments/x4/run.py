"""E5: end-to-end drift scenario through driver.py, seeds back to back.
"""
import json
import subprocess
import time

from core import (
    results_dir,
    PY, ROOT, kube,
)
from driver import sh


def x4(a):
    for seed in [int(s) for s in a.seeds.split(",")]:
        x4_seed(seed, a.blocks)


def x4_seed(seed, blocks):
    run_id = f"x4-seed{seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = results_dir("x4") / run_id
    out.mkdir(parents=True)
    _, _, custom = kube()
    job = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs", "eurosat-train")
    env = job["spec"]["jobTargetRef"]["template"]["spec"]["containers"][0]["env"]
    i = next(i for i, e in enumerate(env) if e["name"] == "SEED")
    sh("kubectl", "-n", "pipeline", "patch", "scaledjob", "eurosat-train", "--type", "json", "-p", json.dumps(
        [{"op": "replace", "path": f"/spec/jobTargetRef/template/spec/containers/0/env/{i}/value", "value": str(seed)}]))
    subprocess.run([PY, str(ROOT / "experiments/x4/reset_pipeline.py")], check=True)
    watcher = subprocess.Popen([PY, str(ROOT / "experiments/podwatch.py"), "--out", str(out)], stdout=subprocess.DEVNULL)
    try:
        subprocess.run([PY, str(ROOT / "experiments/driver.py"), "--run-id", run_id, "--results-dir", str(out.parent), "--blocks", blocks], check=True)
        subprocess.run([PY, str(ROOT / "experiments/export_resources.py"), str(out)], check=True)
    finally:
        time.sleep(3)
        watcher.terminate()
    # the seed's lineage stays browsable in MLflow as registered model eurosat-<run id>
    subprocess.run([PY, str(ROOT / "experiments/x4/reset_pipeline.py"), "--archive", str(out / "lineage"),
                    "--name", f"eurosat-{run_id}"], check=True)
    subprocess.run([PY, str(ROOT / "experiments/phases.py"), str(out)], check=True)


def add_parser(sub):
    p = sub.add_parser("x4")
    p.add_argument("--seeds", default="0", help="comma-separated, run back to back")
    p.add_argument("--blocks", default="0-20")
    p.set_defaults(fn=x4)
