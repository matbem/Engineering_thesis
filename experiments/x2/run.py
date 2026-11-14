"""E2: training cold start with BENCH_MAX_STEPS=1 (levels L1, L2, WARMPOD: exec in a kept pod).
"""
import copy
import csv
import json
import subprocess
import time

from core import (
    Campaign, ROOT, TRAIN_JOBS, check_l1_pull, job_telemetry, kube, pull_seconds, run_job, set_bench_steps,
)
from driver import sh


X2_COLUMNS = ["level", "rep", "pod", "ok", "t_send", "process_start", "imports_done", "load_data_start",
              "load_data_end", "train_start", "t_end", "send_to_process_s", "imports_s", "to_load_data_s",
              "load_data_s", "to_train_s", "send_to_train_s", "pull_s"]
WARM_POD = "eurosat-warmpod"
BLOCK = "eurosat/blocks/block_00.npz"


def telemetry_phases(tel):
    """Startup stamps from the trainer's JSON telemetry lines (training/telemetry.py)."""
    out = {}
    for t in tel:
        if t["telemetry"] == "process":
            out.update(process_start=t["process_start"], imports_done=t["imports_done"])
        elif t["telemetry"] == "phase" and t["phase"] == "load_data":
            out.update(load_data_start=t["start"], load_data_end=t["end"])
        elif t["telemetry"] == "phase" and t["phase"] == "train":
            out["train_start"] = t["start"]
    return out


def x2_row(level, rep, pod, ok, t_send, t_end, stamps):
    row = dict(level=level, rep=rep, pod=pod, ok=int(ok), t_send=round(t_send, 3), t_end=round(t_end, 3), **stamps)

    def d(a, b):
        return round(stamps[b] - (t_send if a == "t_send" else stamps[a]), 3) \
            if b in stamps and (a == "t_send" or a in stamps) else ""
    row.update(send_to_process_s=d("t_send", "process_start"), imports_s=d("process_start", "imports_done"),
               to_load_data_s=d("imports_done", "load_data_start"), load_data_s=d("load_data_start", "load_data_end"),
               to_train_s=d("load_data_end", "train_start"), send_to_train_s=d("t_send", "train_start"))
    return row


def warm_pod_manifest(scaledjob):
    """The ScaledJob's pod spec (same image digest, resources, env), kept alive with sleep. Without the
    scaledjob.keda.sh/name and thesis.agh/vresize labels: KEDA, podwatch and vresizer ignore it."""
    spec = copy.deepcopy(scaledjob["spec"]["jobTargetRef"]["template"]["spec"])
    ctr = spec["containers"][0]
    ctr["command"], ctr["args"] = ["sleep", "infinity"], []
    over = {"BENCH_MAX_STEPS": "1", "SKIP_DEPLOY": "1", "BLOCK_KEY": BLOCK, "METRICS_LINGER_SECONDS": "0"}
    ctr["env"] = [e for e in ctr.get("env", []) if e["name"] not in over] + \
        [{"name": k, "value": v} for k, v in over.items()]
    return {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": WARM_POD, "namespace": "pipeline",
                                                            "labels": {"app": WARM_POD}}, "spec": spec}


def start_warm_pod(core, custom):
    job = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs", "eurosat-train")
    subprocess.run(["kubectl", "apply", "-f", "-"], input=json.dumps(warm_pod_manifest(job)), text=True,
                   check=True, capture_output=True)
    subprocess.run(["kubectl", "-n", "pipeline", "wait", "--for=condition=Ready", f"pod/{WARM_POD}",
                    "--timeout=300s"], check=True, capture_output=True)


def x2(a):
    core, batch, custom = kube()
    run = Campaign(f"x2-{a.level}", experiment="x2")
    out = open(run.dir / "x2.csv", "w", newline="")
    writer = csv.DictWriter(out, X2_COLUMNS)
    writer.writeheader()
    jobs_before = {j.metadata.name for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items}
    if a.level == "WARMPOD":
        start_warm_pod(core, custom)
    else:
        set_bench_steps(custom, 1)
    try:
        for rep in range(a.reps):
            if a.level == "L1":
                subprocess.run([str(ROOT / "experiments/l1_image.sh"), "evict", "trainer"], check=True)
            t_send = time.time()
            if a.level == "WARMPOD":
                res = subprocess.run(["kubectl", "-n", "pipeline", "exec", WARM_POD, "--", "python", "train.py"],
                                     capture_output=True, text=True, timeout=600)
                ok, pod = res.returncode == 0, WARM_POD
                tel = [json.loads(x) for x in res.stdout.splitlines() if x.startswith('{"telemetry"')]
                with open(run.dir / "telemetry.jsonl", "a") as f:
                    f.writelines(json.dumps({"pod": f"{WARM_POD}-rep{rep}", **t}) + "\n" for t in tel)
            else:
                job = run_job(core, batch)
                ok = bool(job.status.succeeded)
                pod_obj, tel = job_telemetry(core, job)
                pod = pod_obj.metadata.name
            t_end = time.time()
            run.sample(experiment="x2", level=a.level, batch="", gap_s="", rep=rep, kind="cold",
                       t_send=round(t_send, 3), t_recv=round(t_end, 3), latency_ms="", status=int(ok))
            row = x2_row(a.level, rep, pod, ok, t_send, t_end, telemetry_phases(tel))
            row["pull_s"] = "" if a.level == "WARMPOD" else pull_seconds(run.dir, "eurosat-trainer", t_send)
            writer.writerow(row)
            out.flush()
            print(row, flush=True)
            check_l1_pull(a.level, rep, row["pull_s"])
        if a.level == "WARMPOD":
            new = {j.metadata.name for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items}
            (run.dir / "warmpod_check.json").write_text(json.dumps({"keda_jobs_created": sorted(new - jobs_before)}))
    finally:
        out.close()
        if a.level == "WARMPOD":
            sh("kubectl", "-n", "pipeline", "delete", "pod", WARM_POD, "--wait=true")
        else:
            set_bench_steps(custom, 0)
        run.close()


def add_parser(sub):
    p = sub.add_parser("x2")
    p.add_argument("--level", choices=["L1", "L2", "WARMPOD"], required=True)
    p.add_argument("--reps", type=int, default=20)
    p.set_defaults(fn=x2)
