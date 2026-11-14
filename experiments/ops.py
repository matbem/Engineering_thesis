"""Campaign utilities: warmup, serving-config, measure-w (W of E3a), idle-check.
"""
import csv
import time

from core import (
    Campaign, ISVC_PODS, TRAIN_JOBS, bench_job, call, isvc_annotation, isvc_patch, kube, request_body,
    serving_config_patch, serving_target, set_bench_steps, versions, wait_isvc_ready, wait_zero_pods,
)


def serving_config(a):
    _, _, custom = kube()
    isvc_patch(**serving_config_patch(versions(), a.storage_uri))
    latest = wait_isvc_ready(custom)
    rev = custom.get_namespaced_custom_object("serving.knative.dev", "v1", "models", "revisions", latest)
    ann = rev["metadata"]["annotations"]
    print(f"{latest}: " + ", ".join(f"{k}={ann.get(f'autoscaling.knative.dev/{k}')}"
                                    for k in ("target", "window", "max-scale", "min-scale", "target-burst-capacity")))


def warmup(_):
    core, batch, custom = kube()
    target = serving_target()
    print("throwaway request:", call(target, request_body())["status"])
    set_bench_steps(custom, 1)
    try:
        print("throwaway bench Job:", bench_job(core, batch))
    finally:
        set_bench_steps(custom, 0)


W_COLUMNS = ["rep", "t_last_response", "t_terminating", "t_gone", "w_terminating_s", "w_gone_s", "window"]


def measure_w(a):
    """W of P_cold = exp(-lambda*W): from the last response until the predictor pod leaves the endpoints
    (deletionTimestamp set). t_gone (object deleted) is recorded too."""
    core, _, custom = kube()
    run = Campaign("w", group="x3a")
    out = open(run.dir / "w.csv", "w", newline="")
    writer = csv.DictWriter(out, W_COLUMNS)
    writer.writeheader()
    target, body = serving_target(), request_body(16)
    window = isvc_annotation(custom, "window")
    try:
        for rep in range(a.reps):
            wait_zero_pods(core, timeout_s=900)
            target.conn = None
            t_last = call(target, body)["t_recv"]
            t_term = None
            while True:
                pods = core.list_namespaced_pod("models", label_selector=ISVC_PODS).items
                if t_term is None and any(p.metadata.deletion_timestamp for p in pods):
                    t_term = time.time()
                if not pods:
                    t_gone = time.time()
                    break
                time.sleep(0.2)
            row = dict(rep=rep, t_last_response=t_last, t_terminating=round(t_term or t_gone, 3),
                       t_gone=round(t_gone, 3), w_terminating_s=round((t_term or t_gone) - t_last, 2),
                       w_gone_s=round(t_gone - t_last, 2), window=window)
            writer.writerow(row)
            out.flush()
            print(row, flush=True)
    finally:
        out.close()
        run.close()


def idle_problems(core, batch):
    from driver import Cluster
    problems = []
    if pods := core.list_namespaced_pod("models", label_selector=ISVC_PODS).items:
        problems.append(f"{len(pods)} predictor pod(s) up")
    if any(j.status.active for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items):
        problems.append("a training Job is running")
    if n := Cluster().queued_messages():
        problems.append(f"{n} message(s) in eurosat-retrain")
    return problems


def idle_check(a):
    core, batch, _ = kube()
    t0 = time.time()
    while problems := idle_problems(core, batch):
        if time.time() - t0 > a.wait_s:
            raise SystemExit("not idle: " + "; ".join(problems))
        time.sleep(2)
    print("idle: zero predictor pods, no training Job, empty retrain queue")


def add_parser(sub):
    sub.add_parser("warmup").set_defaults(fn=warmup)
    p = sub.add_parser("serving-config")
    p.add_argument("--storage-uri", help="also point the predictor at this model (new revision)")
    p.set_defaults(fn=serving_config)
    p = sub.add_parser("measure-w")
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=measure_w)
    p = sub.add_parser("idle-check")
    p.add_argument("--wait-s", type=float, default=0, help="keep polling this long before failing")
    p.set_defaults(fn=idle_check)
