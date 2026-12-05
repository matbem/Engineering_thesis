#!/usr/bin/env python3
"""The one way to run an experiment. Every experiments/xN/run.py ends in gateway.main(), which runs the same
lifecycle around its measurement:

  preflight -> baseline -> warm-up -> idle check -> [L1 registry setup] -> measurement -> [L1 teardown]
  -> baseline -> per result directory: phases.csv (x1, x2, x4), Grafana capture, quickcheck.png, git commit

  .venv/bin/python experiments/x1/run.py            full size (the defaults of the experiment)
  .venv/bin/python experiments/x1/run.py --dry      smallest sizes, nothing committed (rehearsal)
  .venv/bin/python experiments/x1/run.py --help     the experiment's own options + the ones below

baseline: ScaledJob env (BENCH_MAX_STEPS 0, SKIP_DEPLOY 0, EVAL_STATIC 0, TORCH_THREADS auto, SEED 0), CPU 2 / 5Gi,
vresize label on; ISVC minReplicas 0, maxReplicas / target / window from versions.env, no canary; a champion in MLflow
(not for x4, which starts its own lineage). The trainer and predictor images must be the ones of versions.env: that is
checked, never restored (ABORT). Whatever it has to restore is logged: that is what a previous run left.

Common options: --dry, --no-warmup, --no-capture, --no-commit.
Needs: source scripts/dev-env.sh in the same shell (port-forwards, AWS_* for x4). For long runs use tmux and
  systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis <command>   (a suspended laptop corrupts timestamps)

Utilities (no result directory):
  .venv/bin/python experiments/lib/gateway.py preflight | baseline | warmup | idle-check [--wait-s N] | serving-config [--storage-uri U]
"""
import argparse
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
from core import LIB, PY, ROOT, sh  # noqa: E402

PHASES = {"x1", "x2", "x4"}  # experiments whose result directories get a phases.csv
LOG = None  # experiments/<xN>/results/gateway.log, set by main()


def log(message):
    line = f"{time.strftime('%F %T')} {message}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def die(message):
    log(f"ABORT: {message}")
    raise SystemExit(1)


def port_open(port):
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def mebibytes(text):
    value = float(re.match(r"[\d.]+", text.strip()).group())
    return value * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[re.search(r"[KMG]iB", text).group()]


def preflight(commit):
    """Everything a measurement depends on, checked once before it starts."""
    env = core.versions()
    if sh("kubectl", "config", "current-context") != "thesis":
        die("kubectl context is not thesis")
    for port, name in ((9090, "Prometheus"), (3000, "Grafana"), (5000, "MLflow"), (15672, "RabbitMQ")):
        if not port_open(port):
            die(f"no {name} port-forward: source scripts/dev-env.sh")
    try:  # MLflow holds the registry: every training Job and every monitor decision needs it
        urllib.request.urlopen("http://localhost:5000/health", timeout=5)
    except OSError:
        die("MLflow /health failed")
    if not os.getenv("AWS_ACCESS_KEY_ID"):
        die("AWS_ACCESS_KEY_ID unset: source scripts/dev-env.sh")
    token = ROOT / "secrets/grafana-token"
    if not token.exists() or not token.stat().st_size:
        die(f"no Grafana token: {PY} experiments/lib/grafana.py token")
    if sh("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"):
        if commit:
            die("git status not clean: commit the code first (or --dry / --no-commit)")
        log("WARN: uncommitted changes (results are not committed in this mode)")
    sh("kubectl", "-n", "monitoring", "scale", "deploy", "monitoring-grafana-image-renderer", "--replicas=0")
    # Node memory: the minikube container's cgroup limit is the real ceiling (node allocatable shows the host).
    # 3 predictor pods (~560 MiB) + trainer 5Gi + 2 GiB headroom must fit next to the stack. Page cache does not
    # count: the kernel drops it under pressure (docker stats counts active_file as used, which after a restart
    # or a training Job is gigabytes of reclaimable cache).
    limit = mebibytes(sh("docker", "stats", "--no-stream", "--format", "{{.MemUsage}}",
                         env["MINIKUBE_PROFILE"]).split("/")[1])
    stat = dict(line.split() for line in sh("docker", "exec", env["MINIKUBE_PROFILE"], "cat",
                                            "/sys/fs/cgroup/memory.stat").splitlines())
    used = sum(int(stat.get(k, 0)) for k in ("anon", "kernel", "shmem")) / 2**20
    cache = int(stat.get("file", 0)) / 2**20
    need = 3 * 560 + 5 * 1024 + 2 * 1024
    log(f"node memory: {used:.0f} MiB used (+ {cache:.0f} MiB page cache) of {limit:.0f} MiB, need {need} MiB free")
    if limit - used < need:
        die("not enough memory headroom on the node")
    swap = subprocess.run(["swapon", "--show=USED", "--noheadings"], capture_output=True, text=True).stdout.split()
    if any(x != "0B" for x in swap):
        log(f"WARN: host swap in use ({' '.join(swap)}): close other applications")
    log(f"preflight ok, git {sh('git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD')}")


def warmup():
    """First starts after a cluster restart are slower (page cache, empty runtime caches): checks the images are
    on the node, sends one throwaway request and one throwaway bench Job, then waits for zero pods."""
    core_api, batch, custom = core.kube()
    predictor = sh("kubectl", "-n", "models", "get", "servingruntime", "onnx-lite", "-o",
                   "jsonpath={.spec.containers[0].image}")
    trainer = sh("kubectl", "-n", "pipeline", "get", "scaledjob", "eurosat-train", "-o",
                 "jsonpath={.spec.jobTargetRef.template.spec.containers[0].image}")
    for image in (trainer, predictor):
        if image.startswith("localhost:5000/"):  # left over from an L1 run: the registry must be there to pull
            state = subprocess.run(["minikube", "-p", "thesis", "ssh", "--", "docker", "inspect", "-f",
                                    "{{.State.Running}}", "l1-registry"], capture_output=True, text=True).stdout
            if state.strip() != "true":
                die(f"L1 image {image} referenced but the l1-registry container is not running "
                    f"(experiments/lib/l1_image.sh teardown)")
        elif subprocess.run(["minikube", "-p", "thesis", "ssh", "--", "docker", "image", "inspect", image],
                            capture_output=True).returncode:
            die(f"missing on node: {image}")
    sh("kubectl", "-n", "pipeline", "rollout", "status", "deploy/mlflow", "--timeout=60s")
    log(f"warm-up: throwaway request {core.call(core.serving_target(), core.request_body())['status']}")
    core.set_bench_steps(custom, 1)
    try:
        log(f"warm-up: throwaway bench Job ok={core.bench_job(core_api, batch)}")
    finally:
        core.set_bench_steps(custom, 0)
    core.wait_idle(core_api, batch, wait_s=600)
    log("warm-up done: all pods at zero")


def serving_config(storage_uri=None):
    """Apply KNATIVE_TARGET / KNATIVE_WINDOW / PREDICTOR_MAX_REPLICAS (versions.env) to the ISVC."""
    _, _, custom = core.kube()
    core.isvc_patch(**core.serving_config_patch(core.versions(), storage_uri))
    latest = core.wait_isvc_ready(custom)
    rev = custom.get_namespaced_custom_object("serving.knative.dev", "v1", "models", "revisions", latest)
    ann = rev["metadata"]["annotations"]
    print(f"{latest}: " + ", ".join(f"{k}={ann.get(f'autoscaling.knative.dev/{k}')}"
                                    for k in ("target", "window", "max-scale", "min-scale", "target-burst-capacity")))


# Default state of the ScaledJob (manifests/eurosat/05-scaledjob.yaml) that experiments change and must give back.
TRAINER_ENV = {"BENCH_MAX_STEPS": "0", "SKIP_DEPLOY": "0", "EVAL_STATIC": "0", "TORCH_THREADS": "auto", "SEED": "0"}
TRAINER_CPU, TRAINER_MEMORY = "2", "5Gi"


def champion_present():
    """True when the registered model (REGISTERED_MODEL) has a champion alias in MLflow."""
    name = core.versions().get("REGISTERED_MODEL", "eurosat")
    try:
        urllib.request.urlopen(f"http://localhost:5000/api/2.0/mlflow/registered-models/alias?name={name}"
                               "&alias=champion", timeout=10)
        return True
    except urllib.error.HTTPError as e:
        if e.code in (400, 404):
            return False
        raise


def baseline(need_champion=True):
    """Puts the ISVC and the ScaledJob back into the default state every experiment starts from, and logs what
    it had to change (= what a previous run left behind). Runs before the warm-up and again after the run."""
    _, batch, custom = core.kube()
    core.wait_no_running_job(batch, timeout_s=900)  # ScaledJob patches apply to new Jobs only
    # Images are checked, not restored: run.json records versions.env, so a run on any other image would be
    # attributed to the wrong one (a raw `kubectl apply` of the manifests, or an L1 run that died before teardown).
    if problems := core.image_problems(core.deployed_images(custom), core.versions()):
        die("deployed images differ from versions.env: " + "; ".join(problems) + ". Fix: source scripts/dev-env.sh "
            "(applies the manifests with the versions.env tags), or experiments/lib/l1_image.sh teardown after an "
            "L1 run that did not finish")
    job = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs", "eurosat-train")
    template = job["spec"]["jobTargetRef"]["template"]
    ctr = template["spec"]["containers"][0]
    env = {e["name"]: e.get("value") for e in ctr.get("env", [])}
    changed = [f"{k}={env.get(k)}" for k, v in TRAINER_ENV.items() if env.get(k) != v]
    if changed:
        core.set_env(custom, TRAINER_ENV)
    res = ctr.get("resources", {})
    if {res.get(x, {}).get(r) for x in ("requests", "limits") for r in ("cpu",)} != {TRAINER_CPU} \
            or {res.get(x, {}).get("memory") for x in ("requests", "limits")} != {TRAINER_MEMORY}:
        changed.append(f"resources={res}")
        core.set_cpu(TRAINER_CPU, TRAINER_MEMORY)
    if (template["metadata"].get("labels") or {}).get("thesis.agh/vresize") != "on":
        changed.append("vresize label")
        core.set_vresize_label("on")

    env_v = core.versions()
    isvc = custom.get_namespaced_custom_object("serving.kserve.io", "v1beta1", "models", "inferenceservices", "eurosat")
    pred, ann = isvc["spec"]["predictor"], isvc["metadata"].get("annotations", {})
    want = {"minReplicas": 0, "maxReplicas": int(env_v["PREDICTOR_MAX_REPLICAS"]), "canaryTrafficPercent": None}
    want_ann = {"target": env_v["KNATIVE_TARGET"], "window": env_v["KNATIVE_WINDOW"], "target-burst-capacity": "-1"}
    isvc_changed = [f"{k}={pred.get(k)}" for k, v in want.items() if pred.get(k) != v] + \
        [f"{k}={ann.get(f'autoscaling.knative.dev/{k}')}" for k, v in want_ann.items()
         if ann.get(f"autoscaling.knative.dev/{k}") != v]
    if isvc_changed:  # a patch with changed values creates a revision: wait until it is Ready
        core.isvc_patch(**core.serving_config_patch(env_v))
        core.wait_isvc_ready(custom)
    changed += isvc_changed
    log(f"baseline: restored {', '.join(changed)}" if changed else "baseline: cluster already in the default state")
    if need_champion and not champion_present():
        die("no champion in MLflow (x4 archives its lineage after each seed): bootstrap one first, "
            "docs/operations.md, 'Bootstrap a champion' (~12 min)")


def tool(script, *args):
    """A lib script on a result directory; its failure is logged, never raised: the data is already on disk."""
    res = subprocess.run([PY, str(LIB / script), *args], capture_output=True, text=True)
    for line in (res.stdout + res.stderr).splitlines():
        log(f"  {line}")
    if res.returncode:
        log(f"WARN: {script} failed ({res.returncode})")


def finish(experiment, run_dir, capture, commit):
    if experiment in PHASES:
        tool("phases.py", str(run_dir))
    if capture:
        tool("capture.py", "--run-dir", str(run_dir))
    tool("quickcheck.py", str(run_dir))
    if commit:
        rel = str(run_dir.relative_to(ROOT))
        try:
            sh("git", "-C", str(ROOT), "add", "-f", rel)
            sh("git", "-C", str(ROOT), "commit", "-q", "-m", f"results: {experiment} {run_dir.name}", "--", rel)
            log(f"committed {rel}")
        except subprocess.CalledProcessError as e:
            log(f"WARN: commit failed for {rel}: {e.stderr.strip()}")


def main(experiment, add_args, run, dry=None, l1=None, need_champion=True):
    """experiment: directory name (x1 ...). add_args(parser) adds the experiment's options; run(args) measures
    (its result directories register themselves in core.RUN_DIRS). dry: option values of --dry.
    l1(args) -> True when the run needs the L1 registry set up around it. need_champion: False for x4."""
    global LOG
    ap = argparse.ArgumentParser(description=sys.modules[run.__module__].__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.add_argument("--dry", action="store_true", help=f"rehearsal: {dry or 'same sizes'}, nothing committed")
    ap.add_argument("--no-warmup", action="store_true", help="skip the throwaway request and bench Job")
    ap.add_argument("--no-capture", action="store_true", help="skip the Grafana panel capture")
    ap.add_argument("--no-commit", action="store_true", help="leave the result directory uncommitted")
    if "--dry" in sys.argv[1:]:  # explicit options still win over the dry sizes
        ap.set_defaults(**(dry or {}))
    a = ap.parse_args()
    commit = not (a.dry or a.no_commit)
    results = core.results_dir(experiment)
    results.mkdir(parents=True, exist_ok=True)
    LOG = results / "gateway.log"
    log(f"{experiment}{' (dry)' if a.dry else ''}: {' '.join(sys.argv[1:]) or 'defaults'}")

    preflight(commit)
    baseline(need_champion)
    if not a.no_warmup:
        warmup()
    core_api, batch, _ = core.kube()
    core.wait_idle(core_api, batch, wait_s=600)
    needs_l1 = bool(l1 and l1(a))
    t0, failed = time.time(), None
    try:
        if needs_l1:
            log("L1 registry setup")
            core.l1_image("setup")
        log(f"START {experiment}")
        run(a)
    except (Exception, SystemExit, KeyboardInterrupt) as e:  # noqa: BLE001 - teardown and post-processing still run
        failed = e
    finally:
        if needs_l1:
            log("L1 registry teardown")
            core.l1_image("teardown")
        try:
            baseline(need_champion=False)
        except (Exception, SystemExit) as e:  # noqa: BLE001 - the next run's baseline tries again
            log(f"WARN: baseline after the run failed: {e!r}")
    log(f"{'FAILED' if failed else 'DONE'} {experiment} after {time.time() - t0:.0f} s"
        + (f": {failed!r}" if failed else ""))
    for run_dir in core.RUN_DIRS:
        finish(experiment, run_dir, not a.no_capture, commit and not failed)
    if failed:
        raise failed
    try:
        core.wait_idle(core_api, batch, wait_s=900)
    except SystemExit as e:
        log(f"WARN: cluster {e}")


def cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("baseline")
    sub.add_parser("warmup")
    p = sub.add_parser("idle-check")
    p.add_argument("--wait-s", type=float, default=0, help="keep polling this long before failing")
    p = sub.add_parser("serving-config")
    p.add_argument("--storage-uri", help="also point the predictor at this model (new revision)")
    a = ap.parse_args()
    if a.cmd == "preflight":
        preflight(commit=False)
    elif a.cmd == "baseline":
        baseline()
    elif a.cmd == "warmup":
        warmup()
    elif a.cmd == "idle-check":
        core_api, batch, _ = core.kube()
        core.wait_idle(core_api, batch, a.wait_s)
        print("idle: zero predictor pods, no training Job, empty retrain queue")
    else:
        serving_config(a.storage_uri)


if __name__ == "__main__":
    cli()
