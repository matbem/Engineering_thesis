#!/usr/bin/env python3
"""Logs every pipeline pod transition with a local ms timestamp (Kubernetes' own are 1 s).

A pod is Ready from "ready" until its first "terminating" / "not_ready" / "deleted" (the cold flag of the
open-loop experiments uses exactly this interval, experiments/lib/loadgen.py). Watches pods, Kubernetes events (image pulls) and Knative revisions in models + pipeline until killed.
In-place resizes show up as spec_cpu (the patch landed), allocated_cpu (kubelet granted it), resize_pending /
resize_in_progress conditions and the kubelet's Resize* events. Writes <out>/podevents.csv, and keeps the JSON telemetry of finished training pods in
<out>/telemetry.jsonl, because the Job history limits delete old pods with their logs.
"""
import argparse
import csv
import json
import threading
import time
from pathlib import Path

from kubernetes import client, config, watch

NAMESPACES = ("models", "pipeline")
COLUMNS = ["t", "namespace", "pod", "owner", "event", "detail"]
lock = threading.Lock()


def owner(pod):
    labels = pod.metadata.labels or {}
    return labels.get("serving.knative.dev/revision") or labels.get("job-name")


def transitions(pod):
    """All (event, detail) a pod object shows; the caller keeps the ones it has not seen yet."""
    status = pod.status
    for c in status.conditions or []:
        if c.status == "True" and c.type == "PodScheduled":
            yield "scheduled", ""
        if c.status == "True" and c.type == "Ready":
            yield "ready", ""
        if c.status == "False" and c.type == "Ready":
            yield "unready", ""  # also before the first Ready; on_pod turns it into not_ready only after one
        if c.status == "True" and c.type in ("PodResizePending", "PodResizeInProgress"):  # detail changes per attempt
            yield ("resize_pending" if c.type == "PodResizePending" else "resize_in_progress"), \
                f"{c.reason or ''}: {c.message or ''} @{c.last_transition_time}"
    if pod.metadata.deletion_timestamp:  # scale-down: the pod leaves the endpoints here, long before "deleted"
        yield "terminating", ""
    # In-place resize (vertical-resize X6). status.resources is never updated under cri-dockerd, so it is not watched.
    for ctr in pod.spec.containers:
        limits = (ctr.resources and ctr.resources.limits) or {}
        if "cpu" in limits:
            yield "spec_cpu", f"{ctr.name}={limits['cpu']}"
    for c in status.container_statuses or []:
        if c.allocated_resources and "cpu" in c.allocated_resources:
            yield "allocated_cpu", f"{c.name}={c.allocated_resources['cpu']}"
    for kind, statuses in (("init", status.init_container_statuses), ("container", status.container_statuses)):
        for c in statuses or []:
            if c.state.running or c.state.terminated:
                yield f"{kind}_start", c.name
            if c.state.terminated:
                yield f"{kind}_end", c.name


def watch_forever(stream, args, handle):
    """Reconnects when the API server closes the watch; resource_version skips the initial list.
    stream must be the client method itself: Watch reads the return type from its docstring."""
    while True:
        try:
            found = stream(*args, limit=1)
            version = found["metadata"]["resourceVersion"] if isinstance(found, dict) else found.metadata.resource_version
            for ev in watch.Watch().stream(stream, *args, resource_version=version, timeout_seconds=300):
                handle(ev)
        except Exception as e:  # expired resource_version, API restart: the next list starts over
            print(f"watch restarted: {e!r}", flush=True)
            time.sleep(1)


def harvest(core, namespace, name, path):
    try:
        text = core.read_namespaced_pod_log(name, namespace)
    except client.ApiException as e:  # deleted in the meantime: its telemetry is lost, say so in one line
        print(f"no log for {namespace}/{name}: {e.status} {e.reason}", flush=True)
        return
    with lock, open(path, "a") as f:
        for line in text.splitlines():
            if line.startswith('{"telemetry"'):
                f.write(json.dumps({"pod": name, **json.loads(line)}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config.load_kube_config(context="thesis")
    core, custom = client.CoreV1Api(), client.CustomObjectsApi()

    f = open(out / "podevents.csv", "a", newline="")
    writer = csv.DictWriter(f, COLUMNS)
    if f.tell() == 0:
        writer.writeheader()

    def emit(namespace, pod, who, event, detail=""):
        with lock:
            writer.writerow(dict(t=round(time.time(), 3), namespace=namespace, pod=pod, owner=who, event=event,
                                 detail=detail))
            f.flush()

    seen, finished_before = {}, set()

    def on_pod(ev):
        pod = ev["object"]
        who = owner(pod)
        if who is None:  # MinIO, monitor, RabbitMQ...
            return
        name, ns = pod.metadata.name, pod.metadata.namespace
        uid = pod.metadata.uid
        # A pod first seen already finished ended before this watch started (the watch skips the initial
        # list): KEDA's Job history cleanup deletes such pods mid-run. Its replayed transitions would be
        # stamped with the deletion time and its log is gone, so it is ignored.
        if uid in finished_before or (uid not in seen and ev["type"] != "ADDED"
                                      and pod.status.phase in ("Succeeded", "Failed")):
            finished_before.add(uid)
            if ev["type"] == "DELETED":
                finished_before.discard(uid)
            return
        known = seen.setdefault(uid, set())
        if ev["type"] == "ADDED":
            emit(ns, name, who, "created")
        for event, detail in transitions(pod):
            if event == "unready":
                if ("ready", "") not in known:
                    continue
                event = "not_ready"
            if (event, detail) not in known:
                known.add((event, detail))
                emit(ns, name, who, event, detail)
                if event == "container_end" and detail == "train":
                    threading.Thread(target=harvest, args=(core, ns, name, out / "telemetry.jsonl"), daemon=True).start()
        if ev["type"] == "DELETED":
            emit(ns, name, who, "deleted")
            seen.pop(uid, None)

    def on_event(ev):
        e = ev["object"]
        if e.involved_object.kind == "Pod" and (e.reason in ("Pulling", "Pulled", "Failed", "BackOff")
                                                or (e.reason or "").startswith("Resize")):
            emit(e.metadata.namespace, e.involved_object.name, "", e.reason.lower(), e.message)

    def on_revision(ev):
        if ev["type"] == "ADDED":
            emit("models", "", ev["object"]["metadata"]["name"], "revision_created")

    workers = [(custom.list_namespaced_custom_object, ("serving.knative.dev", "v1", "models", "revisions"), on_revision)]
    for ns in NAMESPACES:
        workers.append((core.list_namespaced_pod, (ns,), on_pod))
        workers.append((core.list_namespaced_event, (ns,), on_event))
    for stream, args, handle in workers:
        threading.Thread(target=watch_forever, args=(stream, args, handle), daemon=True).start()
    print(f"watching {NAMESPACES}, writing {out}", flush=True)
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
