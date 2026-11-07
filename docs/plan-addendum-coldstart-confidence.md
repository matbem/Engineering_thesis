# Plan addendum: symmetric cold start (wait-for-zero + gap_s) and predictor confidence

Addendum to `docs/plan-online-eval.md`. Read that plan first; this file only adds two patches.
It touches WS4 (monitor), WS5 (driver), WS6 (instrumentation) and the predictor image.
Do **Patch B before any measurement campaign**: it changes the predictor image digest, so cold-start
numbers measured before and after the change are not comparable.

---

## Patch A: deterministic, symmetric cold start for champion and candidate

### Problem
When the training Job deploys a candidate (new Knative revision), Knative's default `initial-scale: 1`
starts a pod immediately, and the pod stays up for about one stable window + scale-to-zero grace (~60–90 s).
Whether the candidate is cold or warm when block k+1 starts then depends on timing (training duration,
driver wait). The champion has been idle during training and is usually cold. Result: mixed cold/warm
samples, and an asymmetric shadow comparison (skewed p95 → biased SLO check in the promotion decision).

### Decision
Option B: **keep Knative defaults** (`initial-scale: 1`, no `allow-zero-initial-scale`). The deploy-time pod
start validates that the new artifact loads. Before each block, the driver waits until **all predictor pods of
the `eurosat` InferenceService are gone**, then waits `gap_s`, so champion and candidate both start cold.
Option A (`initial-scale: "0"`) is NOT implemented; it is described in the thesis only (WS8) as the
resource-minimal variant, with the downside that Knative marks the revision Ready without ever starting it.

### Tasks

A.1 **Driver: `wait_for_quiescence()`** (`experiments/driver.py`), called after `POST /block_done` and before
the next block's `GET /targets`. Conditions are checked in order, polling every 1 s:
1. No active Job from ScaledJob `eurosat-train` in namespace `pipeline` (no Job with `status.active > 0`), and
   no ready message left in queue `eurosat-retrain` (a retrain may have just been published and not yet picked up).
2. If the monitor reports a pending candidate: ISVC `models/eurosat` is `Ready=True` and
   `status.components.predictor.latestReadyRevision == latestCreatedRevision` (the candidate revision is ready).
3. **Zero predictor pods**: `kubectl get pods -n models -l serving.kserve.io/inferenceservice=eurosat` returns
   no pods, including `Terminating` ones. Verify the label selector on the cluster first; fall back to
   `serving.knative.dev/configuration=<ksvc config name>` if KServe v0.20 labels differ.
4. Then `sleep(gap_s)` (`--gap-s`, default 0 for X4; swept in X3).
Timeout: `--quiescence-timeout-s` (default 900). On timeout, abort the run with a clear error that names
the unmet condition. Never start a block silently in an unknown state.

A.2 **Run log.** For every block, write to `experiments/results/<run_id>/blocks.csv`:
`block, t_block_done, t_job_start, t_job_end, t_candidate_revision_created, t_candidate_deploy_pod_ready,
t_all_pods_zero, t_first_request, gap_s, quiescence_wait_s`. Wall-clock timestamps in ms.

A.3 **Shadow send semantics.** In shadow mode, send each image to champion and candidate **concurrently**
(two in-flight requests, `ThreadPoolExecutor(max_workers=2)` per image or an async client). Both cold starts
then begin at the same instant and compete for the same node resources symmetrically. Record this in the run
manifest (`shadow_mode: concurrent`). X1 micro-benchmarks still use a single revision (no contention).

A.4 **New measurement category: deploy-time start** (WS6 `podwatch.py` / `phases.py`). From pod events of the
candidate revision: `revision created → pod scheduled → storage-initializer done → container started → Ready`,
with no pending request. Report it next to the request-triggered cold start (L2). Expected: same phases,
minus activator buffering and the first request. Label rows `start_kind = deploy | request`.

A.5 **Monitor `/targets`** (WS4): also return `candidate_pending: bool` and the candidate revision name, so the
driver can evaluate condition 2 without parsing the ISVC itself (it may still read the ISVC to verify).

A.6 **Thesis note** (WS8): describe option A vs B as the trade-off between resource minimality
(no pod started on deploy) and deploy-time validation plus measurement determinism. Justify choosing B.

### Acceptance
- ✅ In a 5-block test run, the first request of every block (both roles) is classified as cold
  (`cold_flag=1`, and podwatch shows a pod created after `t_first_request`).
- ✅ `blocks.csv` shows `t_all_pods_zero < t_first_request` for every block.
- ✅ Deploy-time starts appear in `phases.csv` with `start_kind=deploy`, one per candidate deployment.
- ✅ Breaking the candidate artifact (e.g. truncated `model.onnx`) makes the deploy-time pod fail, and the
  driver aborts on quiescence condition 2 instead of evaluating a broken candidate.

---

## Patch B: predictor returns confidence (max softmax) alongside the class

### Problem
`predictor/model.py` returns only `logits.argmax(1)`. The monitor cannot compute a label-free drift signal
(mean max-softmax confidence per block).

### Tasks

B.1 **`predictor/model.py`**: compute a numerically stable softmax and return both keys; keep `predictions`
unchanged for backward compatibility:
```python
def predict(self, payload, headers=None, response_headers=None):
    x = np.asarray(payload["instances"], dtype=np.float32)          # (N, 64, 64, 3)
    logits = self.sess.run(None, {"images": x})[0]
    z = logits - logits.max(axis=1, keepdims=True)                  # stable softmax
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return {"predictions": p.argmax(1).tolist(),
            "confidence": p.max(1).round(6).tolist()}
```
B.2 **Image.** Rebuild the predictor image with a new tag (bump in `versions.env`), pin the digest, and update
`manifests/eurosat/02-servingruntime.yaml` plus `docs/versions.md`. Build inside minikube's docker daemon as
before (`imagePullPolicy: IfNotPresent`).
B.3 **Driver**: parse `confidence` and include it in every record posted to `/records`
(`{..., "pred": int, "confidence": float, ...}`), and in `requests.csv`.
B.4 **Monitor**: export gauge `live_mean_confidence{role, block}` and keep it in `monitor_state.json` history.
**Observation only.** It does NOT take part in the retrain trigger or the promotion decision (both stay
accuracy-based, as locked in the main plan). Plot it next to live accuracy for the drift scenario (X4) to show
whether confidence tracks accuracy under covariate drift.
B.5 `scripts/make_sample_request.py`: no change needed; update any test that asserts the exact response shape.

### Acceptance
- ✅ `curl` with `data/eurosat/sample_request.json` returns `predictions` and `confidence`, same length,
  confidence values in [0.1, 1.0].
- ✅ For 100 test images, `predictions` equal the previous image's output (argmax unchanged).
- ✅ Warm p50 latency is unchanged within noise (softmax over 10 classes is negligible); record before/after once.
- ✅ Grafana / Prometheus shows `live_mean_confidence` per block during a test run.
