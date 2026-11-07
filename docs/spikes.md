# WS0 verification spikes

Run on 2026-11-02 against the live `thesis` cluster with a throwaway InferenceService `spike` in
namespace `models` (two existing ResNet-50 candidates, `block_00` and `block_01`, plus temporary
copies for extra revisions), removed afterwards. To tell the revisions apart, requests carried 12 test
images on which the two models disagree: a tag "serves model X" only if all 12 predictions match X.

## 0.1 Tag routing under Kourier: works

ISVC annotated `serving.kserve.io/enable-tag-routing: "true"`, `canaryTrafficPercent: 10`.
`status.components.predictor.traffic`:

| tag | percent | revision | url |
|---|---|---|---|
| `latest` | 10 | `spike-predictor-00002` | `http://latest-spike-predictor.models.192.168.49.2.sslip.io` |
| `prev` | 90 | `spike-predictor-00001` | `http://prev-spike-predictor.models.192.168.49.2.sslip.io` |

Through the Kourier NodePort with the matching `Host` header:

| Host | Result |
|---|---|
| `prev-spike-predictor...` | 200, 12/12 match the `block_00` model (champion) |
| `latest-spike-predictor...` | 200, 12/12 match the `block_01` model (candidate) |
| `spike-predictor...` | 200 (subject to the traffic split) |
| `spike.models...` (top-level ISVC URL) | 404, as expected without Istio |

Path is `/v1/models/<isvc name>:predict`. Each tag is its own revision, so **shadow evaluation of a
scaled-to-zero pair costs two cold starts**, one per revision.

## 0.2 Promote / rollback semantics: all three hold

| Step | Patch | Traffic after | Check |
|---|---|---|---|
| (b) rollback | `canaryTrafficPercent: 0` | `prev` 100 → rev 1, `latest` 0 → rev 2 | plain URL serves the champion |
| (c) new candidate after rollback | new `storageUri`, canary 10 | `prev` 90 → **rev 1**, `latest` 10 → rev 3 | split is champion vs new, rejected rev 2 is gone |
| (a) promote | `canaryTrafficPercent: null` | `latest` 100 → rev 3, **no `prev` tag** | plain URL serves rev 3 |
| next candidate after promote | new `storageUri`, canary 10 | `prev` 90 → rev 3, `latest` 10 → rev 4 | split is new champion vs new |

**Decision: `rollback()` patches `canaryTrafficPercent: 0`.** No champion revision is recreated, so
rollback itself costs no cold start. `spec.predictor.model.storageUri` keeps pointing at the rejected
model until the next candidate; that is cosmetic, because traffic follows the revision, so never read
the champion from the ISVC spec: `champion.json` is the source of truth.

Consequences for `tag_urls()`:

- After a promotion the `prev-` host answers **404**, so the champion URL is the `prev` tag if it
  exists, otherwise the plain predictor URL.
- After a rollback the `latest` tag still exists at 0% and still answers, so a tag's existence does
  not mean a candidate is pending. Only `candidate.json` says that.

## 0.3 Activator in path

`target-burst-capacity` default on this cluster is `211`; `container-concurrency-target-default` 100
at 70% utilisation gives 70 per pod. With warm pods the SKS stayed in `Proxy` mode, so the activator
stays in the warm request path. Excess burst capacity is `pods × 70 − 211`, still negative at
`maxReplicas: 3` (`210`), so the default is only on the safe side by a margin of 1.

**Decision: every ISVC sets `autoscaling.knative.dev/target-burst-capacity: "-1"`** (activator always
in path). Verified: the annotation reaches the Knative revision and SKS stays `Proxy`. Warm and cold
requests then share one data path, and a change of Knative default cannot move the warm baseline.

`kubectl get pods -n models -l serving.kserve.io/inferenceservice=eurosat` selects the predictor pods
on KServe v0.20 (addendum A.1), so the driver needs no `serving.knative.dev/configuration` fallback.

## Cluster drift found on the way

- Knative on the live cluster is **1.20.1** (net-kourier **1.20.0**). `versions.env` said
  `knative-v1.21.1`; it now pins the running versions, which sit one minor below KServe's tested 1.21.1.
- `config-autoscaler` holds only `_example`: the keys `cluster/03-knative.sh` patches
  (`scale-to-zero-grace-period` and friends) are not set live. The Knative defaults happen to equal the
  pinned values (30s, 0s, 60s, enabled), so behaviour matches, but only by coincidence.

The MinIO `datasets` bucket notification (`arn:minio:sqs::thesis:amqp`, prefix `eurosat/blocks/`) was
configured by hand: nothing in the repo creates it, so a rebuilt cluster does not have it.

## Deviations from `plan-online-eval.md`

- **Keep-alive worker not implemented.** §1 locks one message = one Job and defers `IDLE_TIMEOUT_S`, while
  WS2.3, 2.5, 2.8, X2 and X3 still describe it. The locked table won: no idle loop, warm state cache or
  `warm` label. X2 has L1 and L2 only, X3 sweeps serving only. Ack-after-success and the heartbeat thread
  (WS2.3, 2.4) are kept.
- **Bench mode stops after `train`**: it deploys nothing, so repetitions leave no revisions behind.
- **The ack runs on the main thread**, which owns the connection, so `add_callback_threadsafe` is not needed.
- **`SLO_P95_MS` counts warm requests only**: a cold start depends on the autoscaler, not the model.
- **`CANARY_PERCENT` is set on the ScaledJob**, because `deploy_canary` runs in the trainer, not the monitor.
- **New lineage** `eurosat-resnet50-online`; the old one stays in MinIO.

## Calibration caveat

`experiments/results/drift_calibration.csv` was measured on a champion trained on clean data, and predicted
haze correctly (82.1% at t = 0.8). The first end-to-end run then fell to 44.1% on `block_13`, against 13 pp
predicted for season. Season was not the cause: fine-tuning on one hazy block moves the model onto hazy data.
The `block_11` model scores 96.6% at haze t = 0.8 but 57.4% on clean images, and the old schedule removed the
haze at the same moment season started.

Blocks 13-17 now apply season t = 0.75 on top of haze t = 0.8. On the regenerated blocks the `block_11` model
goes from 93.0% (`block_12`) to 80.0% (`block_13`), a 13.0 pp drop (haze-adapted table:
`experiments/results/drift_calibration_haze_adapted.csv`). The drop must stay below `TAU`: `block_13` is the
first block after a promotion, so it sets the baseline and the `DELTA` rule cannot fire there.

The same forgetting applies to the revert at `block_18`, which removes both drifts at once. It is not
calibrated: it needs a champion trained on the new blocks 13-17. It was 78.3% in the first run, and is
expected to be lower now.
