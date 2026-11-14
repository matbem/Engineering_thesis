| Layer | Time after patch | Source |
|---|---:|---|
| API accepts the patch | 0.017 s | `patch_rtt_s` |
| kubelet allocates 4 CPU | 0.040 s | `allocated_s` |
| cgroup quota = 4 CPU | 0.146 s | `cgroup_s` |
| `ResizeCompleted` event | 0.59 s | podevents |
| torch threads 2 → 4 (step 20) | **7.03 s** | `threads_s` |
| first step at the new rate | 8.16 s | telemetry `step_ends` |
| 5-step window ≥ 90 % of new rate | 12.51 s | `t90_s` |
