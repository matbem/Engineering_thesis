"""CPU quota of this container, read from the cgroup, so torch can follow an in-place resize.

Kubernetes writes the CPU limit into the cgroup (`cpu.max` on v2, `cpu.cfs_quota_us` / `cpu.cfs_period_us`
on v1). A `PATCH pods/<p>/resize` rewrites it while the process keeps running, so re-reading these files
is how the trainer notices that it got more cores. Kept free of torch so it can be unit-tested alone.
"""
import math
import os
from pathlib import Path

CGROUP_ROOT = Path(os.getenv("CGROUP_ROOT", "/sys/fs/cgroup"))


def _cores(quota, period):
    return max(1, math.floor(quota / period))


def cpu_quota_cores(root=None):
    """Whole cores the container may use: floor(quota / period), at least 1; os.cpu_count() when unlimited."""
    root = Path(root or CGROUP_ROOT)
    v2 = root / "cpu.max"
    if v2.exists():
        quota, period = v2.read_text().split()
        return (os.cpu_count() or 1) if quota == "max" else _cores(int(quota), int(period))
    quota_file, period_file = root / "cpu" / "cpu.cfs_quota_us", root / "cpu" / "cpu.cfs_period_us"
    if not quota_file.exists():
        quota_file, period_file = root / "cpu.cfs_quota_us", root / "cpu.cfs_period_us"
    if quota_file.exists():
        quota = int(quota_file.read_text())
        return (os.cpu_count() or 1) if quota < 0 else _cores(quota, int(period_file.read_text()))
    return os.cpu_count() or 1
