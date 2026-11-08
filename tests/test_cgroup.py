import os

import pytest

from cgroup import cpu_quota_cores


@pytest.mark.parametrize("content,cores", [
    ("200000 100000\n", 2),
    ("400000 100000", 4),
    ("150000 100000", 1),   # 1.5 cores -> 1 thread: integer cores only
    ("50000 100000", 1),    # below one core -> still 1
    ("350000 100000", 3),
])
def test_v2(tmp_path, content, cores):
    (tmp_path / "cpu.max").write_text(content)
    assert cpu_quota_cores(tmp_path) == cores


def test_v2_unlimited(tmp_path):
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert cpu_quota_cores(tmp_path) == os.cpu_count()


@pytest.mark.parametrize("sub", ["cpu", ""])
def test_v1(tmp_path, sub):
    d = tmp_path / sub
    d.mkdir(exist_ok=True)
    (d / "cpu.cfs_quota_us").write_text("300000\n")
    (d / "cpu.cfs_period_us").write_text("100000\n")
    assert cpu_quota_cores(tmp_path) == 3


def test_v1_unlimited(tmp_path):
    (tmp_path / "cpu.cfs_quota_us").write_text("-1\n")
    (tmp_path / "cpu.cfs_period_us").write_text("100000\n")
    assert cpu_quota_cores(tmp_path) == os.cpu_count()


def test_no_cgroup(tmp_path):
    assert cpu_quota_cores(tmp_path) == os.cpu_count()


def test_rereads_after_resize(tmp_path):
    f = tmp_path / "cpu.max"
    f.write_text("200000 100000")
    assert cpu_quota_cores(tmp_path) == 2
    f.write_text("400000 100000")
    assert cpu_quota_cores(tmp_path) == 4
