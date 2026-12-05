import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments/x4"))
import driver  # noqa: E402


class Clocks:
    def __init__(self):
        self.w = self.m = 1000.0

    def advance(self, s, sleep=0.0):
        """s seconds of normal running, plus `sleep` seconds of host suspend (wall clock only)."""
        self.w += s + sleep
        self.m += s


def test_suspend_longer_than_threshold_is_flagged():
    c = Clocks()
    watch = driver.ClockWatch(wall=lambda: c.w, mono=lambda: c.m)
    c.advance(100)
    assert watch.check()[0] == ""
    c.advance(100, sleep=driver.CLOCK_JUMP_S + 60)
    warning, block_s = watch.check()
    assert "host sleep" in warning and block_s == 100


def test_short_jitter_is_not_flagged():
    c = Clocks()
    watch = driver.ClockWatch(wall=lambda: c.w, mono=lambda: c.m)
    c.advance(100, sleep=1)
    assert watch.check()[0] == ""


def test_block_ten_times_slower_than_median_is_flagged():
    c = Clocks()
    watch = driver.ClockWatch(wall=lambda: c.w, mono=lambda: c.m)
    for _ in range(3):
        c.advance(100)
        assert watch.check()[0] == ""
    c.advance(100 * driver.SLOW_FACTOR + 1)
    assert "median" in watch.check()[0]


def test_real_sleep_produces_warning(monkeypatch):
    """A forced sleep longer than the threshold, with the monotonic clock held still as during a suspend."""
    import time
    monkeypatch.setattr(driver, "CLOCK_JUMP_S", 0.05)
    frozen = time.monotonic()
    watch = driver.ClockWatch(mono=lambda: frozen)
    time.sleep(0.2)
    assert "host sleep" in watch.check()[0]
