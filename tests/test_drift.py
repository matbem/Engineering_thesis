import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from make_blocks_images import drift, load_schedule  # noqa: E402

X = np.random.default_rng(0).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)


def test_every_kind_is_uint8_and_deterministic():
    for kind in ("haze", "season", "illum", "blur", "noise"):
        a = drift(X, 0.5, kind, np.random.default_rng(1))
        b = drift(X, 0.5, kind, np.random.default_rng(1))
        assert a.dtype == np.uint8 and a.shape == X.shape and np.array_equal(a, b)
        assert not np.array_equal(a, X)


def test_zero_intensity_is_identity():
    assert drift(X, 0, "haze", np.random.default_rng(1)) is X


def test_schedule_ramp_base_and_default(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("- {blocks: [1, 3], kind: haze, t: [0.0, 0.8]}\n"
                    "- {blocks: [4, 4], kind: season, t: 0.5, base: {kind: haze, t: 0.8}}\n")
    got = load_schedule(path, 6)
    assert got[0] == {"kind": "clean", "t": 0.0}
    assert [b["t"] for b in got[1:4]] == [0.0, 0.4, 0.8]
    assert got[4]["base"] == {"kind": "haze", "t": 0.8}
    assert got[5] == {"kind": "clean", "t": 0.0}
