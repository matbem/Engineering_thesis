#!/usr/bin/env python3
"""Cut EuroSAT RGB into a fixed stratified test set + N stratified data blocks (variant A).

Every block contains all 10 classes in the same proportions as the full dataset, and block sizes
differ by at most one image, so retraining jobs see comparable amounts of data.

Blocks get seeded covariate drift per --drift-schedule, so class balance is unaffected. test_full.npz
stays clean: it is the forgetting check, never a decision input.

Outputs (local only; the driver uploads blocks one at a time):
  test_full.npz        x: uint8 [N,64,64,3], y: int64 [N] (global class ids), names: str [N]
  block_XX.npz         same keys
  manifest.json        source, checksums, seed, classes, per-block class counts, drift parameters
"""
import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter

# Same archive and checksum torchvision.datasets.EuroSAT uses (pinned Hugging Face commit).
URL = ("https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
       "c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip")
MD5 = "c8fa014336c82ac7804f0398fcb19387"

# Strength of each drift kind at t = 1, set with experiments/x4/calibrate_drift.py
HAZE_MAX = 0.34
SEASON_MAX = 0.2
ILLUM_DARK_MAX = 0.2
ILLUM_CONTRAST_MAX = 0.2
BLUR_MAX_SIGMA = 0.7
NOISE_MAX_STD = 3.0


def drift(x, t, kind, rng):
    """Covariate shift of intensity t in [0, 1] on uint8 [N,64,64,3]. Same input + rng state = same bytes."""
    if kind == "clean" or t == 0:
        return x
    if kind == "blur":  # PIL blurs the two spatial axes only
        sigma = BLUR_MAX_SIGMA * t
        return np.stack([np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(sigma))) for img in x])
    f = x.astype(np.float32)
    if kind == "haze":  # blend toward bright grey
        f = f * (1 - HAZE_MAX * t) + 200 * HAZE_MAX * t
    elif kind == "season":  # lower G, raise R
        f = f * np.array([1 + SEASON_MAX * t, 1 - SEASON_MAX * t, 1], np.float32)
    elif kind == "illum":  # darker, lower contrast
        mean = f.mean(axis=(1, 2), keepdims=True)
        f = (mean + (f - mean) * (1 - ILLUM_CONTRAST_MAX * t)) * (1 - ILLUM_DARK_MAX * t)
    elif kind == "noise":
        f = f + rng.normal(0, NOISE_MAX_STD * t, f.shape)
    else:
        raise ValueError(f"unknown drift kind: {kind}")
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def load_schedule(path, n_blocks):
    """Schedule entries cover an inclusive block range; a [from, to] t is linear across the range.
    An optional base {kind, t} is applied first, so a new drift can arrive on top of an existing one.
    Blocks no entry covers are clean. Returns [{kind, t[, base]}] per block."""
    out = [{"kind": "clean", "t": 0.0} for _ in range(n_blocks)]
    for e in yaml.safe_load(Path(path).read_text()):
        first, last = e["blocks"]
        lo, hi = e["t"] if isinstance(e.get("t"), list) else (e.get("t", 0.0),) * 2
        for b in range(first, min(last, n_blocks - 1) + 1):
            frac = (b - first) / max(1, last - first)
            out[b] = {"kind": e["kind"], "t": round(lo + (hi - lo) * frac, 4)}
            if "base" in e:
                out[b]["base"] = e["base"]
    return out


def file_hash(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(zip_path):
    if not zip_path.exists():
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, zip_path)
    md5 = file_hash(zip_path, "md5")
    if md5 != MD5:
        raise SystemExit(f"md5 mismatch: got {md5}, expected {MD5}; delete {zip_path} and retry")


def load_images(zip_path):
    """Read every <Class>/<file>.jpg straight from the zip. Class ids = sorted class names,
    the same order torchvision's ImageFolder uses."""
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".jpg"))
        classes = sorted({Path(n).parent.name for n in names})
        cid = {c: i for i, c in enumerate(classes)}
        x = np.empty((len(names), 64, 64, 3), np.uint8)
        for i, n in enumerate(names):
            img = np.asarray(Image.open(io.BytesIO(zf.read(n))).convert("RGB"))
            if img.shape != (64, 64, 3):
                raise SystemExit(f"unexpected shape {img.shape} for {n}")
            x[i] = img
    y = np.array([cid[Path(n).parent.name] for n in names], np.int64)
    return x, y, np.array([Path(n).name for n in names]), classes


def split(y, n_blocks, test_frac, seed):
    """Per class: shuffle, take test_frac for test, deal the rest round-robin into blocks.
    The round-robin offset carries over between classes, so block totals differ by <= 1."""
    rng = np.random.default_rng(seed)
    test, blocks, offset = [], [[] for _ in range(n_blocks)], 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_test = round(len(idx) * test_frac)
        test.extend(idx[:n_test])
        for j, i in enumerate(idx[n_test:]):
            blocks[(offset + j) % n_blocks].append(i)
        offset = (offset + len(idx) - n_test) % n_blocks
    return np.sort(test), [np.sort(b) for b in blocks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/raw/EuroSAT.zip")
    ap.add_argument("--out", default="data/eurosat")
    ap.add_argument("--n-blocks", type=int, default=21)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drift-schedule", default="data/drift_schedule.yaml")
    a = ap.parse_args()

    zip_path, out = Path(a.zip), Path(a.out)
    fetch(zip_path)
    x, y, names, classes = load_images(zip_path)
    if len(classes) != 10:
        raise SystemExit(f"expected 10 classes, found {classes}")
    test, blocks = split(y, a.n_blocks, a.test_frac, a.seed)

    out.mkdir(parents=True, exist_ok=True)

    schedule = load_schedule(a.drift_schedule, a.n_blocks)
    previous = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}

    def save(name, idx, spec=None, block=None):
        pixels = x[idx]
        if spec:  # own stream per block, so editing one block's drift leaves the others untouched
            rng = np.random.default_rng([a.seed, block])
            if "base" in spec:
                pixels = drift(pixels, spec["base"]["t"], spec["base"]["kind"], rng)
            pixels = drift(pixels, spec["t"], spec["kind"], rng)
        np.savez_compressed(out / f"{name}.npz", x=pixels, y=y[idx], names=names[idx])
        return {"name": name, "n": int(len(idx)), "drift": spec or {"kind": "clean", "t": 0.0},
                "sha256": file_hash(out / f"{name}.npz", "sha256"),
                "per_class": np.bincount(y[idx], minlength=len(classes)).tolist()}

    manifest = {
        "source": URL,
        "md5": MD5,
        "sha256": file_hash(zip_path, "sha256"),
        "seed": a.seed,
        "test_frac": a.test_frac,
        "classes": classes,
        "dataset_per_class": np.bincount(y, minlength=len(classes)).tolist(),
        "test": save("test_full", test),
        "blocks": [save(f"block_{i:02d}", b, schedule[i], i) for i, b in enumerate(blocks)],
    }
    params = {"haze_max": HAZE_MAX, "season_max": SEASON_MAX, "illum_dark_max": ILLUM_DARK_MAX,
              "illum_contrast_max": ILLUM_CONTRAST_MAX, "blur_max_sigma": BLUR_MAX_SIGMA,
              "noise_max_std": NOISE_MAX_STD}
    same_inputs = (previous.get("seed") == a.seed and previous.get("drift_schedule") == schedule
                   and previous.get("drift_params") == params)
    if same_inputs and previous["sha256"] == manifest["sha256"]:
        for old, new in zip(previous["blocks"], manifest["blocks"]):
            if old["sha256"] != new["sha256"]:
                raise SystemExit(f"{new['name']}: not byte-identical to the previous run with the same seed")
    manifest["drift_schedule"] = schedule
    manifest["drift_params"] = params
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"classes: {classes}")
    print(f"dataset per class: {manifest['dataset_per_class']}  total={len(y)}")
    print(f"test_full: n={manifest['test']['n']}  per_class={manifest['test']['per_class']}")
    for b in manifest["blocks"]:
        print(f"{b['name']}: n={b['n']}  drift={b['drift']}  per_class={b['per_class']}")


if __name__ == "__main__":
    main()