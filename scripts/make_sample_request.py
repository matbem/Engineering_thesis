"""Write a KServe v1 request with N stratified test images and print their true labels."""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--test", default="data/eurosat/test_full.npz")
ap.add_argument("--manifest", default="data/eurosat/manifest.json")
ap.add_argument("--out", default="data/eurosat/sample_request.json")
ap.add_argument("-n", type=int, default=4)
args = ap.parse_args()

d = np.load(args.test)
classes = json.load(open(args.manifest))["classes"]
# first image of n distinct classes, so a wrong mapping is obvious
idx = [int(np.flatnonzero(d["y"] == c)[0]) for c in range(args.n)]
json.dump({"instances": d["x"][idx].tolist()}, open(args.out, "w"))
print("expected:", [int(d["y"][i]) for i in idx], [classes[d["y"][i]] for i in idx])
