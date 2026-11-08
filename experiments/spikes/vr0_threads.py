"""VR0.4 spike: does changing torch.set_num_threads() mid-run speed up ResNet-50 training?

Runs the train.py step (batch 16, 64->224 interpolate, AdamW) on random data: 5 warm-up steps and 20 steps
at 2 threads, then 20 at 4 and 10 at 2 again. Run it in a one-off pod from the trainer image with
requests = limits = 4 CPU (see docs/spikes.md, VR0.4).
"""
import json, time, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
print(json.dumps({"cpu.max": open("/sys/fs/cgroup/cpu.max").read().strip(), "torch": torch.__version__}), flush=True)
torch.manual_seed(0)
net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2); net.fc = nn.Linear(2048, 10); net.train()
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
X = torch.rand(16, 64, 64, 3) * 255; Y = torch.randint(0, 10, (16,))
def step():
    x = F.interpolate(X.permute(0, 3, 1, 2) / 255.0, size=(224, 224), mode="bilinear", align_corners=False)
    loss = F.cross_entropy(net((x - mean) / std), Y); opt.zero_grad(); loss.backward(); opt.step(); return loss.item()
def seg(threads, n):
    torch.set_num_threads(threads); t = []
    for _ in range(n):
        t0 = time.perf_counter(); step(); t.append(time.perf_counter() - t0)
    r = {"threads": torch.get_num_threads(), "steps": n, "steps_per_s": n / sum(t), "median_step_s": sorted(t)[n // 2]}
    print(json.dumps(r), flush=True); return r
seg(2, 5)  # warm-up
a = seg(2, 20); b = seg(4, 20); c = seg(2, 10)
print(json.dumps({"speedup_2_to_4": b["steps_per_s"] / a["steps_per_s"], "back_to_2_ratio": c["steps_per_s"] / a["steps_per_s"]}), flush=True)
