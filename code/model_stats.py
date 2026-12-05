"""Parameter counts and inference time of every generator/discriminator (SPEC P1-2).

  python model_stats.py --out results/model_stats.csv

Inference time: one 256x256 image, batch size 1, generator only, mean over
--repeats forward passes after --warmup passes, in training mode as in test.py.
On CPU the time is reported but should not go into the paper.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "sunetgan"))
import networks  # noqa: E402
from train import PRESETS  # noqa: E402


@torch.no_grad()
def time_forward(net, device, warmup, repeats):
    x = torch.randn(1, 3, 256, 256, device=device)
    for _ in range(warmup):
        net(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(repeats):
        net(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / repeats * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("model_stats.csv"))
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--no-timing", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    rows = []
    for model, (g, d) in PRESETS.items():
        torch.manual_seed(0)
        G = networks.define_G(g).to(device).train()
        D = networks.define_D(d)
        ms = float("nan") if args.no_timing else time_forward(G, device, args.warmup, args.repeats)
        rows.append({"model": model, "netG": g, "netD": d,
                     "params_G": networks.count_params(G), "params_D": networks.count_params(D),
                     "infer_ms": f"{ms:.2f}", "device": gpu})
        print(f"{model:9s} G={g:14s} {rows[-1]['params_G'] / 1e6:6.2f}M  D={d:5s} "
              f"{rows[-1]['params_D'] / 1e6:5.2f}M  {ms:7.2f} ms/img")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
