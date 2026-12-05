"""Training curves from loss_log.csv (Reproduction_SPEC.md, P1-1).

  python plot_curves.py --runs /content/drive/MyDrive/sunetgan_runs \
      --models cyclegan netG_C netG_E netG_F sunetgan --out results/figures

For each loss term, plots the mean over seeds (line) and the min-max range
over seeds (band) against the iteration, one line per model, smoothed with a
moving average. Writes curves_<loss>.pdf/.png and curves.csv (the plotted data).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOSSES = {"loss_G_adv": "Adversarial loss of G", "loss_D_Y": "Loss of D_Y",
          "loss_cyc_X": "Cycle loss (sketch)", "loss_cyc_Y": "Cycle loss (photo)"}


def read_log(path):
    """Rows keyed by the global iteration; a later row for the same iteration
    (e.g. written again after a resume) replaces the earlier one."""
    by_iter = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            try:
                by_iter[int(r["iter"])] = [float(r[k]) for k in LOSSES]
            except (TypeError, ValueError):
                continue   # stray header or truncated line
    it = np.array(sorted(by_iter))
    vals = np.array([by_iter[i] for i in it]).reshape(len(it), len(LOSSES))
    return it, {k: vals[:, j] for j, k in enumerate(LOSSES)}


def smooth(y, k):
    if k <= 1 or len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--smooth", type=int, default=20, help="moving-average window, in logged points")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = {}
    for m in args.models:
        logs = [read_log(args.runs / f"{m}_seed{s}" / "loss_log.csv")
                for s in args.seeds if (args.runs / f"{m}_seed{s}" / "loss_log.csv").exists()]
        if not logs:
            print(f"no logs for {m}, skipped")
            continue
        # Align seeds on the iterations logged by all of them, not on row position.
        common = sorted(set.intersection(*(set(it.tolist()) for it, _ in logs)))
        stacked = {}
        for k in LOSSES:
            cols = []
            for it, L in logs:
                pos = {v: j for j, v in enumerate(it.tolist())}
                cols.append(L[k][[pos[c] for c in common]])
            stacked[k] = np.stack(cols)
        data[m] = (np.array(common), stacked, len(logs))

    rows = []
    for key, title in LOSSES.items():
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for m, (it, losses, n_seeds) in data.items():
            y = losses[key]
            mean, lo, hi = (smooth(v, args.smooth) for v in (y.mean(0), y.min(0), y.max(0)))
            x = it[len(it) - len(mean):]
            ax.plot(x, mean, label=f"{m} (n={n_seeds})", linewidth=1.2)
            ax.fill_between(x, lo, hi, alpha=0.2)
            rows += [[key, m, int(xi), f"{a:.5f}", f"{b:.5f}", f"{c:.5f}"] for xi, a, b, c in zip(x, mean, lo, hi)]
        ax.set_xlabel("Iteration")
        ax.set_ylabel(title)
        ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(args.out / f"curves_{key}.{ext}", dpi=300)
        plt.close(fig)

    with open(args.out / "curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["loss", "model", "iter", "mean", "min", "max"])
        w.writerows(rows)
    print(f"wrote curves to {args.out}")


if __name__ == "__main__":
    main()
