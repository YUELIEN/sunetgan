"""Plot training-loss curves of all finished runs into D:\\...\\figures\\*.png.

  fig1_own_cycle_by_model.png   cycle loss of each own model, one line per seed
  fig2_own_models_compared.png  seed-mean cycle / generator-adversarial / discriminator loss, all models
  fig3_baselines.png            U-GAT-IT and Pix2Pix training losses, one line per seed

Usage:  python plot_losses.py [--root .]
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Reference palette, categorical slots in fixed order (light surface).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MODELS = ["sunetgan", "cyclegan", "netD_A", "netG_A", "netG_B", "netG_C", "netG_D", "netG_E", "netG_F"]
SEEDS = (0, 1, 2)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Microsoft JhengHei", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "regular", "axes.titlecolor": INK,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
})


def own_epoch_means(runs: Path, model: str, seed: int):
    f = runs / f"{model}_seed{seed}" / "loss_log.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d["cycle"] = d.loss_cyc_X + d.loss_cyc_Y
    d["G_adv"] = (d.loss_G_adv + d.loss_F_adv) / 2
    d["D"] = (d.loss_D_Y + d.loss_D_X) / 2
    return d.groupby("epoch")[["cycle", "G_adv", "D"]].mean()


def tidy(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)


def fig1(runs: Path, out: Path):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, MODELS):
        for s in SEEDS:
            d = own_epoch_means(runs, m, s)
            if d is not None:
                ax.plot(d.index, d.cycle.rolling(5, min_periods=1).mean(), color=SERIES[s], label=f"seed {s}")
        ax.set_title(m, loc="left")
        tidy(ax, "", "")
    for ax in axes[:, 0]:
        ax.set_ylabel("cycle loss (X + Y)")
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Cycle-consistency loss per model (epoch mean, 5-epoch smoothing)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig2(runs: Path, out: Path):
    cols = [("cycle", "cycle loss (X + Y)"), ("G_adv", "generator adversarial loss"), ("D", "discriminator loss")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
    for m, color in zip(MODELS, SERIES):
        ds = [d for d in (own_epoch_means(runs, m, s) for s in SEEDS) if d is not None]
        if not ds:
            continue
        mean = pd.concat(ds).groupby(level=0).mean()
        for ax, (c, _) in zip(axes, cols):
            ax.plot(mean.index, mean[c].rolling(5, min_periods=1).mean(), color=color, label=m)
    for ax, (_, title) in zip(axes, cols):
        ax.set_title(title, loc="left")
        tidy(ax, "epoch", "")
    axes[0].legend(loc="upper right", ncol=2)
    fig.suptitle("Own models compared (mean of seeds 0-2, 5-epoch smoothing)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def ugatit(logs: Path, seed: int):
    # latest complete log of the seed (more than 40000 iterations)
    best = None
    for f in sorted(logs.glob(f"ugatit_seed{seed}_train_*.log")):
        rows = [(int(m[1]), float(m[2]), float(m[3])) for m in
                (re.match(r"\[\s*(\d+)/50000\].*d_loss: ([\d.eE+-]+), g_loss: ([\d.eE+-]+)", ln) for ln in
                 f.read_text(errors="ignore").splitlines()) if m]
        if rows and rows[-1][0] >= 40000:
            best = pd.DataFrame(rows, columns=["iter", "d_loss", "g_loss"]).drop_duplicates("iter", keep="last")
    return best


def pix2pix(ckpt: Path, seed: int):
    f = ckpt / f"pix2pix_seed{seed}" / "loss_log.txt"
    if not f.exists():
        return None
    rows = []
    for ln in f.read_text(errors="ignore").splitlines():
        m = re.search(r"epoch: (\d+), iters: (\d+).*G_GAN: ([\d.]+), G_L1: ([\d.]+), D_real: ([\d.]+), D_fake: ([\d.]+)", ln)
        if m:
            e, _, gg, gl, dr, df = (float(x) for x in m.groups())
            rows.append((e, gg, gl, (dr + df) / 2))
    return pd.DataFrame(rows, columns=["epoch", "G_GAN", "G_L1", "D"]).groupby("epoch").mean()


def fig3(root: Path, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for s in SEEDS:
        u = ugatit(root / "external" / "logs", s)
        if u is not None:
            u = u.set_index("iter")
            axes[0, 0].plot(u.index, u.g_loss.rolling(500, min_periods=1).mean(), color=SERIES[s], label=f"seed {s}")
            axes[0, 1].plot(u.index, u.d_loss.rolling(500, min_periods=1).mean(), color=SERIES[s], label=f"seed {s}")
        p = pix2pix(root / "external" / "p2p_checkpoints", s)
        if p is not None:
            axes[1, 0].plot(p.index, p.G_L1.rolling(5, min_periods=1).mean(), color=SERIES[s], label=f"seed {s}")
            axes[1, 1].plot(p.index, p.D.rolling(5, min_periods=1).mean(), color=SERIES[s], label=f"seed {s}")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("U-GAT-IT generator loss (log scale, 500-iter mean)", loc="left")
    axes[0, 1].set_title("U-GAT-IT discriminator loss (500-iter mean)", loc="left")
    axes[1, 0].set_title("Pix2Pix L1 loss (5-epoch mean)", loc="left")
    axes[1, 1].set_title("Pix2Pix discriminator loss, (real + fake) / 2", loc="left")
    tidy(axes[0, 0], "iteration", "")
    tidy(axes[0, 1], "iteration", "")
    tidy(axes[1, 0], "epoch", "")
    tidy(axes[1, 1], "epoch", "")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Baselines: training losses by seed", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    root = Path(a.root)
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    fig1(root / "runs", figs / "fig1_own_cycle_by_model.png")
    fig2(root / "runs", figs / "fig2_own_models_compared.png")
    fig3(root, figs / "fig3_baselines.png")
    print("wrote", *sorted(p.name for p in figs.glob("fig*.png")), sep="\n  ")


if __name__ == "__main__":
    main()
