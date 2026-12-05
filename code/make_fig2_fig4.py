"""Redraw Figure 2 (generator) and Figure 4 (ablation configurations) of the manuscript.

  python make_fig2_fig4.py --out <folder>        writes fig2.png/.pdf and fig4.png/.pdf

Figure 2 follows Table 1 of the manuscript (the re-implemented generator): spectral
normalization (SN) only in the two down-sampling convolutions and the three SP-SEA residual
blocks; decoder without SN; output stage ReflectionPad(3) -> Conv 7x7 -> Tanh.
Figure 4 follows Table 3: generator/discriminator names as in the table, plus a row for SUNetGAN.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "svg.fonttype": "none"})

BROWN, GREEN, YELLOW, CYAN = "#b5836b", "#c5e0b4", "#fff0a8", "#8fdcff"
EDGE, INK, GREY, RED = "#8a8a8a", "#111111", "#9a9a9a", "#d62728"


def box(ax, cx, cy, w, h, text, fc, fs=9, color=INK, weight="normal", ec=EDGE, lw=1.0, radius=0.08):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=color, fontweight=weight,
            zorder=3, linespacing=1.25)


def arrow(ax, pts, color=INK, lw=1.6, head=True, z=1):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    a, b = pts[-2], pts[-1]
    if head:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                                         shrinkA=0, shrinkB=0, mutation_scale=13), zorder=z)
    else:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=z)


def badge(ax, x, y, text="SN"):
    ax.text(x, y, text, ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", fc=RED, ec="none"))


def fig2(out):
    W, H = 9.0, 8.5
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    LX, RX, BW, BH = 1.6, 7.4, 3.0, 0.62
    dim = lambda x, y, t, ha="left": ax.text(x, y, t, fontsize=8.5, color="#333333", ha=ha, va="center",
                                                 style="italic", zorder=4)

    # encoder (left)
    ys = dict(inp=7.0, c7=6.1, d1=4.6, d2=3.1)
    box(ax, LX, ys["inp"], BW, BH, "Input sketch", BROWN, color="white", weight="bold")
    box(ax, LX, ys["c7"], BW, BH, "ReflectionPad(3)\nConv 7×7, BN, ReLU", YELLOW)
    box(ax, LX, ys["d1"], BW, BH, "Conv 3×3, s=2, BN, ReLU", YELLOW)
    box(ax, LX, ys["d2"], BW, BH, "Conv 3×3, s=2, BN, ReLU", YELLOW)
    for k in ("d1", "d2"):
        badge(ax, LX + BW / 2 - 0.22, ys[k] + BH / 2 - 0.02)
    for a, b, t in [("inp", "c7", "256×256×3"), ("c7", "d1", "256×256×64"), ("d1", "d2", "128×128×128")]:
        arrow(ax, [(LX, ys[a] - BH / 2), (LX, ys[b] + BH / 2)])
        dim(LX + 0.12, (ys[a] + ys[b]) / 2 + 0.02, t)

    # bottleneck (bottom centre)
    BNX, BNY = 4.5, 1.25
    box(ax, BNX, BNY, 3.3, 0.9, "SP-SEA ResNet block × 3\n(residual path + self-attention path)", CYAN)
    badge(ax, BNX + 1.65 - 0.22, BNY + 0.45 - 0.02)
    badge(ax, BNX + 1.65 - 0.62, BNY + 0.45 - 0.02, "SA")
    arrow(ax, [(LX, ys["d2"] - BH / 2), (LX, BNY), (BNX - 1.65, BNY)])
    dim(LX + 0.12, 2.15, "64×64×256")

    # decoder (right)
    yr = dict(out=7.9, d5=7.0, d4=6.1, d3=5.35, d2=4.6, d1=3.1)
    box(ax, RX, yr["out"], BW, BH, "Output photo", BROWN, color="white", weight="bold")
    box(ax, RX, yr["d5"], BW, BH, "ReflectionPad(3)\nConv 7×7 → Tanh", YELLOW)
    box(ax, RX, yr["d4"], BW, BH, "concat(x8, x1): 128 ch\nConv 3×3 × 2, BN, ReLU", YELLOW, fs=8.5)
    box(ax, RX, yr["d3"], BW, BH - 0.07, "ConvTranspose 3×3, s=2, BN, ReLU", YELLOW)
    box(ax, RX, yr["d2"], BW, BH, "concat(x5, x2): 256 ch\nConv 3×3 × 2, BN, ReLU", YELLOW, fs=8.5)
    box(ax, RX, yr["d1"], BW, BH, "concat(x4, x3): 512 ch\nConvTranspose 3×3, s=2, BN, ReLU", YELLOW, fs=8.5)
    order = ["d1", "d2", "d3", "d4", "d5", "out"]
    labels = {("d1", "d2"): "128×128×128", ("d2", "d3"): "128×128×128", ("d3", "d4"): "256×256×64",
              ("d4", "d5"): "256×256×64", ("d5", "out"): "256×256×3"}
    for a, b in zip(order[:-1], order[1:]):
        ha = BH / 2 if a != "d3" else (BH - 0.07) / 2
        hb = BH / 2 if b != "d3" else (BH - 0.07) / 2
        arrow(ax, [(RX, yr[a] + ha), (RX, yr[b] - hb)])
        dim(RX + 0.12, (yr[a] + yr[b]) / 2 + (0.0 if (a, b) != ("d2", "d3") else 0.0), labels[(a, b)])

    # bottleneck -> decoder (x4) and skip connections (grey)
    arrow(ax, [(BNX + 1.65, BNY), (RX, BNY), (RX, yr["d1"] - BH / 2)])
    dim(RX + 0.12, 2.15, "x4: 64×64×256")
    skips = [(ys["c7"], yr["d4"], "x1: 256×256×64"), (ys["d1"], yr["d2"], "x2: 128×128×128"),
             (ys["d2"], yr["d1"], "x3: 64×64×256")]
    for yl, yrr, t in skips:
        arrow(ax, [(LX + BW / 2, yl), (RX - BW / 2, yrr)], color=GREY, lw=2.2)
        dim((LX + RX) / 2, yl + 0.18 if yl == yrr else yl + 0.18, t, ha="center")
    # x5 / x8 are decoder outputs that are concatenated in the following block
    ax.text(RX - BW / 2 - 0.1, (yr["d2"] + yr["d3"]) / 2 + 0.03, "x5", fontsize=8, ha="right", va="center", color="#333333")
    ax.text(RX - BW / 2 - 0.1, (yr["d4"] + yr["d3"]) / 2 + 0.03, "x8", fontsize=8, ha="right", va="center", color="#333333")

    ax.text(0.05, 0.32, "SN, spectral normalization (only where marked);  SA, self-attention;  BN, batch normalization;  "
            "s, stride.\nx1–x8: intermediate feature maps (see Table 1). Grey arrows: skip connections (concatenation).",
            fontsize=8.5, color="#333333", ha="left", va="center", linespacing=1.4)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2.{ext}", dpi=220)
    plt.close(fig)


def fig4(out):
    W, H = 14.2, 8.9
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    groups = [
        ("Group 1", "Effect of Self-Attention (SA)", "netG", [("ResNet-9", "CycleGAN"), ("ResNet-9 + SA", "netG_D")]),
        ("Group 2", "Effect of U-Net", "netG",
         [("ResNet-9", "CycleGAN"), ("U-Net-256", "netG_A"), ("SUNet", "netG_B")]),
        ("Group 3", "Effect of SN in Generator", "netG",
         [("SUNet + SA", "netG_C"), ("SUNet + SA + SN (partial)", "netG_E"), ("SUNet + SA + SN (full)", "netG_F")]),
        ("Group 4", "Effect of SN in Discriminator\n(ResNet-9 generator)", "netD",
         [("PatchGAN", "CycleGAN"), ("SN-PatchGAN", "netD_A")]),
        ("Group 5", "Full combination", "netG + netD",
         [("netG_F + SN-PatchGAN", "SUNetGAN")]),
    ]
    n = sum(len(g[3]) for g in groups)
    rh, gap = 0.58, 0.14
    total = n * rh + (len(groups) - 1) * gap * 2 + (n - len(groups)) * 0.12
    y = H - 0.3
    LINE = "#b5b5b5"
    X_ROOT, X_G, X_D, X_T, X_C, X_M = 1.05, 2.95, 5.15, 7.6, 10.5, 13.1
    centers = []
    for gi, (gname, desc, tag, rows) in enumerate(groups):
        ys = []
        for ri, (cfg, model) in enumerate(rows):
            ys.append(y - rh / 2)
            y -= rh + 0.12
        y += 0.12 - gap * 2
        gy = sum(ys) / len(ys)
        centers.append(gy)
        box(ax, X_G, gy, 1.3, 0.62, gname, "#4a6fa5", color="white", fs=12, weight="bold", ec="#3d5a80")
        box(ax, X_D, gy, 2.7, 0.78 if "\n" in desc else 0.62, desc, "white", fs=10.5, ec="#c8c8c8")
        tagfc, tagc = ("#d6ecf3", "#14505f") if tag != "netG" else ("#f5eecb", "#5b4b00")
        box(ax, X_T, gy, 1.25, 0.5, tag, tagfc, color=tagc, fs=11, weight="bold", ec="#c8bd86" if tag == "netG" else "#7bb8c8")
        ax.plot([X_G + 0.65, X_D - 1.35], [gy, gy], color=LINE, lw=1.4, zorder=1)
        ax.plot([X_D + 1.35, X_T - 0.625], [gy, gy], color=LINE, lw=1.4, zorder=1)
        # tag -> config rows bracket
        bx = X_T + 1.0
        ax.plot([X_T + 0.625, bx], [gy, gy], color=LINE, lw=1.4, zorder=1)
        if len(ys) > 1:
            ax.plot([bx, bx], [ys[0], ys[-1]], color=LINE, lw=1.4, zorder=1)
        for (cfg, model), yy in zip(rows, ys):
            ax.plot([bx, X_C - 1.5], [yy, yy], color=LINE, lw=1.4, zorder=1)
            box(ax, X_C, yy, 3.0, rh, cfg, "#f0f0f0", fs=10.5, ec="#b5b5b5", lw=1.4)
            ax.plot([X_C + 1.5, X_M - 0.75], [yy, yy], color="#3cb878", lw=2.4, zorder=1)
            bold = model == "SUNetGAN"
            box(ax, X_M, yy, 1.5, rh, model, "white", fs=11, weight="bold", ec="#b5b5b5" if not bold else "#3d5a80",
                lw=1.4 if not bold else 2.2)
    box(ax, X_ROOT, sum(centers) / len(centers), 1.7, 1.1, "Experimental\nSetup", "#3d5a80", color="white", fs=13,
        weight="bold", ec="#2f4764")
    rx = X_G - 1.0
    ax.plot([X_ROOT + 0.85, rx], [sum(centers) / len(centers)] * 2, color=LINE, lw=1.4, zorder=1)
    ax.plot([rx, rx], [centers[0], centers[-1]], color=LINE, lw=1.4, zorder=1)
    for c in centers:
        ax.plot([rx, X_G - 0.65], [c, c], color=LINE, lw=1.4, zorder=1)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig4.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig2(a.out)
    fig4(a.out)
    print("wrote", *(p.name for p in sorted(a.out.glob("fig[24].*"))))
