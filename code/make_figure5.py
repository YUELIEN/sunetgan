"""Qualitative comparison figure (Figure 5 of the manuscript).

  python make_figure5.py --processed CUFSF_data/processed \
      --runs /content/drive/MyDrive/sunetgan_runs --out results/figures/fig5.png

Rows: test subjects. They are drawn at random from the test set with a fixed
seed (--pick-seed), not chosen by looking at the results, unless --ids is given.
Columns: input sketch, ground-truth photo, then one column per method (seed 0
run by default), with column labels.

FERET release agreement: at most 15 FERET images per publication. Each row
shows one real FERET photo, so --rows is limited to 15 (keep the total over all
figures of the paper within 15).
"""
import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEFAULT_METHODS = [("cyclegan", "CycleGAN"), ("pix2pix", "Pix2Pix"),
                   ("ugatit", "U-GAT-IT"), ("sunetgan", "SUNetGAN")]


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--pick-seed", type=int, default=0)
    ap.add_argument("--ids", nargs="*", help="explicit test IDs instead of a random pick")
    ap.add_argument("--run-seed", type=int, default=0, help="which training seed to show")
    ap.add_argument("--methods", nargs="*", help="run prefixes, e.g. cyclegan pix2pix ugatit sunetgan")
    ap.add_argument("--feret-ledger", type=Path, default=None,
                    help="file listing the FERET subjects shown anywhere in the paper, shared by all figures "
                         "(default: feret_images_in_paper.txt next to --out)")
    args = ap.parse_args()
    if args.feret_ledger is None:
        args.feret_ledger = args.out.parent / "feret_images_in_paper.txt"

    if args.rows > 15:
        sys.exit("FERET release agreement: no more than 15 FERET images per publication")
    test_dir = args.processed / "unaligned"
    if args.ids:
        ids = args.ids
    else:
        all_ids = sorted(p.stem for p in (test_dir / "testA").glob("*.png"))
        random.Random(args.pick_seed).shuffle(all_ids)
        ids = sorted(all_ids[:args.rows])
    # Paper-wide budget: the ledger records "<subject> <figure file>" for every
    # FERET photo shown in the paper (add Figure 1's subject by hand). Entries of
    # this figure are replaced when it is regenerated; the union must stay <= 15.
    entries = []
    if args.feret_ledger.exists():
        entries = [l.split() for l in args.feret_ledger.read_text().splitlines()
                   if l.strip() and not l.startswith("#")]
    entries = [e for e in entries if len(e) < 2 or e[1] != args.out.name]
    used = {e[0] for e in entries}
    if len(used | set(ids)) > 15:
        sys.exit(f"FERET budget exceeded: {len(used)} subjects already in {args.feret_ledger}, "
                 f"{len(set(ids) - used)} new; at most 15 FERET images per publication")
    methods = [(m, dict(DEFAULT_METHODS).get(m, m)) for m in args.methods] if args.methods else DEFAULT_METHODS

    cols = [("Sketch", lambda i: test_dir / "testA" / f"{i}.png"),
            ("Ground truth", lambda i: test_dir / "testB" / f"{i}.png")]
    for run, label in methods:
        cols.append((label, lambda i, r=run: args.runs / f"{r}_seed{args.run_seed}" / "test_fake_B" / f"{i}.png"))

    tile, gap, head = 256, 6, 44
    W = len(cols) * tile + (len(cols) - 1) * gap
    H = head + len(ids) * tile + (len(ids) - 1) * gap
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    f = font(26)
    for c, (label, path_of) in enumerate(cols):
        x = c * (tile + gap)
        tw = draw.textlength(label, font=f)
        draw.text((x + (tile - tw) / 2, 8), label, fill="black", font=f)
        for r, i in enumerate(ids):
            p = path_of(i)
            if not p.exists():
                sys.exit(f"missing {p}")
            sheet.paste(Image.open(p).convert("RGB").resize((tile, tile)), (x, head + r * (tile + gap)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, dpi=(300, 300))
    (args.out.with_suffix(".txt")).write_text(
        "test IDs: " + " ".join(ids) + f"\npick seed: {args.pick_seed}\nrun seed: {args.run_seed}\n"
        "columns: " + ", ".join(c[0] for c in cols) + "\n")
    args.feret_ledger.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# FERET subjects whose photo appears in the paper (limit 15): <subject> <figure>"]
    lines += [" ".join(e) for e in entries] + [f"{i} {args.out.name}" for i in ids]
    args.feret_ledger.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} with subjects {ids}; FERET subjects in paper: {len(used | set(ids))}/15")


if __name__ == "__main__":
    main()
