"""Convert Pix2Pix and U-GAT-IT test outputs into the run layout of evaluate.py.

  <out>/<model>_seed<seed>/test_fake_B/<id>.png

Pix2Pix (official pytorch-CycleGAN-and-pix2pix, test.py):
  results/<name>/test_latest/images/<id>_fake_B.png
  python collect_external.py pix2pix --src results/pix2pix_seed0/test_latest/images \
      --testA CUFSF_data/processed/unaligned/testA --out runs --seed 0

  (run the official test.py with --num_test 1000; its default of 50 images is too few)

U-GAT-IT (official UGATIT-pytorch, --phase test):
  results/<dataset>/test/A2B_<n>.png, n = 1..944 in sorted testA order. Each file
  stacks 7 tiles vertically (UGATIT.py, test()): real_A, A2A heatmap, fake_A2A,
  A2B heatmap, fake_A2B, A2B2A heatmap, fake_A2B2A. The synthesized photo is
  fake_A2B, tile index 4 (0-based).
  python collect_external.py ugatit --src results/CUFSF/test \
      --testA CUFSF_data/processed/unaligned/testA --out runs --seed 0

After converting, open a few files and check that each fake matches its sketch.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

SIZE = 256
UGATIT_TILES = 7      # tiles stacked vertically in each U-GAT-IT test image
UGATIT_FAKE_A2B = 4   # 0-based index of the synthesized photo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["pix2pix", "ugatit"])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--testA", required=True, type=Path, help="testA folder used for testing")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    args = ap.parse_args()

    ids = sorted(p.stem for p in args.testA.glob("*.png"))
    dst = args.out / f"{args.kind}_seed{args.seed}" / "test_fake_B"
    dst.mkdir(parents=True, exist_ok=True)

    missing = []
    for n, i in enumerate(ids, start=1):
        if args.kind == "pix2pix":
            src = args.src / f"{i}_fake_B.png"
        else:
            src = args.src / f"A2B_{n}.png"
        if not src.exists():
            missing.append(src.name)
            continue
        img = Image.open(src).convert("RGB")
        if args.kind == "ugatit":
            if img.size != (SIZE, UGATIT_TILES * SIZE):
                sys.exit(f"{src.name}: unexpected size {img.size}, expected {SIZE}x{UGATIT_TILES * SIZE}")
            top = UGATIT_FAKE_A2B * SIZE
            img = img.crop((0, top, SIZE, top + SIZE))
        if img.size != (SIZE, SIZE):
            img = img.resize((SIZE, SIZE), Image.BICUBIC)
        img.save(dst / f"{i}.png")

    print(f"{len(ids) - len(missing)} / {len(ids)} images written to {dst}")
    if missing:
        sys.exit(f"missing {len(missing)} files, e.g. {missing[:5]}")


if __name__ == "__main__":
    main()
