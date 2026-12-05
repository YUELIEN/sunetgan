"""Acceptance checks for the preprocessed data (Reproduction_SPEC.md, section 5.1).

  python check_data.py --processed CUFSF_data/processed

Checks:
  - split.json: 250 train / 944 test, no subject in both
  - unaligned/{trainA,trainB,testA,testB} and aligned/{train,test} contain exactly
    the files listed in split.json, all 256x256 (aligned: 512x256)
  - problems.txt is empty
Writes check_pairs.png: 20 random test pairs (sketch | photo) for the visual
check that the eyes line up and that each sketch shows the same person.
check_pairs.png contains FERET photos: keep it private (FERET release agreement),
like everything else under the processed folder.
Exit code 1 if any check fails.
"""
import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=250)
    ap.add_argument("--n-test", type=int, default=944,
                    help="expected test pairs (944 = 1,194 - 250; less if --exclude-missing was used)")
    ap.add_argument("--sketch-only", action="store_true", help="skip photo folders (before FERET arrives)")
    args = ap.parse_args()
    root = args.processed
    errors = []

    split = json.loads((root / "split.json").read_text())
    train, test = set(split["train"]), set(split["test"])
    excluded = split.get("excluded_missing_photo", [])
    if excluded:
        print(f"NOTE: {len(excluded)} subjects were excluded for missing photos; the 1,194-pair protocol is not "
              f"met. Split is now {len(train)} train / {len(test)} test. To accept this (a decision that must be "
              f"reported in the paper), rerun with --n-train {len(train)} --n-test {len(test)}.")
    if len(train) + len(test) + len(excluded) != 1194:
        errors.append(f"split covers {len(train) + len(test) + len(excluded)} subjects, expected 1,194")
    if len(train) != args.n_train or len(test) != args.n_test:
        errors.append(f"split sizes {len(train)}/{len(test)}, expected {args.n_train}/{args.n_test}")
    if train & test:
        errors.append(f"{len(train & test)} subjects in both train and test, e.g. {sorted(train & test)[:5]}")
    if len(split["train"]) != len(train) or len(split["test"]) != len(test):
        errors.append("duplicate IDs inside split lists")

    folders = {"unaligned/trainA": (train, (256, 256)), "unaligned/testA": (test, (256, 256))}
    if not args.sketch_only:
        folders.update({"unaligned/trainB": (train, (256, 256)), "unaligned/testB": (test, (256, 256)),
                        "aligned/train": (train, (512, 256)), "aligned/test": (test, (512, 256))})
    for sub, (expected, size) in folders.items():
        files = {p.stem: p for p in (root / sub).glob("*.png")}
        if set(files) != expected:
            errors.append(f"{sub}: {len(set(files) - expected)} unexpected, {len(expected - set(files))} missing")
        bad = [p.name for p in list(files.values()) if Image.open(p).size != size]
        if bad:
            errors.append(f"{sub}: {len(bad)} files not {size}, e.g. {bad[:3]}")
        print(f"{sub:18s} {len(files):5d} files")

    problems = (root / "problems.txt")
    if problems.exists() and problems.read_text().strip():
        errors.append(f"problems.txt is not empty ({len(problems.read_text().splitlines())} lines)")

    # Visual check sheet.
    ids = sorted(test)
    random.Random(0).shuffle(ids)
    ids = ids[:20]
    tile = 128
    cols = 1 if args.sketch_only else 2
    sheet = Image.new("RGB", (5 * cols * tile, 4 * tile + 4 * 14), "white")
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(ids):
        x0, y0 = (k % 5) * cols * tile, (k // 5) * (tile + 14)
        a = Image.open(root / "unaligned/testA" / f"{i}.png").resize((tile, tile))
        sheet.paste(a, (x0, y0 + 14))
        if not args.sketch_only:
            b = Image.open(root / "unaligned/testB" / f"{i}.png").resize((tile, tile))
            sheet.paste(b, (x0 + tile, y0 + 14))
        draw.text((x0 + 2, y0), i, fill="black")
        # Eye line of the template (y = 128 in 256 px) for the alignment check.
        draw.line([(x0, y0 + 14 + tile // 2), (x0 + cols * tile, y0 + 14 + tile // 2)], fill=(255, 0, 0))
    sheet.save(root / "check_pairs.png")
    print(f"wrote {root / 'check_pairs.png'} (red line = template eye height)")

    if errors:
        print("FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("all data checks passed")


if __name__ == "__main__":
    main()
