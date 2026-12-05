"""Preprocess the CUFSF dataset for SUNetGAN.

Pipeline (Section 3.7 / 3.8 of the manuscript):
  1. Read each sketch and its FERET photo together with the three CUHK
     landmarks (left eye, right eye, mouth center).
  2. Photos only: resize the FERET photo to 512x768 (W x H) and pad 100 px on
     the left and right, which is the frame the CUHK photo landmarks use
     ("labeled on photos of size 768x712 ... resized to 768x512, and padded
     with 100 pixels in the left and right").
  3. Estimate a similarity transform (rotation, uniform scale, translation)
     that maps the three landmarks to fixed template positions, by least
     squares, and warp the image to a 200x250 (W x H) crop.
  4. Pad the 200x250 crop to 256x256.
  5. Split the pairs into 250 training and the remaining test pairs and write
       out/unaligned/{trainA,trainB,testA,testB}   (CycleGAN / U-GAT-IT / SUNetGAN)
       out/aligned/{train,test}                    (Pix2Pix, A|B side by side)
       out/split.json                              (file lists, released with the code)
       out/problems.txt                            (errors: must be empty)
       out/warnings.txt                            (things to check by eye)
     A = sketch, B = photo. Files are named by the FERET subject ID (00001.png ...).

Finding the FERET photo of each CUFSF entry (feret_filenames.txt uses the
grayscale-FERET names, e.g. 00001fb010_930831 or 00043fb001d_931230):
  1. grayscale FERET release, if present under --feret: exact name match
     (00001fb010_930831.tif / .tif.bz2 / ...). These are the images the CUHK
     landmarks were labeled on.
  2. Color FERET: <subject>_<date>_<pose>*.ppm(.bz2) under a directory named
     "images" (the "smaller" and "thumbnails" copies are ignored). For names
     with a modifier letter (the "d" in 00043fb001d), Color FERET only has the
     unmodified parent image; it is used and listed in warnings.txt.
  The Color FERET README says its b-series images (ba, bj, ...) are missing, so
  the ba/bj entries of CUFSF may only be available from the grayscale release.

Usage:
  python preprocess_cufsf.py --cuhk CUFSF_data/cuhk --out CUFSF_data/processed \
      --feret /path/to/feret            # full run (searched recursively)
  python preprocess_cufsf.py --cuhk CUFSF_data/cuhk --out CUFSF_data/processed \
      --sketch-only                     # test the sketch side without FERET
  Add --exclude-missing to drop subjects whose photo cannot be found (the split
  is then drawn from the remaining subjects; report this in the paper).

Requires numpy and Pillow.
"""
import argparse
import bz2
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CROP_W, CROP_H = 200, 250
OUT_SIZE = 256
# Template landmark positions in the 200x250 crop (x, y), in pixel-index
# coordinates. Eyes at (75,125) and (125,125); the mouth is placed 1.08 x the
# inter-ocular distance below the eye midpoint, the mean ratio over the CUFSF
# landmarks (sketches 1.04, photos 1.11).
TEMPLATE = np.array([[75.0, 125.0], [125.0, 125.0], [100.0, 179.0]])
FERET_RESIZE = (512, 768)   # (W, H) before padding
FERET_PAD_X = 100           # px added on the left and on the right
# Grayscale FERET name: subject(5) pose(2) flags(3) [modifier] _ date(6)
NAME_RE = re.compile(r"^(\d{5})([a-z]{2})(\d{3})([a-z]?)_(\d{6})$")
GRAY_EXT = (".tif", ".tiff", ".pgm", ".ppm", ".png", ".jpg")


def similarity_transform(src, dst):
    """Least-squares similarity transform (Umeyama, 1991) mapping src -> dst.

    Returns a 2x3 matrix M such that dst ~= M @ [x, y, 1].
    """
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    D = np.diag([1.0, d])
    R = u @ D @ vt
    scale = np.trace(np.diag(s) @ D) / src_c.var(0).sum()
    t = dst_mean - scale * R @ src_mean
    return np.hstack([scale * R, t[:, None]])


def pil_affine(src_pts, dst_pts):
    """PIL AFFINE data that warps src_pts onto dst_pts (both in pixel-index coordinates).

    PIL samples at pixel centres (index + 0.5), so the transform is estimated in
    continuous coordinates and then inverted (PIL maps output -> input).
    """
    M = similarity_transform(src_pts + 0.5, dst_pts + 0.5)
    return tuple(np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2].ravel())


SUPERSAMPLE = 4   # warp at 4x the crop size, then box-filter down (anti-aliasing)


def align(img, points, fill):
    """Warp img so that its landmarks land on TEMPLATE; return a 200x250 crop.

    The sources are shrunk by about 0.4x, and PIL's affine transform does not
    anti-alias, so the warp is done at SUPERSAMPLE x resolution and then reduced
    with a box filter. In pixel-index coordinates, template point t at scale k
    is k*t + (k-1)/2.
    """
    k = SUPERSAMPLE
    big = img.transform((CROP_W * k, CROP_H * k), Image.AFFINE, pil_affine(points, TEMPLATE * k + (k - 1) / 2),
                        resample=Image.BICUBIC, fillcolor=fill)
    return big.resize((CROP_W, CROP_H), Image.BOX)


def pad_to_square(img, fill):
    """Center the 200x250 crop on a 256x256 canvas (28 px left/right, 3 px top/bottom)."""
    canvas = Image.new(img.mode, (OUT_SIZE, OUT_SIZE), fill)
    canvas.paste(img, ((OUT_SIZE - img.width) // 2, (OUT_SIZE - img.height) // 2))
    return canvas


def load_points(path):
    pts = np.loadtxt(path, dtype=np.float64)
    if pts.shape != (3, 2):
        raise ValueError(f"{path}: expected 3 points, got shape {pts.shape}")
    return pts


def base_name(p):
    """File name without any extension, e.g. 00001_930831_fa_a.ppm.bz2 -> 00001_930831_fa_a."""
    return p.name.split(".")[0]


def index_feret(root):
    """Return (gray, color): gray maps the exact grayscale name -> paths;
    color maps (subject, date, pose) -> paths of full-size Color FERET images."""
    gray, color = {}, {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        # Reduced copies (e.g. gray_feret_cd1/data/thumbnails/*.jpg) are never used.
        if {part.lower() for part in p.parent.parts} & {"thumbnails", "smaller", "montages"}:
            continue
        name = base_name(p)
        exts = "".join(p.suffixes).lower()
        if NAME_RE.match(name) and any(exts.startswith(e) for e in GRAY_EXT):
            gray.setdefault(name, []).append(p)
        elif ".ppm" in exts and "images" in [part.lower() for part in p.parent.parts]:
            parts = name.split("_")      # 00001_930831_fa_a
            if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
                color.setdefault((parts[0], parts[1], parts[2]), []).append(p)
    return gray, color


def open_feret(path):
    data = path.read_bytes()
    if path.suffix.lower() == ".bz2":
        data = bz2.decompress(data)
    return Image.open(io.BytesIO(data)).convert("RGB")


def size_problem(img, path):
    """FERET images are 2:3 portraits (512x768 color, 256x384 grayscale)."""
    w, h = img.size
    if abs(w * 3 - h * 2) > 2:
        return f"{path.name}: unexpected size {img.size}, expected a 2:3 portrait image"
    return None


def prepare_photo(path, gray):
    img = open_feret(path)
    if size_problem(img, path):
        raise ValueError(size_problem(img, path))
    img = img.resize(FERET_RESIZE, Image.BICUBIC)
    padded = Image.new("RGB", (FERET_RESIZE[0] + 2 * FERET_PAD_X, FERET_RESIZE[1]), (0, 0, 0))
    padded.paste(img, (FERET_PAD_X, 0))
    if gray:
        padded = padded.convert("L").convert("RGB")
    return padded


def find_photo(stem, gray_idx, color_idx, root, warnings, cid):
    """Return (path, source) for a CUFSF name, or (None, reason)."""
    m = NAME_RE.match(stem)
    if not m:
        return None, f"cannot parse FERET name {stem}"
    subj, pose, _flags, modifier, date = m.groups()
    if stem in gray_idx:
        # Prefer a copy under data/images; identical duplicates (the same file on
        # two FERET CDs) are not worth a warning, different ones are listed.
        cands = sorted(gray_idx[stem], key=lambda p: ("images" not in [x.lower() for x in p.parent.parts], str(p)))
        if len(cands) > 1:
            digests = {hashlib.sha1(c.read_bytes()).hexdigest() for c in cands}
            if len(digests) > 1:
                warnings.append(f"{cid}: {len(cands)} different grayscale files for {stem}: "
                                + ", ".join(f"{c.relative_to(root).as_posix()} ({c.stat().st_size} B)" for c in cands)
                                + "; using the first")
        return cands[0], "gray"
    cands = sorted(color_idx.get((subj, date, pose), []))
    if not cands:
        return None, f"no FERET image for {stem} (subject {subj}, date {date}, pose {pose})"
    if len(cands) > 1:
        warnings.append(f"{cid}: {len(cands)} Color FERET images for {stem}: "
                        + ", ".join(str(c.relative_to(root)) for c in cands) + "; using the first")
    if modifier:
        warnings.append(f"{cid}: {stem} is a processed image (modifier '{modifier}'); using the unmodified "
                        f"Color FERET parent {cands[0].name} - check its alignment in check_pairs.png")
    return cands[0], "color"


def make_split(ids, n_train, mode, seed):
    ids = list(ids)
    if mode == "random":
        random.Random(seed).shuffle(ids)
    train = sorted(ids[:n_train])
    test = sorted(ids[n_train:])
    return train, test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuhk", required=True, type=Path, help="folder with original_sketch/, sketch_points/, photo_points/, feret_filenames.txt")
    ap.add_argument("--feret", type=Path, help="root of the FERET release(s), searched recursively")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sketch-only", action="store_true", help="process sketches only (no FERET photos needed)")
    ap.add_argument("--exclude-missing", action="store_true", help="drop subjects whose photo is not found")
    ap.add_argument("--n-train", type=int, default=250)
    ap.add_argument("--split", choices=["random", "first"], default="random",
                    help="random: shuffle with --split-seed; first: the first n-train subjects in feret_filenames.txt order")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--color-photos", action="store_true",
                    help="keep photos in color (default: convert photos to grayscale, as in the original figures)")
    args = ap.parse_args()

    if not args.sketch_only and args.feret is None:
        ap.error("--feret is required unless --sketch-only is given")

    names = [l.strip() for l in (args.cuhk / "feret_filenames.txt").read_text().splitlines() if l.strip()]
    # CUHK names each sketch after the FERET subject ID (first 5 digits of the
    # photo name), e.g. 00223fa010_940128.jpg -> original_sketch/00223.jpg.
    # The IDs are not contiguous (00224 is followed by 00227).
    stems = [Path(f).stem for f in names]
    ids = [s[:5] for s in stems]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate subject IDs in feret_filenames.txt")
    print(f"{len(ids)} CUFSF entries")

    problems, warnings, photo_of = [], [], {}
    if not args.sketch_only:
        print("indexing FERET ...")
        gray_idx, color_idx = index_feret(args.feret)
        print(f"  {sum(map(len, gray_idx.values()))} grayscale and "
              f"{sum(map(len, color_idx.values()))} full-size Color FERET images found")
        if not gray_idx and not color_idx:
            sys.exit(f"no FERET images at all under {args.feret}: is the path right and the tar extracted? "
                     "(nothing was written)")
        for cid, stem in zip(ids, stems):
            path, info = find_photo(stem, gray_idx, color_idx, args.feret, warnings, cid)
            if path is None:
                problems.append(f"{cid}: {info}")
                continue
            try:   # check every photo before anything is written
                bad = size_problem(open_feret(path), path)
            except Exception as e:  # noqa: BLE001 - report unreadable files as problems
                bad = f"{path.name}: cannot read ({e})"
            if bad:
                problems.append(f"{cid}: {bad}")
            else:
                photo_of[cid] = (path, info)
        n_gray = sum(1 for _, src in photo_of.values() if src == "gray")
        print(f"  photos found for {len(photo_of)} / {len(ids)} subjects "
              f"({n_gray} grayscale, {len(photo_of) - n_gray} color); {len(problems)} missing")
        (args.out).mkdir(parents=True, exist_ok=True)
        (args.out / "problems.txt").write_text("")   # clear any stale file from an earlier run
        if problems and not args.exclude_missing:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "problems.txt").write_text("\n".join(problems) + "\n")
            sys.exit(f"{len(problems)} photos are missing (see {args.out / 'problems.txt'}); "
                     "fix the FERET path, or rerun with --exclude-missing")

    usable = [i for i in ids if args.sketch_only or i in photo_of]
    excluded = [i for i in ids if i not in usable]
    # The split is always drawn over all 1,194 subjects, so it does not depend on
    # which photos were found; excluded subjects are then removed from it.
    train, test = make_split(ids, args.n_train, args.split, args.split_seed)
    train = [i for i in train if i in usable]
    test = [i for i in test if i in usable]
    split_of = {i: "train" for i in train}
    split_of.update({i: "test" for i in test})

    for sub in ["unaligned/trainA", "unaligned/trainB", "unaligned/testA", "unaligned/testB",
                "aligned/train", "aligned/test"]:
        (args.out / sub).mkdir(parents=True, exist_ok=True)
        for old in (args.out / sub).glob("*.png"):   # remove files of an earlier run
            old.unlink()

    records = []
    for k, (cid, stem) in enumerate(zip(ids, stems), start=1):
        if cid not in split_of:
            continue
        split = split_of[cid]
        rec = {"index": cid, "feret_name": stem, "split": split}

        sketch = Image.open(args.cuhk / "original_sketch" / f"{cid}.jpg").convert("RGB")
        s_pts = load_points(args.cuhk / "sketch_points" / f"{cid}.3pts")
        sketch_out = pad_to_square(align(sketch, s_pts, (255, 255, 255)), (0, 0, 0))
        sketch_out.save(args.out / f"unaligned/{split}A/{cid}.png")

        if not args.sketch_only:
            path, source = photo_of[cid]
            rec["feret_file"] = path.relative_to(args.feret).as_posix()
            rec["feret_source"] = source
            photo = prepare_photo(path, gray=not args.color_photos)
            p_pts = load_points(args.cuhk / "photo_points" / f"{stem}.3pts")
            photo_out = pad_to_square(align(photo, p_pts, (0, 0, 0)), (0, 0, 0))
            photo_out.save(args.out / f"unaligned/{split}B/{cid}.png")

            ab = Image.new("RGB", (2 * OUT_SIZE, OUT_SIZE))
            ab.paste(sketch_out, (0, 0))
            ab.paste(photo_out, (OUT_SIZE, 0))
            ab.save(args.out / f"aligned/{split}/{cid}.png")

        records.append(rec)
        if k % 100 == 0:
            print(f"  {k}/{len(ids)}")

    split_info = {
        "protocol": f"{len(train)} train / {len(test)} test, subject-disjoint (one pair per subject)",
        "split_mode": args.split,
        "split_seed": args.split_seed if args.split == "random" else None,
        "excluded_missing_photo": excluded if not args.sketch_only else [],
        "template_xy": TEMPLATE.tolist(),
        "crop_wh": [CROP_W, CROP_H],
        "out_size": OUT_SIZE,
        "photos": "color" if args.color_photos else "grayscale",
        "train": train,
        "test": test,
        "records": records,
    }
    (args.out / "split.json").write_text(json.dumps(split_info, indent=1))
    (args.out / "problems.txt").write_text("")   # missing photos were either fatal or excluded
    (args.out / "warnings.txt").write_text("\n".join(warnings + [f"excluded (no photo): {p}" for p in problems]))
    print(f"done: {len(train)} train, {len(test)} test, {len(excluded)} excluded; "
          f"{len(warnings)} warnings (see warnings.txt)")


if __name__ == "__main__":
    main()
