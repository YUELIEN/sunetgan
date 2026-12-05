"""Evaluate all runs on the CUFSF test pairs (Reproduction_SPEC.md, section 4).

Each run folder is named <model>_seed<seed> and contains test_fake_B/<id>.png,
one synthesized photo per test sketch (written by sunetgan/test.py, or by
collect_external.py for Pix2Pix and U-GAT-IT).

Metrics (paired metrics are averaged over the test pairs):
  LPIPS     lpips package, AlexNet, v0.1                           lower is better
  FID       pytorch-fid, Inception-v3 pool3 (2048-d), fake vs real  lower is better
  FSIM      piq.fsim on luminance (chromatic=False)                higher is better
  SSIM      skimage, grayscale, Gaussian window sigma=1.5          higher is better
  ID-Sim    ArcFace (insightface buffalo_l, w600k_r50) cosine
            similarity between fake and real photo of the subject  higher is better
  Rank-1    identification rate: the real test photo closest to
            each fake (ArcFace cosine) is the correct subject       higher is better
  ID-Other  mean similarity between each fake and the real photos
            of the OTHER test subjects (reference for ID-Sim)

Outputs (in --out):
  metrics_per_run.csv   one row per run (kept across invocations)
  summary.csv           mean and sample std (ddof=1) over seeds, per model
  tables.tex            "mean $\\pm$ std" rows for Tables 3 and 4, in table order
  id_reference.json     ArcFace similarity between different people's real photos
  per_image/<run>.csv   per-image values, for later analysis

Usage (Colab, GPU):
  pip install -r requirements.txt
  python evaluate.py --real CUFSF_data/processed/unaligned/testB \
      --runs /content/drive/MyDrive/sunetgan_runs --out results
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from preprocess_cufsf import pil_affine, TEMPLATE, CROP_W, CROP_H, OUT_SIZE  # noqa: E402

RUN_RE = re.compile(r"^(?P<model>.+)_seed(?P<seed>\d+)$")
METRICS = ["lpips", "fid", "fsim", "ssim", "idsim", "rank1"]
EXTRA = ["idsim_other"]
DECIMALS = {"lpips": 4, "fid": 2, "fsim": 4, "ssim": 4, "idsim": 4, "rank1": 4, "idsim_other": 4}
FIELDS = ["run", "model", "seed", *METRICS, *EXTRA, "n_images", "fingerprint"]

# Row order and leading cells of Tables 3 and 4 (as laid out in template.tex).
# Table 3 rows carry the four module columns (ResNet, U-Net, SA, SN); Table 4
# labels carry the citations. Both tables need two more metric columns
# (ID-Sim, Rank-1) in their tabularx column specs.
CK, PART = r"\checkmark", r"$\circ$"
TABLE3 = [("cyclegan", f"CycleGAN & {CK} & & & "),
          ("netG_A", f"netG\\_A & & {CK} & & "),
          ("netG_B", f"netG\\_B & {CK} & {CK} & & "),
          ("netG_C", f"netG\\_C & {CK} & {CK} & {CK} & "),
          ("netG_D", f"netG\\_D & {CK} & & {CK} & "),
          ("netG_E", f"netG\\_E & {CK} & {CK} & {CK} & {PART}"),
          ("netG_F", f"netG\\_F & {CK} & {CK} & {CK} & {CK}"),
          ("netD_A", f"netD\\_A & {CK} & & & {CK}"),
          ("sunetgan", f"\\textbf{{SUNetGAN}} (netG\\_F + netD\\_A) & {CK} & {CK} & {CK} & {CK}")]
TABLE4 = [("cyclegan", r"CycleGAN \cite{zhu2017}"), ("pix2pix", r"Pix2Pix \cite{isola2017}"),
          ("ugatit", r"U-GAT-IT \cite{kim2020}"), ("sunetgan", r"\textbf{SUNetGAN (Ours)}")]
TABLE_MODELS = {m for m, _ in TABLE3 + TABLE4}

# Landmark positions in the 256x256 preprocessed images: the preprocessing
# template shifted by the padding (28 px left, 3 px top).
PAD_X, PAD_Y = (OUT_SIZE - CROP_W) // 2, (OUT_SIZE - CROP_H) // 2
FACE_PTS_256 = TEMPLATE + np.array([PAD_X, PAD_Y])
# insightface arcface_dst (112x112): eyes, and the midpoint of the two mouth corners.
ARCFACE_PTS_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                            [(41.5493 + 70.7299) / 2, (92.3655 + 92.2041) / 2]])


def list_ids(folder):
    return sorted(p.stem for p in Path(folder).glob("*.png"))


def fingerprint(fake_dir):
    """Hash of the output files' names, sizes and modification times: a run that
    was re-trained or re-tested gets a new fingerprint and is evaluated again."""
    h = hashlib.sha1()
    for p in sorted(Path(fake_dir).glob("*.png")):
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)};".encode())
    return h.hexdigest()[:16]


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def to_tensor(img):
    """uint8 HxWx3 -> float 1x3xHxW in [0, 1]."""
    return torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0


class PairedMetrics:
    def __init__(self, device):
        import lpips
        import piq
        from skimage.metrics import structural_similarity
        self.device = device
        self.lpips = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()
        self.piq = piq
        self.ssim_fn = structural_similarity

    @torch.no_grad()
    def __call__(self, fake, real):
        f, r = to_tensor(fake).to(self.device), to_tensor(real).to(self.device)
        lp = self.lpips(f * 2 - 1, r * 2 - 1).item()
        fs = self.piq.fsim(f, r, data_range=1.0, chromatic=False).item()
        fg = np.asarray(Image.fromarray(fake).convert("L"))
        rg = np.asarray(Image.fromarray(real).convert("L"))
        ss = self.ssim_fn(fg, rg, data_range=255, gaussian_weights=True, sigma=1.5,
                          use_sample_covariance=False)
        return lp, fs, ss


class ArcFace:
    """ArcFace (buffalo_l, w600k_r50). Uses the insightface package when it is installed
    (Colab). Without it (e.g. Windows without C++ build tools) the same ONNX file is run
    directly with onnxruntime, with the same preprocessing as insightface's
    ArcFaceONNX.get_feat; the file must be at ~/.insightface/models/buffalo_l/w600k_r50.onnx."""

    def __init__(self, device):
        self.affine = pil_affine(FACE_PTS_256, ARCFACE_PTS_112)
        try:
            import insightface
        except ImportError:
            insightface = None
        if insightface is not None:
            from insightface.utils import storage
            model_dir = Path(storage.ensure_available("models", "buffalo_l", root="~/.insightface"))
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
            self.model = insightface.model_zoo.get_model(str(model_dir / "w600k_r50.onnx"), providers=providers)
            self.model.prepare(ctx_id=0 if device.type == "cuda" else -1)
            self._get_feat = self.model.get_feat
            return
        import cv2
        import onnx
        import onnxruntime
        path = Path("~/.insightface/models/buffalo_l/w600k_r50.onnx").expanduser()
        if not path.exists():
            raise SystemExit(f"insightface is not installed and {path} is missing")
        # insightface's rule: models that start with Sub/Mul nodes normalize themselves.
        names = [n.name for n in onnx.load(str(path)).graph.node[:8]]
        has_sub = any(n.startswith(("Sub", "_minus")) for n in names)
        has_mul = any(n.startswith(("Mul", "_mul")) for n in names)
        mean = std = 0.0 if has_sub and has_mul else 127.5
        std = 1.0 if has_sub and has_mul else 127.5
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_name, out_names = session.get_inputs()[0].name, [o.name for o in session.get_outputs()]

        def get_feat(bgr):
            blob = cv2.dnn.blobFromImages([bgr], 1.0 / std, (112, 112), (mean, mean, mean), swapRB=True)
            return session.run(out_names, {in_name: blob})[0]
        self._get_feat = get_feat

    def embed(self, img):
        face = Image.fromarray(img).transform((112, 112), Image.AFFINE, self.affine, resample=Image.BICUBIC)
        bgr = np.asarray(face)[:, :, ::-1].copy()
        feat = self._get_feat(bgr).ravel()
        return feat / np.linalg.norm(feat)


class FID:
    """pytorch-fid with the statistics of the real test photos computed once."""

    def __init__(self, real_dir, device, batch_size=50):
        from pytorch_fid.fid_score import calculate_frechet_distance, compute_statistics_of_path
        from pytorch_fid.inception import InceptionV3
        self.dist = calculate_frechet_distance
        self.stats = compute_statistics_of_path
        self.model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
        self.device, self.bs = device, batch_size
        self.mu_r, self.sigma_r = self.stats(str(real_dir), self.model, batch_size, 2048, device, 0)

    def __call__(self, fake_dir):
        mu, sigma = self.stats(str(fake_dir), self.model, self.bs, 2048, self.device, 0)
        return float(self.dist(mu, sigma, self.mu_r, self.sigma_r))


def evaluate_run(run_dir, real_dir, ids, paired, arcface, fid, real_emb, per_image_dir):
    fake_dir = run_dir / "test_fake_B"
    fake_ids = list_ids(fake_dir)
    if fake_ids != ids:
        missing = sorted(set(ids) - set(fake_ids))[:5]
        extra = sorted(set(fake_ids) - set(ids))[:5]
        raise RuntimeError(f"{run_dir.name}: {len(fake_ids)} fakes vs {len(ids)} reals; "
                           f"missing {missing} extra {extra}")
    rows, fake_emb = [], []
    for i in ids:
        fake = load_rgb(fake_dir / f"{i}.png")
        real = load_rgb(real_dir / f"{i}.png")
        if fake.shape != real.shape:
            raise RuntimeError(f"{run_dir.name}/{i}: size {fake.shape} vs {real.shape}")
        lp, fs, ss = paired(fake, real)
        fake_emb.append(arcface.embed(fake))
        rows.append([i, lp, fs, ss])
    fake_emb = np.stack(fake_emb)
    sims = fake_emb @ real_emb.T                       # fakes x reals
    idsim = np.diag(sims)
    rank1 = (sims.argmax(1) == np.arange(len(ids))).astype(float)
    other = sims[~np.eye(len(ids), dtype=bool)].mean()

    with open(per_image_dir / f"{run_dir.name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "lpips", "fsim", "ssim", "idsim", "rank1_correct"])
        for (i, lp, fs, ss), s, r in zip(rows, idsim, rank1):
            w.writerow([i, f"{lp:.6f}", f"{fs:.6f}", f"{ss:.6f}", f"{s:.6f}", int(r)])

    arr = np.array([r[1:] for r in rows])
    return {"lpips": arr[:, 0].mean(), "fsim": arr[:, 1].mean(), "ssim": arr[:, 2].mean(),
            "idsim": idsim.mean(), "rank1": rank1.mean(), "idsim_other": other,
            "fid": fid(fake_dir), "n_images": len(ids)}


def write_results(path, results):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for run in sorted(results):
            w.writerow({k: results[run].get(k, "") for k in FIELDS})


def summarize(rows):
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    out = {}
    for model, rs in by_model.items():
        seeds = sorted(int(r["seed"]) for r in rs)
        s = {"model": model, "n_seeds": len(rs), "seeds": " ".join(map(str, seeds))}
        for m in METRICS + EXTRA:
            v = np.array([float(r[m]) for r in rs])
            s[m + "_mean"] = v.mean()
            s[m + "_std"] = v.std(ddof=1) if len(v) > 1 else float("nan")
        out[model] = s
    return out


def table_rows(summary, spec):
    lines = []
    for model, label in spec:
        if model not in summary:
            lines.append(f"% {label}: no results yet")
            continue
        s = summary[model]
        cells = []
        for m in METRICS:
            d = DECIMALS[m]
            mean, std = s[m + "_mean"], s[m + "_std"]
            cells.append(f"{mean:.{d}f}" + ("" if np.isnan(std) else f" $\\pm$ {std:.{d}f}"))
        note = "" if s["n_seeds"] == 3 else f"  % WARNING: {s['n_seeds']} seed(s)"
        lines.append(f"{label} & " + " & ".join(cells) + r" \\" + note)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, type=Path, help="testB folder of the preprocessed data")
    ap.add_argument("--runs", required=True, type=Path, nargs="+", help="folder(s) containing <model>_seed<s>/ runs")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--force", action="store_true", help="re-evaluate runs already in metrics_per_run.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="seeds that enter the tables; run folders with other seeds are ignored")
    args = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    per_image_dir = args.out / "per_image"
    per_image_dir.mkdir(exist_ok=True)

    ids = list_ids(args.real)
    print(f"{len(ids)} real test photos")
    if len(ids) != 944:
        print("WARNING: expected 944 test photos")

    runs, ignored, found = [], [], {}
    for root in args.runs:
        for d in sorted(root.iterdir()):
            m = RUN_RE.match(d.name)
            if m and (d / "test_fake_B").is_dir():
                if d.name in found:
                    sys.exit(f"run {d.name} exists in both {found[d.name].parent} and {root}; keep only one")
                found[d.name] = d
                if int(m.group("seed")) in args.seeds:
                    runs.append((d, m.group("model"), int(m.group("seed"))))
                else:
                    ignored.append(d.name)
    print(f"{len(runs)} runs found" + (f"; not in the tables (seed not in {args.seeds}): {ignored}" if ignored else ""))

    table_path = args.out / "metrics_per_run.csv"
    results = {}
    if table_path.exists() and not args.force:
        with open(table_path) as fh:
            results = {r["run"]: r for r in csv.DictReader(fh)}
    # Drop rows whose run folder is gone; re-evaluate runs whose outputs changed.
    # Rows of runs with other seeds are kept in the CSV but left out of the tables.
    current = {d.name: fingerprint(d / "test_fake_B") for d, _, _ in runs}
    for name in list(results):
        if name not in found:
            print(f"WARNING: dropping {name} from the results (run folder not found)")
            del results[name]
        elif name in current and results[name].get("fingerprint") != current[name]:
            print(f"{name}: outputs changed since the last evaluation; re-evaluating")
            del results[name]

    paired = PairedMetrics(device)
    arcface = ArcFace(device)
    fid = FID(args.real, device)
    real_emb = np.stack([arcface.embed(load_rgb(args.real / f"{i}.png")) for i in ids])

    off = real_emb @ real_emb.T
    mask = ~np.eye(len(ids), dtype=bool)
    ref = {"impostor_mean": float(off[mask].mean()), "impostor_std": float(off[mask].std()),
           "impostor_p99": float(np.percentile(off[mask], 99)),
           "note": "cosine similarity between ArcFace embeddings of real photos of different subjects"}
    (args.out / "id_reference.json").write_text(json.dumps(ref, indent=1))
    print("ID-Sim reference (different people):", json.dumps(ref))

    for run_dir, model, seed in runs:
        if run_dir.name in results:
            print(f"skip {run_dir.name} (already evaluated)")
            continue
        print(f"evaluating {run_dir.name} ...", flush=True)
        try:
            res = evaluate_run(run_dir, args.real, ids, paired, arcface, fid, real_emb, per_image_dir)
        except RuntimeError as e:   # e.g. test.py still writing in another session
            print(f"WARNING: skipping {run_dir.name}: {e}")
            continue
        results[run_dir.name] = {"run": run_dir.name, "model": model, "seed": seed, **res,
                                 "fingerprint": current[run_dir.name]}
        print("  " + "  ".join(f"{k} {float(results[run_dir.name][k]):.4f}" for k in METRICS + EXTRA), flush=True)
        write_results(table_path, results)   # after every run, so an interruption loses nothing
    write_results(table_path, results)

    summary = summarize([r for r in results.values() if int(r["seed"]) in args.seeds])
    with open(args.out / "summary.csv", "w", newline="") as fh:
        fields = ["model", "n_seeds", "seeds"] + [m + s for m in METRICS + EXTRA for s in ("_mean", "_std")]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for model in sorted(summary):
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in summary[model].items()})
    lines = ["% Generated by evaluate.py from summary.csv -- do not edit by hand.",
             "% columns: LPIPS & FID & FSIM & SSIM & ID-Sim & Rank-1", "", "% ---- Table 3 (ablation) ----"]
    lines += table_rows(summary, TABLE3) + ["", "% ---- Table 4 (comparison) ----"] + table_rows(summary, TABLE4)
    (args.out / "tables.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {table_path}, summary.csv, tables.tex")

    expected = " ".join(map(str, sorted(args.seeds)))
    incomplete = [f"{m} (seeds {summary[m]['seeds'] if m in summary else 'none'})" for m in sorted(TABLE_MODELS)
                  if m not in summary or summary[m]["seeds"] != expected]
    if incomplete:
        sys.exit(f"NOT FINAL: these models do not have exactly seeds {expected}: {', '.join(incomplete)}")


if __name__ == "__main__":
    main()
