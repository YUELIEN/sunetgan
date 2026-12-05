"""Acceptance checks for the training runs (Reproduction_SPEC.md, section 5.2).

  python check_runs.py --runs /content/drive/MyDrive/sunetgan_runs

For every expected run (<model>_seed<s>, the 9 models of sunetgan/train.py and
seeds 0, 1, 2) it checks: DONE and final_G.pt exist, DONE reports 200 epochs and
200 x 250 iterations, config.json is for this model/seed and matches the frozen
settings of SPEC section 3, loss_log.csv is well formed (no NaN/Inf, iteration
numbers increasing), and test_fake_B/ holds 944 images. Pix2Pix and U-GAT-IT runs (official code) are
only checked for test_fake_B/. Exit code 1 if anything fails or is missing.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "sunetgan"))
from train import PRESETS  # noqa: E402


def file_sha1(path):
    """Same hash as sunetgan/test.py writes into test_fake_B/SOURCE."""
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

FROZEN = {"n_epochs": 100, "n_epochs_decay": 100, "lr": 2e-4, "beta1": 0.5, "lambda_cyc": 10.0,
          "lambda_identity": 0.5, "gan_mode": "vanilla", "pool_size": 50, "max_iters": 0}
EXTERNAL = ["pix2pix", "ugatit"]


def read_json(path, issues):
    """Parsed JSON object, or None (with an issue) if the file is not a valid JSON object."""
    try:
        obj = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        issues.append(f"{path.name} is not valid JSON")
        return None
    if not isinstance(obj, dict):
        issues.append(f"{path.name} is not a JSON object")
        return None
    return obj


def check_run(d, model, seed, n_test, n_train):
    issues = []
    if model in PRESETS:
        for f in ("DONE", "final_G.pt", "config.json", "loss_log.csv"):
            if not (d / f).exists():
                issues.append(f"missing {f}")
        cfg_path = d / "config.json"
        cfg = read_json(cfg_path, issues) if cfg_path.exists() else None
        if cfg is not None:
            for k, v in FROZEN.items():
                if cfg.get(k) != v:
                    issues.append(f"config {k}={cfg.get(k)!r}, expected {v!r}")
            if cfg.get("model") != model or cfg.get("seed") != seed:
                issues.append(f"config is for {cfg.get('model')} seed {cfg.get('seed')}")
            if cfg.get("num_workers") != 2:
                issues.append(f"config num_workers={cfg.get('num_workers')!r}, expected 2")
            for k in ("gpu", "torch"):
                if not cfg.get(k):
                    issues.append(f"config.json does not record {k}")
            g, dname = PRESETS[model]
            if cfg.get("netG") != g or cfg.get("netD") != dname:
                issues.append(f"netG/netD {cfg.get('netG')}/{cfg.get('netD')}, expected {g}/{dname}")
        done_path = d / "DONE"
        if done_path.exists():
            done = read_json(done_path, issues) or {}
            gpus = done.get("gpus_all_sessions", [])
            if isinstance(gpus, list) and len(gpus) > 1:
                print(f"NOTE     {d.name}: trained on several GPUs across sessions: {done['gpus_all_sessions']}")
            expected_iters = (FROZEN["n_epochs"] + FROZEN["n_epochs_decay"]) * n_train
            if done.get("train_hours") is None or not done.get("gpu"):
                issues.append("DONE does not record train_hours and gpu")
            if done.get("epochs") != 200 or done.get("total_iters") != expected_iters:
                issues.append(f"DONE reports {done.get('epochs')} epochs / {done.get('total_iters')} iterations, "
                              f"expected 200 / {expected_iters}")
        log = d / "loss_log.csv"
        expected_iters = (FROZEN["n_epochs"] + FROZEN["n_epochs_decay"]) * n_train
        if log.exists():
            with open(log) as fh:
                last_iter, n_rows = 0, 0
                for row in csv.DictReader(fh):
                    if None in row or any(v is None for v in row.values()):
                        issues.append(f"malformed row in loss_log.csv near iter {last_iter}")
                        break
                    try:
                        vals = [float(row[k]) for k in row if k and k.startswith("loss_")]
                        cur = int(row["iter"])
                    except (TypeError, ValueError):
                        issues.append(f"malformed row in loss_log.csv: {row}")
                        break
                    n_rows += 1
                    if any(math.isnan(v) or math.isinf(v) for v in vals):
                        issues.append(f"NaN/Inf in loss_log.csv at iter {row['iter']}")
                        break
                    if cur <= last_iter:
                        issues.append(f"loss_log.csv iter not increasing at {cur}")
                        break
                    last_iter = cur
                else:
                    if last_iter != expected_iters - expected_iters % 50 or n_rows != expected_iters // 50:
                        issues.append(f"loss_log.csv ends at iter {last_iter} with {n_rows} rows, "
                                      f"expected {expected_iters} and {expected_iters // 50}")
    fakes = list((d / "test_fake_B").glob("*.png")) if (d / "test_fake_B").is_dir() else []
    if len(fakes) != n_test:
        issues.append(f"test_fake_B has {len(fakes)} images, expected {n_test}")
    if model in PRESETS and (d / "final_G.pt").exists() and fakes:
        source = d / "test_fake_B" / "SOURCE"
        expected = f"final_G.pt sha1={file_sha1(d / 'final_G.pt')}"
        if not source.exists() or source.read_text().strip() != expected:
            issues.append("test_fake_B was not produced from the current final_G.pt (rerun sunetgan/test.py)")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-test", type=int, default=944)
    ap.add_argument("--n-train", type=int, default=250, help="training pairs = iterations per epoch")
    args = ap.parse_args()

    failed = 0
    for model in list(PRESETS) + EXTERNAL:
        for s in args.seeds:
            d = args.runs / f"{model}_seed{s}"
            if not d.exists():
                print(f"MISSING  {d.name}")
                failed += 1
                continue
            issues = check_run(d, model, s, args.n_test, args.n_train)
            if issues:
                failed += 1
                print(f"FAIL     {d.name}: " + "; ".join(issues))
            else:
                print(f"ok       {d.name}")
    print(f"\n{failed} run(s) missing or failing")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
