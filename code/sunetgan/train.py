"""Train the CycleGAN-based models of Table 3 on CUFSF.

Model presets (--model), the rows of Table 3:
  cyclegan  : G = resnet9,       D = basic   (CycleGAN baseline)
  netG_A    : G = unet256,       D = basic   (U-Net only)
  netG_B    : G = sunet_plain,   D = basic   (ResNet + U-Net)
  netG_C    : G = sunet_sa,      D = basic   (ResNet + U-Net + SA)
  netG_D    : G = resnet9_sa,    D = basic   (ResNet + SA)
  netG_E    : G = sunet_sn_part, D = basic   (ResNet + U-Net + SA + partial SN, ASSUMED)
  netG_F    : G = sunet,         D = basic   (ResNet + U-Net + SA + full SN)
  netD_A    : G = resnet9,       D = sn      (SN in the discriminator only)
  sunetgan  : G = sunet,         D = sn      (full model)

Settings follow the default CycleGAN protocol (Section 3.7): 200 epochs
(100 constant + 100 linear decay), Adam(lr=2e-4, betas=(0.5, 0.999)),
batch size 1, lambda_cyc = 10, lambda_identity = 0.5 * 10 = 5, image pool 50,
training augmentation = resize to 286, random 256 crop, horizontal flip.
As in the official code, the generators use the non-saturating loss
-log D(G(x)) (BCE against the "real" label).

Run folder <out>/<model>_seed<seed>/:
  config.json     settings, parameter counts, GPU, versions (written at the first launch)
  sessions.log    one line per launch (time, GPU, start epoch)
  loss_log.csv    losses every 50 iterations; the iter column is global
  checkpoint.pt   resumable state, every --save_every epochs; deleted when the run ends
  final_G.pt      generators after epoch 200
  DONE            JSON: epochs, total iterations, training hours

Relaunching the same command resumes from checkpoint.pt (Colab disconnects).
--max_iters runs are debug runs: they go to <model>_seed<seed>_debug/ and never
write DONE, so they cannot be mistaken for real runs.

Example (Colab):
  python train.py --dataroot /content/CUFSF_processed/unaligned \
      --model sunetgan --seed 0 --out /content/drive/MyDrive/sunetgan_runs
"""
import argparse
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
import networks  # noqa: E402

PRESETS = {
    "cyclegan": ("resnet9", "basic"),
    "netG_A": ("unet256", "basic"),
    "netG_B": ("sunet_plain", "basic"),
    "netG_C": ("sunet_sa", "basic"),
    "netG_D": ("resnet9_sa", "basic"),
    "netG_E": ("sunet_sn_part", "basic"),
    "netG_F": ("sunet", "basic"),
    "netD_A": ("resnet9", "sn"),
    "sunetgan": ("sunet", "sn"),
}
# Arguments that must not change when a run is resumed. num_workers is included
# because it changes the random stream (per-worker seeds vs. the global RNG).
FROZEN_KEYS = ["model", "seed", "n_epochs", "n_epochs_decay", "lr", "beta1", "lambda_cyc",
               "lambda_identity", "gan_mode", "pool_size", "max_iters", "num_workers"]
LOG_HEADER = "epoch,iter,lr,loss_G_adv,loss_F_adv,loss_cyc_X,loss_cyc_Y,loss_idt_G,loss_idt_F,loss_D_Y,loss_D_X\n"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


def train_transform(load_size=286, crop_size=256, flip=True):
    ops = [T.Resize((load_size, load_size), interpolation=T.InterpolationMode.BICUBIC),
           T.RandomCrop(crop_size)]
    if flip:
        ops.append(T.RandomHorizontalFlip())
    ops += [T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)]
    return T.Compose(ops)


class UnalignedDataset(Dataset):
    """Sketch (A) and photo (B) sampled independently, as in CycleGAN's unaligned mode."""

    def __init__(self, root, phase, transform):
        self.A = list_images(Path(root) / f"{phase}A")
        self.B = list_images(Path(root) / f"{phase}B")
        if not self.A or not self.B:
            raise FileNotFoundError(f"empty {phase}A or {phase}B under {root}")
        self.transform = transform

    def __len__(self):
        return max(len(self.A), len(self.B))

    def __getitem__(self, i):
        a = self.A[i % len(self.A)]
        # Random pairing each iteration. torch's RNG is seeded per DataLoader
        # worker from the loader's generator, so this is reproducible per seed.
        b = self.B[torch.randint(len(self.B), (1,)).item()]
        A = self.transform(Image.open(a).convert("RGB"))
        B = self.transform(Image.open(b).convert("RGB"))
        return {"A": A, "B": B}


def lr_lambda(n_epochs, n_epochs_decay):
    """Official CycleGAN 'linear' policy with epoch_count = 1 (epoch counts from 0)."""
    def f(epoch):
        return 1.0 - max(0, epoch + 1 - n_epochs) / float(n_epochs_decay + 1)
    return f


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def write_atomic(path, text):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def session_gpus(run_dir):
    """GPU names of all launches of this run (Colab may switch GPUs between sessions)."""
    names = set()
    log = run_dir / "sessions.log"
    if log.exists():
        for line in log.read_text().splitlines():
            for field in line.split("\t"):
                if field.startswith("gpu="):
                    names.add(field[4:])
    return sorted(names)


def rewrite_log(path, last_epoch):
    """Keep the header and the rows of epochs <= last_epoch (1-based); drop the rest."""
    keep = [LOG_HEADER]
    if path.exists():
        for line in path.read_text().splitlines(keepends=True)[1:]:
            parts = line.strip().split(",")
            if len(parts) == LOG_HEADER.count(",") + 1 and parts[0].isdigit() and int(parts[0]) <= last_epoch:
                keep.append(line if line.endswith("\n") else line + "\n")
    path.write_text("".join(keep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataroot", required=True, help="folder with trainA/ and trainB/")
    ap.add_argument("--model", required=True, choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="runs are written to <out>/<model>_seed<seed>/")
    ap.add_argument("--n_epochs", type=int, default=100)
    ap.add_argument("--n_epochs_decay", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--beta1", type=float, default=0.5)
    ap.add_argument("--lambda_cyc", type=float, default=10.0)
    ap.add_argument("--lambda_identity", type=float, default=0.5, help="identity weight as a fraction of lambda_cyc")
    ap.add_argument("--gan_mode", choices=["vanilla", "lsgan"], default="vanilla")
    ap.add_argument("--pool_size", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=10, help="epochs between resumable checkpoints")
    ap.add_argument("--max_iters", type=int, default=0, help="debug: stop after this many iterations")
    ap.add_argument("--num_workers", type=int, default=2, help="keep at 2 for all runs (changes the random stream)")
    ap.add_argument("--keep_checkpoint", action="store_true", help="keep checkpoint.pt after the run ends")
    args = ap.parse_args()
    if args.save_every < 1:
        ap.error("--save_every must be at least 1")

    debug = args.max_iters > 0
    run_dir = Path(args.out) / (f"{args.model}_seed{args.seed}" + ("_debug" if debug else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "DONE").exists():
        if not args.keep_checkpoint:   # left over if the process died right after DONE
            (run_dir / "checkpoint.pt").unlink(missing_ok=True)
        print(f"{run_dir} is already finished (DONE exists); nothing to do")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    netG_name, netD_name = PRESETS[args.model]
    nets = {
        "G": networks.define_G(netG_name).to(device),   # sketch -> photo
        "F": networks.define_G(netG_name).to(device),   # photo -> sketch
        "D_Y": networks.define_D(netD_name).to(device),  # judges photos
        "D_X": networks.define_D(netD_name).to(device),  # judges sketches
    }
    opts = {
        "G": torch.optim.Adam(itertools.chain(nets["G"].parameters(), nets["F"].parameters()),
                              lr=args.lr, betas=(args.beta1, 0.999)),
        "D": torch.optim.Adam(itertools.chain(nets["D_X"].parameters(), nets["D_Y"].parameters()),
                              lr=args.lr, betas=(args.beta1, 0.999)),
    }
    f = lr_lambda(args.n_epochs, args.n_epochs_decay)
    scheds = {k: torch.optim.lr_scheduler.LambdaLR(v, f) for k, v in opts.items()}
    pool_X, pool_Y = networks.ImagePool(args.pool_size), networks.ImagePool(args.pool_size)

    data = UnalignedDataset(args.dataroot, "train", train_transform())
    g = torch.Generator()
    g.manual_seed(args.seed)
    loader = DataLoader(data, batch_size=1, shuffle=True, num_workers=args.num_workers,
                        generator=g, drop_last=False)

    start_epoch, it, train_seconds = 0, 0, 0.0
    ckpt_path = run_dir / "checkpoint.pt"
    log_path = run_dir / "loss_log.csv"
    if ckpt_path.exists():
        # Load on CPU: RNG states must stay CPU ByteTensors; load_state_dict moves
        # the weights and the optimizer moves its state to the parameters' device.
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved = state["args"]
        changed = {k: (saved.get(k), getattr(args, k)) for k in FROZEN_KEYS if saved.get(k) != getattr(args, k)}
        if changed:
            raise SystemExit(f"refusing to resume {run_dir}: settings changed {changed}")
        for k, v in nets.items():
            v.load_state_dict(state[k])
        for k, v in opts.items():
            v.load_state_dict(state["opt_" + k])
        for k, v in scheds.items():
            v.load_state_dict(state["sched_" + k])
        pool_X.load_state(state["pool_X"])
        pool_Y.load_state(state["pool_Y"])
        g.set_state(state["loader_rng"])
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        start_epoch, it, train_seconds = state["epoch"] + 1, state["it"], state["train_seconds"]
        rewrite_log(log_path, start_epoch)   # drop rows written after this checkpoint
        if start_epoch < args.n_epochs + args.n_epochs_decay:
            print(f"resuming from epoch {start_epoch + 1} (iteration {it})")
        else:
            print(f"all epochs were already trained (iteration {it}); writing the final files")
    else:
        log_path.write_text(LOG_HEADER)
        config = vars(args) | {"netG": netG_name, "netD": netD_name, "gpu": gpu_name(),
                               "torch": torch.__version__, "n_train_A": len(data.A), "n_train_B": len(data.B),
                               "lambda_identity_effective": args.lambda_cyc * args.lambda_identity,
                               "params_G": networks.count_params(nets["G"]),
                               "params_D": networks.count_params(nets["D_Y"])}
        write_atomic(run_dir / "config.json", json.dumps(config, indent=1))
        print(json.dumps(config, indent=1))
    with open(run_dir / "sessions.log", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tgpu={gpu_name()}\ttorch={torch.__version__}\t"
                 f"start_epoch={start_epoch + 1}\titer={it}\n")

    def save_checkpoint(epoch):
        state = {"epoch": epoch, "it": it, "train_seconds": train_seconds, "args": vars(args),
                 "pool_X": pool_X.state(), "pool_Y": pool_Y.state(), "loader_rng": g.get_state(),
                 "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                         "torch": torch.get_rng_state(),
                         "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        for k, v in nets.items():
            state[k] = v.state_dict()
        for k, v in opts.items():
            state["opt_" + k] = v.state_dict()
        for k, v in scheds.items():
            state["sched_" + k] = v.state_dict()
        tmp = str(ckpt_path) + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, ckpt_path)

    gan = networks.GANLoss(args.gan_mode).to(device)
    l1 = torch.nn.L1Loss()
    lam_c, lam_i = args.lambda_cyc, args.lambda_cyc * args.lambda_identity
    G, F, D_X, D_Y = nets["G"], nets["F"], nets["D_X"], nets["D_Y"]
    log = open(log_path, "a")

    total_epochs = args.n_epochs + args.n_epochs_decay
    stop = False
    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()
        lr = opts["G"].param_groups[0]["lr"]     # LR used in this epoch
        sums, n = np.zeros(8), 0
        for batch in loader:
            x, y = batch["A"].to(device), batch["B"].to(device)   # x: sketch, y: photo

            # ---- generators: minimize L_total over G, F (Eq. 4, non-saturating) ----
            for d in (D_X, D_Y):
                d.requires_grad_(False)
            opts["G"].zero_grad()
            fake_y, fake_x = G(x), F(y)
            rec_x, rec_y = F(fake_y), G(fake_x)
            idt_y, idt_x = G(y), F(x)
            l_G = gan(D_Y(fake_y), True)
            l_F = gan(D_X(fake_x), True)
            l_cx, l_cy = l1(rec_x, x) * lam_c, l1(rec_y, y) * lam_c
            l_iG, l_iF = l1(idt_y, y) * lam_i, l1(idt_x, x) * lam_i
            (l_G + l_F + l_cx + l_cy + l_iG + l_iF).backward()
            opts["G"].step()

            # ---- discriminators: maximize over D_X, D_Y ----
            for d in (D_X, D_Y):
                d.requires_grad_(True)
            opts["D"].zero_grad()
            fy = pool_Y.query(fake_y)
            l_DY = 0.5 * (gan(D_Y(y), True) + gan(D_Y(fy.detach()), False))
            fx = pool_X.query(fake_x)
            l_DX = 0.5 * (gan(D_X(x), True) + gan(D_X(fx.detach()), False))
            (l_DY + l_DX).backward()
            opts["D"].step()

            vals = [l_G.item(), l_F.item(), l_cx.item(), l_cy.item(), l_iG.item(), l_iF.item(), l_DY.item(), l_DX.item()]
            sums += vals
            n += 1
            it += 1
            if it % 50 == 0:
                log.write(f"{epoch + 1},{it},{lr:.3e}," + ",".join(f"{v:.5f}" for v in vals) + "\n")
                log.flush()
            if debug and it >= args.max_iters:
                stop = True
                break

        for s in scheds.values():
            s.step()
        train_seconds += time.time() - t0
        n = max(n, 1)
        print(f"epoch {epoch + 1}/{total_epochs}  {time.time() - t0:.0f}s  lr {lr:.2e}  "
              f"G_adv {sums[0] / n:.3f}  cyc {(sums[2] + sums[3]) / n:.3f}  D_Y {sums[6] / n:.3f}", flush=True)

        last = epoch + 1 == total_epochs
        # Debug runs never checkpoint, so a repeated debug command starts afresh.
        if not debug and ((epoch + 1) % args.save_every == 0 or last):
            save_checkpoint(epoch)
        if stop:
            break
    log.close()

    torch.save({"G": G.state_dict(), "F": F.state_dict(), "netG": netG_name}, run_dir / "final_G.pt")
    if debug:
        print(f"debug run stopped after {it} iterations: {run_dir} (no DONE written)")
        return
    done = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "epochs": total_epochs, "total_iters": it,
            "iters_per_epoch": len(loader), "train_hours": round(train_seconds / 3600, 3), "gpu": gpu_name(),
            "gpus_all_sessions": session_gpus(run_dir)}
    write_atomic(run_dir / "DONE", json.dumps(done, indent=1))
    if not args.keep_checkpoint:
        ckpt_path.unlink(missing_ok=True)
    print(f"finished: {run_dir}  {json.dumps(done)}")


if __name__ == "__main__":
    main()
