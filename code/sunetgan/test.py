"""Generate synthesized photos for the 944 test sketches with a trained run.

  python test.py --dataroot /content/CUFSF_processed/unaligned \
      --run /content/drive/MyDrive/sunetgan_runs/sunetgan_seed0

Writes <run>/test_fake_B/<id>.png (G(sketch)), one per file in testA/.
As in the official CycleGAN test script without --eval, normalization and
dropout layers stay in training mode; the RNG is seeded so the output is
reproducible.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import networks  # noqa: E402
from train import list_images, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True, help="folder with testA/")
    ap.add_argument("--run", required=True, help="run folder containing final_G.pt")
    ap.add_argument("--seed", type=int, default=0, help="seed for dropout at test time")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.run)
    state = torch.load(run / "final_G.pt", map_location=device, weights_only=False)
    G = networks.define_G(state["netG"]).to(device)
    G.load_state_dict(state["G"])
    G.train()   # match the official CycleGAN test behaviour (no --eval)
    set_seed(args.seed)

    tf = T.Compose([T.Resize((256, 256), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    out_dir = run / "test_fake_B"
    out_dir.mkdir(exist_ok=True)
    # Remove the old SOURCE first: if this test is interrupted, the folder must not
    # look complete (SOURCE is written again only after all images are saved).
    (out_dir / "SOURCE").unlink(missing_ok=True)
    for old in out_dir.glob("*.png"):   # never mix images from different weights
        old.unlink()
    files = list_images(Path(args.dataroot) / "testA")
    with torch.no_grad():
        for p in files:
            x = tf(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
            y = G(x)[0].cpu().clamp(-1, 1)
            # Truncate like the official tensor2im ((x + 1) / 2 * 255, astype uint8),
            # so our outputs and the Pix2Pix outputs are quantized the same way.
            img = ((y + 1) / 2 * 255).byte().permute(1, 2, 0).numpy()
            Image.fromarray(img).save(out_dir / f"{p.stem}.png")
    # Record which weights produced these images, so check_runs.py can detect stale outputs.
    weights = run / "final_G.pt"
    (out_dir / "SOURCE").write_text(f"final_G.pt sha1={file_sha1(weights)}\n")
    print(f"wrote {len(files)} images to {out_dir}")


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    main()
