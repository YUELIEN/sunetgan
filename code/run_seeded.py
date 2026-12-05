"""Run an official training/test script (pix2pix, U-GAT-IT) with a fixed seed.

Neither the official pytorch-CycleGAN-and-pix2pix train.py nor UGATIT-pytorch
main.py has a --seed option. This wrapper seeds Python, NumPy and PyTorch and
then runs the script unchanged, as if it were started directly. Run it from the
official repository's folder so that its local imports resolve:

  cd pytorch-CycleGAN-and-pix2pix
  python ../code/run_seeded.py --seed 0 train.py --dataroot <processed>/aligned \
      --name pix2pix_seed0 --model pix2pix --direction AtoB

  cd UGATIT-pytorch
  python ../code/run_seeded.py --seed 0 main.py --dataset CUFSF_seed0 --light True \
      --iteration 50000 --save_freq 50000 --phase train

DataLoader workers derive their seeds from the seeded global torch RNG, so the
data order is fixed as well. GPU kernels are not bit-exact, as in our own runs.
"""
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    if len(sys.argv) < 4 or sys.argv[1] != "--seed":
        sys.exit("usage: run_seeded.py --seed N script.py [script arguments ...]")
    seed = int(sys.argv[2])
    script = sys.argv[3]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    sys.argv = [script] + sys.argv[4:]
    sys.path.insert(0, str(Path(script).resolve().parent))
    print(f"[run_seeded] seed={seed} running {' '.join(sys.argv)}", flush=True)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
