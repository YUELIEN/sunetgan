# SUNetGAN: code, training logs, and results

Code and result files for the manuscript *Research on Sketch-to-Real Image Translation Using SUNetGAN*
(re-implementation prepared for the revision). The repository contains **no images and no trained weights**.

## About this code

This code is a **re-implementation written from the description in the original manuscript** (SUNetGAN by Ting-Wei Su et al.).
The original training code, logs, and models could not be recovered, so every model was implemented and re-trained
from scratch for the revision. The architecture, the ablation variants, the data split, the training settings, and the
evaluation metrics were defined by the authors before training. The code was written with the assistance of a
generative AI tool (Claude Opus 5.5, Anthropic) and was reviewed, run, and checked by the authors; see the
AI-use disclosure in the manuscript. Where the original description was not fully specified, the assumptions listed in
"Implementation assumptions" below were made; they were confirmed with the original author (Ting-Wei Su).
Results of this re-implementation differ from those reported in the first submission.

## What is included

| Folder | Content |
|---|---|
| `code/` | Training, testing, preprocessing, and evaluation scripts (`code/sunetgan/` is the model code) |
| `data/split_ids.json` | IDs of the 250 training and 944 test subjects (random split, seed 0, subject-disjoint) |
| `data/feret_files.csv` | FERET image file used for each subject (file names only, no images) |
| `logs/` | Per-run `loss_log.csv`, `config.json`, `sessions.log`, `DONE` for the own models; U-GAT-IT and Pix2Pix training logs |
| `results/` | Evaluation tables (`summary.csv`, `metrics_per_run.csv`, `tables.tex`), model statistics, training-curve figures |

`results/seeds0-2/` holds the main tables (every model, seeds 0-2). `results/seeds0-6_sunetgan_netD_A/` holds
the evaluation in which SUNetGAN and netD_A were trained with four more seeds (3-6); the other models have seeds 0-2 only.
Each folder also has `per_image/<run>.csv` with the per-image metrics (test-subject ID, LPIPS, FSIM, SSIM, ID-Sim, Rank-1 hit). `seeds0-2/per_image/` has the 33 runs of seeds 0-2; `seeds0-6_sunetgan_netD_A/per_image/` has only the eight additional runs (seeds 3-6 of SUNetGAN and netD_A), and the CSV files in that folder list all 41 runs.

## What is not included, and why

* **Images.** CUFSF sketches are available from the CUHK CUFSF page; the photographs belong to the Color FERET
  database (NIST), which is distributed under a release agreement that does not allow redistribution. Obtain both
  yourself. Processed images, generated photos, and figures that show FERET photos are therefore not published here.
* **Trained weights.** The models were trained on the FERET photographs and are therefore not posted here.
  They are available from the corresponding author upon request to researchers who have obtained the FERET database.
* **Official baselines.** Pix2Pix (`pytorch-CycleGAN-and-pix2pix`) and U-GAT-IT (`UGATIT-pytorch`) are run from
  their official repositories. The only change is the replacement of `iterator.next()` with `next(iterator)` in
  `UGATIT.py`; `code/run_seeded.py` fixes the random seeds because the official scripts have no seed option.

## Data preparation

```bash
python code/preprocess_cufsf.py --cuhk <CUFSF folder> --feret <Color FERET root> --out <processed>
python code/check_data.py --processed <processed>
```

The script aligns the sketches and photos, crops to 200x250, pads to 256x256, converts photos to gray scale, and writes
the split. Its split (`split_seed = 0`) corresponds to `data/split_ids.json`.

## Training and evaluation

Own models (9 variants x seeds 0-2; resumable from `checkpoint.pt`, finished runs are skipped):

```powershell
powershell -ExecutionPolicy Bypass -File code/run_local.ps1 -Data <processed>/unaligned -Runs <runs> [-Seeds 0,1,2] [model ...]
powershell -ExecutionPolicy Bypass -File code/run_baselines_local.ps1 -Data <processed> -Runs <runs> -Ext <external>
```

or directly: `python code/sunetgan/train.py --dataroot <processed>/unaligned --model sunetgan --seed 0 --out <runs>`
followed by `python code/sunetgan/test.py --dataroot <processed>/unaligned --run <runs>/sunetgan_seed0`.
Models: `cyclegan netG_A netG_B netG_C netG_D netG_E netG_F netD_A sunetgan`.

```bash
python code/check_runs.py --runs <runs>
python code/evaluate.py --real <processed>/unaligned/testB --runs <runs> --out results [--seeds 0 1 2]
python code/plot_curves.py --runs <runs> --models cyclegan netG_C netG_E netG_F sunetgan --out results/figures
python code/model_stats.py --out results/model_stats.csv      # run on an otherwise idle GPU
```

Metrics: LPIPS (AlexNet v0.1), FID (Inception pool3), FSIM, SSIM, ID-Sim and Rank-1 (ArcFace buffalo_l `w600k_r50`).

## Training setup

Unpaired CycleGAN-style training on 250 sketches and 250 photos; 200 epochs x 250 iterations (50,000), batch size 1; Adam
(lr 2e-4 for 100 epochs, then linear decay to 0; beta1 = 0.5); lambda_cyc = 10, lambda_identity = 5; image pool 50;
BCE (vanilla) adversarial loss; resize to 286, random crop 256, horizontal flip. Pix2Pix is trained on the paired images.
U-GAT-IT uses the light version with 50,000 iterations.

## Implementation assumptions

The following choices were made where the original description was not fully specified (confirmed with the original author):
spectral normalization only in the two down-sampling convolutions and the residual blocks of the generator ("full SN");
SP-SEA block output = input + ResNet path + self-attention path (SAGAN-style attention, gamma initialized to 0);
batch normalization and Dropout(0.5) in the SUNet-based variants, instance normalization without dropout in the
CycleGAN-based variants; no switch to evaluation mode at test time (as in the official CycleGAN test script).

## Environment

Python 3.10.18, PyTorch 2.4.1, CUDA 12.4, one NVIDIA RTX 4000 Ada GPU. Evaluation used a separate virtual environment
(see `code/requirements.txt`). **ArcFace is run directly with ONNX Runtime instead of the InsightFace package**; the
preprocessing follows the package, but the embeddings were not compared numerically with those of the package.
`code/evaluate.py` uses the package if it is installed.

## Notes

* Run `check_runs.py` before evaluating: a run counts as finished only if `DONE` exists, `test_fake_B/` has 944 images,
  and `test_fake_B/SOURCE` matches the SHA-1 of `final_G.pt`.
* Statistical comparisons in the manuscript use Welch's t-test on per-run values (n = 3 or 7).

## License

See `LICENSE` for the code in this repository. The official Pix2Pix and U-GAT-IT code, CUFSF, and Color FERET have their own licenses.

## Citation

If you use this code, please cite the original SUNetGAN manuscript and the revised manuscript [full references to be added after publication].
