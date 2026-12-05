#!/usr/bin/env bash
# Train and test the 9 models of sunetgan/train.py with seeds 0, 1, 2, in the
# priority order of Reproduction_SPEC.md section 7. Finished runs (DONE file,
# 944 test images made from the current final_G.pt) are skipped, and interrupted
# runs resume from checkpoint.pt,
# so the same command can be re-run after a Colab disconnect.
#
#   bash run_all.sh DATAROOT RUNS_DIR [model ...]
#
# To use several Colab sessions at once, give each session its own models, e.g.
#   session 1: bash run_all.sh $DATA $RUNS sunetgan netG_F netG_A
#   session 2: bash run_all.sh $DATA $RUNS netD_A netG_C netG_B
#   session 3: bash run_all.sh $DATA $RUNS cyclegan netG_E netG_D
set -euo pipefail

DATAROOT=${1:?usage: run_all.sh DATAROOT RUNS_DIR [model ...]}
RUNS=${2:?usage: run_all.sh DATAROOT RUNS_DIR [model ...]}
shift 2
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
  MODELS=(sunetgan netD_A cyclegan netG_F netG_C netG_E netG_A netG_B netG_D)
fi
HERE="$(cd "$(dirname "$0")" && pwd)"
command -v sha1sum >/dev/null || sha1sum() { shasum -a 1 "$@"; }   # macOS has only shasum

for m in "${MODELS[@]}"; do
  for s in 0 1 2; do
    run="$RUNS/${m}_seed${s}"
    n_fake=$(find "$run/test_fake_B" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l || true)
    # Finished = trained (DONE), 944 test images, and test_fake_B/SOURCE names the current weights.
    source_ok=0
    if [ -f "$run/final_G.pt" ] && [ -f "$run/test_fake_B/SOURCE" ]; then
      want="final_G.pt sha1=$(sha1sum "$run/final_G.pt" | cut -d' ' -f1)"
      [ "$(tr -d '\r\n' < "$run/test_fake_B/SOURCE")" = "$want" ] && source_ok=1
    fi
    if [ -f "$run/DONE" ] && [ "$n_fake" -eq 944 ] && [ "$source_ok" -eq 1 ]; then
      echo "skip $m seed $s (done)"
      continue
    fi
    echo "=== $m seed $s ==="
    if [ ! -f "$run/DONE" ]; then
      python "$HERE/sunetgan/train.py" --dataroot "$DATAROOT" --model "$m" --seed "$s" --out "$RUNS"
    fi
    python "$HERE/sunetgan/test.py" --dataroot "$DATAROOT" --run "$run"
  done
done
