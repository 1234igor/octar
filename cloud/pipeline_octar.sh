#!/bin/bash
# On the pod: train OctAR (8^3 or 16^3), then generate eval samples across sampling settings, then DONE.
# usage: bash cloud/pipeline_octar.sh RES NAME STEPS DIM DEPTH HEADS KV_HEADS BS_BLOCK BATCH ACCUM SAVE_STEPS [extra args]
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=4
RES=$1; NAME=$2; STEPS=$3; DIM=$4; DEPTH=$5; HEADS=$6; KV_HEADS=$7; BS_BLOCK=$8; BATCH=$9; ACCUM=${10}; SAVE_STEPS=${11}
shift 11

python -u -m vm.octar train \
  --name "$NAME" --tokens data/octar --res "$RES" --steps "$STEPS" \
  --dim "$DIM" --depth "$DEPTH" --heads "$HEADS" --kv-heads "$KV_HEADS" --block-size "$BS_BLOCK" \
  --batch "$BATCH" --accum "$ACCUM" --save-steps "$SAVE_STEPS" \
  --amp --eval-every 2500 --sample-every 5000 "$@"

# Generate step-matched comparison checkpoint eval (if saved, e.g. 25k for 8^3, 20k for 16^3)
if [ -n "$SAVE_STEPS" ]; then
  for ST in $(echo "$SAVE_STEPS" | tr ',' ' '); do
    CK="runs/$NAME/ckpt_$(printf '%06d' "$ST").pt"
    if [ -f "$CK" ]; then
      python -u -m vm.octar gen --ckpt "$CK" --batch 50 --seed0 0 --seeds 2 \
        --out "runs/$NAME/g0_step${ST}_geo45_col22.npz" --cfg-geo 4.5 --cfg-col 2.2 --sym-bias 2 --best-of 8
    fi
  done
fi

# Sampling sweep on final best.pt: seeds 2-3 (selection) and seeds 0-1 (report)
G="python -u -m vm.octar gen --ckpt runs/$NAME/best.pt --batch 50"
for S in 2 0; do
  $G --seed0 $S --out "runs/$NAME/g${S}_plain.npz"       --cfg-geo 4.5 --cfg-col 2.2 --sym-bias 0 --best-of 1
  $G --seed0 $S --out "runs/$NAME/g${S}_geo45_col22.npz" --cfg-geo 4.5 --cfg-col 2.2 --sym-bias 2 --best-of 8
  $G --seed0 $S --out "runs/$NAME/g${S}_geo35_col20.npz" --cfg-geo 3.5 --cfg-col 2.0 --sym-bias 2 --best-of 8
  $G --seed0 $S --out "runs/$NAME/g${S}_geo55_col25.npz" --cfg-geo 5.5 --cfg-col 2.5 --sym-bias 2 --best-of 8
  $G --seed0 $S --out "runs/$NAME/g${S}_geo45_col15.npz" --cfg-geo 4.5 --cfg-col 1.5 --sym-bias 2 --best-of 8
  $G --seed0 $S --out "runs/$NAME/g${S}_geo45_col22_t085.npz" --cfg-geo 4.5 --cfg-col 2.2 --temp-geo 0.85 --temp-col 0.85 --sym-bias 2 --best-of 8
done
echo DONE
