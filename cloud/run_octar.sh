#!/bin/bash
# launch -> setup (retry on broken host) -> pipeline_octar.sh -> supervise (deletes pod at DONE)
# usage: cloud/run_octar.sh POD HOURS RES NAME STEPS DIM DEPTH HEADS KV_HEADS BS_BLOCK BATCH ACCUM SAVE_STEPS [extra]
set -e
cd "$(dirname "$0")/.."
POD=$1; HOURS=$2; shift 2
RES=$1
ARGS="$*"
PY_BIN="${PYTHON:-.venv/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="python3"
PY="$PY_BIN -u"
export VM_PACK=none VM_SHIP=data/octar
if [ "$RES" = "8" ]; then
  export VM_SHIP_SKIP="c16.npy,l2.npy,off16.npy,sym16.npy"
  GPUS=${GPUS:-"NVIDIA GeForce RTX 5080@COMMUNITY,NVIDIA A40@COMMUNITY,NVIDIA RTX 5000 Ada Generation@COMMUNITY,NVIDIA RTX PRO 4000 Blackwell@COMMUNITY,NVIDIA GeForce RTX 5090@COMMUNITY,NVIDIA L4@COMMUNITY"}
else
  export VM_SHIP_SKIP="c8.npy,sym8.npy"
  GPUS=${GPUS:-"NVIDIA RTX 5000 Ada Generation@COMMUNITY,NVIDIA A40@COMMUNITY,NVIDIA GeForce RTX 5090@COMMUNITY,NVIDIA RTX PRO 4000 Blackwell@COMMUNITY,NVIDIA L4@COMMUNITY"}
fi
for try in 1 2 3 4 5 6; do
  $PY cloud/pod.py launch "$POD" --hours "$HOURS" --gpu "$GPUS" || { echo "launch failed"; exit 1; }
  if $PY cloud/pod.py setup "$POD"; then ok=1; break; fi
  echo "setup failed on try $try: deleting this host and retrying with next GPU"
  BAD_GPU=$($PY_BIN -c "import json; print(json.load(open('runs/pods/$POD/pod.json'))['gpu'] + '@COMMUNITY')" 2>/dev/null || true)
  $PY cloud/pod.py stop "$POD"
  if [ -n "$BAD_GPU" ]; then
    GPUS=$($PY_BIN -c "g=[x for x in '$GPUS'.split(',') if x!='$BAD_GPU']; print(','.join(g+['$BAD_GPU']))")
  fi
done
[ -n "$ok" ] || { echo "no working host after $try tries"; exit 1; }
NAME=$(echo "$ARGS" | awk '{print $2}')
$PY cloud/pod.py run "$POD" "set -- $ARGS; $(cat cloud/pipeline_octar.sh)"
if command -v caffeinate >/dev/null 2>&1; then
  exec caffeinate -i $PY cloud/pod.py supervise "$POD" --run "$NAME"
else
  exec $PY cloud/pod.py supervise "$POD" --run "$NAME"
fi
