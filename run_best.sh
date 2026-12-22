#!/bin/bash
# Run one XSoma form from training to evaluation:
#   bash run_best.sh FORM LOG_DIR [SEED] [MINUTES] [extra train.py flags]
#
#   FORM: best1 | best2 | best3 | best3r | best4 | best4r | fullret1 | fullret4 | sim2real1 | sim2real4 (defined in train.py, FORMS).
#   An N-GPU form uses the first N cards of CUDA_VISIBLE_DEVICES (default 0,1,2,3).
#   Source tools/fast_env.sh first to prepare the NablaEngine training environment (sets PY_TRAIN).
#   Evaluation runs afterwards in the pinned environment (python in PATH) on MuJoCo Warp.
#   MINUTES: 15 is the published run length (checkpoint every 15 s); below 2 uses the fine grid.
set -u
P=${1:?form}; LOG=${2:?log dir}; SEED=${3:-0}; MIN=${4:-15}; PY=${PY_TRAIN:-python}
for a in "${@:5}"; do case "$a" in --form|--form=*|--log_dir|--log_dir=*|--seed|--seed=*|--minutes|--minutes=*|--eval_n|--eval_n=*)
  echo "run_best.sh: $a is set by FORM LOG_DIR SEED MINUTES (the evaluation runs once after the training)"; exit 2 ;; esac; done
case "$P" in
  best4|best4r|fullret4|sim2real4) N=4; FINE="--ckpt_minutes 0" ;;
  best3|best3r)                  N=3; FINE="--ckpt_minutes 0" ;;
  best2)                         N=2; FINE="--ckpt_minutes 0" ;;
  best1|fullret1|sim2real1)      N=1; FINE="--log_every 25 --ckpt_minutes 0" ;;
  *) echo "run_best.sh: unknown form $P (best1, best2, best3, best3r, best4, best4r, fullret1, fullret4, sim2real1, sim2real4)"; exit 2 ;;
esac
NV=$(echo "${CUDA_VISIBLE_DEVICES:-0,1,2,3}" | awk -F, '{ print NF }')
[ "$NV" -ge "$N" ] || { echo "run_best.sh: $P needs $N cards, CUDA_VISIBLE_DEVICES names $NV"; exit 2; }
case "$LOG" in /*) ;; *) LOG="$PWD/$LOG" ;; esac
[ -e "$LOG" ] && { echo "run_best.sh: $LOG exists, give a new folder (two runs in one folder mix their checkpoints and evaluation rows)"; exit 2; }
cd "$(dirname "$0")" || exit 9
[ -f native/bin/libxtk.so ] && [ -f native/bin/libxsdev.so ] || bash native/build_xtk.sh "$("$PY" -c 'import sys; print(sys.prefix)')" > /dev/null 2>&1 || { echo "run_best.sh: native/build_xtk.sh failed (the forms need the native kernels)"; exit 3; }
export CUDA_VISIBLE_DEVICES=$(echo "${CUDA_VISIBLE_DEVICES:-0,1,2,3}" | cut -d, -f1-"$N")
GRID="--ckpt_minutes 0.25"
[ "$(awk -v m="$MIN" 'BEGIN { print (m < 2) }')" = 1 ] && GRID="$FINE"
"$PY" train.py --form "$P" --seed "$SEED" --minutes "$MIN" $GRID --eval_n 0 --log_dir "$LOG" "${@:5}" || exit $?
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
python -m xsoma.evaluate "$LOG"
