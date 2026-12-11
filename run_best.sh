#!/bin/bash
# One measured best form of xsoma from start to score (TRACK INTEGRATE). use: bash run_best.sh FORM LOG_DIR [SEED] [MINUTES] [more train.py flags]
#   FORM best1 (one card) | best2 (two cards) | best3 (three cards) | best3r (best3 on the README clock: nothing runs before the clock) | best4
#   (four cards). A form of N cards uses the
#   first N cards of CUDA_VISIBLE_DEVICES (default 0,1,2,3). Every form needs the environment of tools/fast_env.sh (source it
#   first, it sets PY_TRAIN). The evaluator runs after the training in the pinned environment of the README (python), as for
#   every measured number. MINUTES: 15 is the published length (a checkpoint every 0.25 min). Below 2 the run shows the time to
#   the target on the fine grid of the headline numbers: a checkpoint at every log line (every 25 iterations: 0.1 to 0.4 s).
set -u
P=${1:?form}; LOG=${2:?log dir}; SEED=${3:-0}; MIN=${4:-15}; PY=${PY_TRAIN:-python}
for a in "${@:5}"; do case $a in --form|--form=*|--log_dir|--log_dir=*|--seed|--seed=*|--minutes|--minutes=*|--eval_n|--eval_n=*)
  echo "run_best.sh: $a is set by FORM LOG_DIR SEED MINUTES (the evaluation runs once after the training)"; exit 2 ;; esac; done
case $P in best4) N=4; FINE="--ckpt_minutes 0" ;;
           best3|best3r) N=3; FINE="--ckpt_minutes 0" ;;
           best2) N=2; FINE="--ckpt_minutes 0" ;;
           best1) N=1; FINE="--log_every 25 --ckpt_minutes 0" ;;
           *) echo "run_best.sh: unknown form $P (best1, best2, best3, best3r, best4)"; exit 2 ;; esac
NV=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | awk -F, '{ print NF }')   # a form on fewer cards would run another layout without a word
[ $NV -ge $N ] || { echo "run_best.sh: $P needs $N cards, CUDA_VISIBLE_DEVICES names $NV"; exit 2; }
case $LOG in /*) ;; *) LOG=$PWD/$LOG ;; esac
[ -e "$LOG" ] && { echo "run_best.sh: $LOG exists, give a new folder (two runs in one folder mix their checkpoints and evaluation rows)"; exit 2; }
cd "$(dirname "$0")" || exit 9
[ -f native/bin/libxtk.so ] || bash native/build_xtk.sh "$($PY -c 'import sys; print(sys.prefix)')" > /dev/null 2>&1 || { echo "run_best.sh: native/build_xtk.sh failed (the forms need the native kernels)"; exit 3; }
export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f1-$N)
GRID="--ckpt_minutes 0.25"; [ "$(awk -v m="$MIN" 'BEGIN { print (m < 2) }')" = 1 ] && GRID=$FINE
$PY train.py --form $P --seed $SEED --minutes $MIN $GRID --eval_n 0 --log_dir $LOG "${@:5}" || exit $?
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}   # the evaluator runs on the first card of the allocation
python -m xsoma.evaluate $LOG
