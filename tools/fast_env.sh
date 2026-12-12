#!/bin/bash
# Build/activate the NablaEngine training environment for v2 forms. SOURCE it:  . tools/fast_env.sh
# Builds once in ~/.xm_fast (or $XM_FAST): Python 3.12 with requirements.txt pins, nablaengine 1.0.5
# (--no-deps), and nvcc 12.8 from conda-forge. Exports PY_TRAIN, NVCC, DK_ENGINE, and updates PATH.
# Evaluation stays in the pinned Python 3.11 environment (python in PATH).
_XM_F=${XM_FAST:-$HOME/.xm_fast}
_XM_R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$_XM_F"
if [ ! -f "$_XM_F/ok" ]; then
  if [ ! -x "$_XM_F/cuda/bin/nvcc" ]; then
    mkdir -p "$_XM_F/mm"
    curl -Ls --max-time 180 -o "$_XM_F/mm/micromamba" https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 && chmod +x "$_XM_F/mm/micromamba"
    MAMBA_ROOT_PREFIX="$_XM_F/mmroot" "$_XM_F/mm/micromamba" create -y -q -p "$_XM_F/cuda" -c conda-forge "cuda-nvcc=12.8" "cuda-cudart-dev=12.8" "cuda-version=12.8" gxx_linux-64
  fi
  [ -x "$_XM_F/venv/bin/python" ] || uv venv -q --python 3.12 "$_XM_F/venv"
  uv pip install -q --python "$_XM_F/venv/bin/python" -r "$_XM_R/requirements.txt" \
    && uv pip install -q --python "$_XM_F/venv/bin/python" --no-deps nablaengine==1.0.5 \
    && [ -x "$_XM_F/cuda/bin/nvcc" ] \
    && touch "$_XM_F/ok"
fi
if [ -f "$_XM_F/ok" ]; then
  export PY_TRAIN="$_XM_F/venv/bin/python" NVCC="$_XM_F/cuda/bin/nvcc" DK_ENGINE=forest PATH="$_XM_F/cuda/bin:$PATH"
  echo "fast environment ready: $PY_TRAIN"
else
  echo "fast environment FAILED"
  return 1
fi
unset _XM_F _XM_R
