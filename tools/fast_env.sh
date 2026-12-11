#!/bin/bash
# The environment of the forms that use NablaEngine (TRACK INTEGRATE). SOURCE it:  . tools/fast_env.sh
# It builds once (about 5 minutes, needs uv and curl) in ~/.xm_fast (or $XM_FAST): Python 3.12 with the pins of requirements.txt,
# nablaengine 1.0.5 (--no-deps) and nvcc 12.8 from conda-forge. Then it sets PY_TRAIN (the python for train.py), NVCC, DK_ENGINE
# and the PATH. The evaluators stay in the pinned Python 3.11 environment of the README.
F=${XM_FAST:-$HOME/.xm_fast}; R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); mkdir -p $F
if [ ! -f $F/ok ]; then
  if [ ! -x $F/cuda/bin/nvcc ]; then
    mkdir -p $F/mm; curl -Ls --max-time 180 -o $F/mm/micromamba https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 && chmod +x $F/mm/micromamba
    MAMBA_ROOT_PREFIX=$F/mmroot $F/mm/micromamba create -y -q -p $F/cuda -c conda-forge "cuda-nvcc=12.8" "cuda-cudart-dev=12.8" "cuda-version=12.8" gxx_linux-64
  fi
  [ -x $F/venv/bin/python ] || uv venv -q --python 3.12 $F/venv
  uv pip install -q --python $F/venv/bin/python -r $R/requirements.txt && uv pip install -q --python $F/venv/bin/python --no-deps nablaengine==1.0.5 && [ -x $F/cuda/bin/nvcc ] && touch $F/ok
fi
if [ -f $F/ok ]; then export PY_TRAIN=$F/venv/bin/python NVCC=$F/cuda/bin/nvcc DK_ENGINE=forest PATH=$F/cuda/bin:$PATH; echo "fast environment ready: $PY_TRAIN"; else echo "fast environment FAILED"; return 1; fi
