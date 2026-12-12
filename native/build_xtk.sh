#!/bin/bash
# Build native/bin/libxtk.so (custom CUDA kernels for the lean imagined step and normalized layers,
# xsoma/tailk.py and xsoma/lnk.py) with g++ and the CUDA wheels of the Python environment.
# No nvcc needed: kernel source is generated in Python and compiled by NVRTC on first call.
# Usage: bash native/build_xtk.sh [VENV]    (VENV default: sys.prefix of python in PATH)
set -u
VENV=${1:-$(python -c "import sys; print(sys.prefix)")}
V=$(ls -d "$VENV"/lib/python3.*/site-packages/nvidia | head -1)
J=$(ls -d "$VENV"/lib/python3.*/site-packages/jaxlib | head -1)
cd "$(dirname "$0")" || exit 9
mkdir -p bin

# On headless login nodes without an NVIDIA driver, fall back to libcuda stubs for link time only (no RPATH).
CUDA_LINK="-lcuda"
if ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so' && ! g++ -x c++ - -shared -o /dev/null -lcuda </dev/null 2>/dev/null; then
  for d in \
    "${CUDA_STUB_DIR:-}" \
    "$(dirname "$VENV")/cuda/targets/x86_64-linux/lib/stubs" \
    "$(dirname "$(command -v nvcc 2>/dev/null || echo /nonexistent)")/../targets/x86_64-linux/lib/stubs" \
    "${CUDA_HOME:-/nonexistent}/lib64/stubs" \
    /usr/local/cuda/lib64/stubs; do
    if [ -n "$d" ] && [ -f "$d/libcuda.so" ]; then
      CUDA_LINK="-L$d -lcuda"
      break
    fi
  done
fi

g++ -O2 -std=c++17 -shared -fPIC xtk.cpp -o bin/libxtk.so \
  -I"$J/include" -I"$V/cuda_runtime/include" -I"$V/cuda_nvrtc/include" -I"$V/cuda_nvcc/include" -I"$V/cuda_cccl/include" \
  "$V/cuda_nvrtc/lib/libnvrtc.so.12" -Wl,-rpath,"$V/cuda_nvrtc/lib" $CUDA_LINK && echo BUILD_OK libxtk || exit 3
