#!/bin/bash
# Build native/bin/libxtk.so (the one-kernel tail of the lean imagined step, xsoma/tailk.py, `--kin 4`) with g++ and the CUDA
# wheels of the Python environment. No nvcc: the kernel text is generated in Python and compiled by NVRTC at the first call.
# use: bash native/build_xtk.sh [VENV]    (VENV default: the environment of the python in PATH)
VENV=${1:-$(python -c "import sys; print(sys.prefix)")}
V=$(ls -d $VENV/lib/python3.*/site-packages/nvidia | head -1)
J=$(ls -d $VENV/lib/python3.*/site-packages/jaxlib | head -1)
cd "$(dirname "$0")" || exit 9
mkdir -p bin
g++ -O2 -std=c++17 -shared -fPIC xtk.cpp -o bin/libxtk.so -I$J/include -I$V/cuda_runtime/include -I$V/cuda_nvrtc/include -I$V/cuda_nvcc/include -I$V/cuda_cccl/include \
  $V/cuda_nvrtc/lib/libnvrtc.so.12 -Wl,-rpath,$V/cuda_nvrtc/lib -lcuda && echo BUILD_OK libxtk || exit 3
