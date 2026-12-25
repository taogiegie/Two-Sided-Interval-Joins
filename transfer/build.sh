#!/bin/bash
set -eu
mkdir -p res
cat G/common7.cu strict.cu >joint.cu
nvcc -arch=sm_89 -O3 --ftz=false --prec-div=true --prec-sqrt=true -lineinfo -cubin joint.cu -o G/paired.cubin
python -B build10.py
bash buildsplit

