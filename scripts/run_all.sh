#!/bin/bash
# Rebuilds everything, tests it, repeats all CPU measurements and redraws the
# figures (about 12 minutes). Close other programs first and use mains power.
cd "$(dirname "$0")/.." || exit 1
set -e
make
scripts/hardware.sh
bash scripts/test.sh | tee logs/cpu_tests.log
scripts/bench_openmp.sh
scripts/bench_mpi.sh
scripts/bench_hybrid.sh
scripts/bench_summary.sh
python3 scripts/analyze.py
echo "CUDA is measured separately on a GPU machine: scripts/run_cuda.sh"
