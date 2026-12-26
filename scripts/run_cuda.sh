#!/bin/bash
# Part C: build, test, measure and profile the CUDA versions.
# Run on any Linux machine with an NVIDIA GPU (Colab: see colab/run_cuda.ipynb).
source "$(dirname "$0")/bench_lib.sh"
mkdir -p logs bin
make cuda 2>&1 | grep -v 'offline compilation' ; ls bin/sw_cuda_opt >/dev/null || exit 1
gcc -O3 -march=native -fopenmp src/sw_seq.c -o bin/sw_seq

{ echo "# $(date -u +%FT%TZ)"; nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm --format=csv
  nvcc --version | tail -2; lscpu | grep 'Model name'; } > logs/cuda_hardware.log 2>&1
cat logs/cuda_hardware.log | sed -n '/^name/,$p'

# ---- 1. correctness: public results, then awkward sizes against sw_seq ----
start_log cuda_tests
fails=0
check() { local want=$1; shift; local got; got=$("$@" 2>&1 | sed 's/ time=.*//')
    if [ "$got" = "$want" ]; then echo "PASS $*" >> "$LOG"; else echo "FAIL $*: $got (want $want)" >> "$LOG"; fails=$((fails+1)); fi; }
versions() { local want=$1; shift
    check "$want" bin/sw_cuda_naive "$@"
    for T in 1 32 100 256; do check "$want" bin/sw_cuda_tiled "$@" $T; done
    for TW in "1 1" "64 256" "100 33" "256 1024"; do check "$want" bin/sw_cuda_opt "$@" $TW; done; }
versions "best=4 i=3 j=5 checksum=53" 10 10 0
versions "best=22 i=356 j=813 checksum=1026557" 1000 1000 0
versions "best=24 i=1994 j=2135 checksum=6187447" 2000 3000 0
for T in 128 256; do check "best=32 i=4969 j=18131 checksum=411094352" bin/sw_cuda_tiled 20000 20000 0 $T; done
check "best=32 i=4969 j=18131 checksum=411094352" bin/sw_cuda_naive 20000 20000 0
check "best=32 i=4969 j=18131 checksum=411094352" bin/sw_cuda_opt 20000 20000 0 256 1024
for s in "1 1 1" "1 700 2" "700 1 3" "129 1000 4" "1777 513 5" "3001 2999 6" "300 5000 7" "1999 1501 $ID"; do
    versions "$(bin/sw_seq $s | sed 's/ time=.*//')" $s
done
echo "passed: $(grep -c ^PASS "$LOG")  failed: $fails" | tee -a "$LOG"

# ---- 2. measurements ----
start_log cuda_tilesize
F=$FULL
for run in $(seq $RUNS); do
    for T in 32 64 128 256 512 1024; do
        rec "version=cuda_tiled T=$T W=$T N=$F M=$F id=$ID run=$run" bin/sw_cuda_tiled $F $F $ID $T
        rec "version=cuda_opt T=$T W=$T N=$F M=$F id=$ID run=$run" bin/sw_cuda_opt $F $F $ID $T $T
    done
    for TW in "64 256" "64 512" "64 1024" "128 512" "128 1024" "128 2048" "256 512" "256 1024" "256 2048" "512 1024" "512 2048"; do
        set -- $TW
        rec "version=cuda_opt T=$1 W=$2 N=$F M=$F id=$ID run=$run" bin/sw_cuda_opt $F $F $ID $1 $2
    done
done; finish

start_log cuda_naive
for run in $(seq $RUNS); do for n in $((F/8)) $((F/4)) $((F/2)) $F; do
    rec "version=cuda_naive N=$n M=$n id=$ID run=$run" bin/sw_cuda_naive $n $n $ID
done; done; finish

best() { # fastest T and W (median) of one version
    python3 - "$1" <<'PY'
import re, sys, statistics as st, collections
g = collections.defaultdict(list)
for l in open('logs/cuda_tilesize.log'):
    r = dict(re.findall(r'(\w+)=(\S+)', l))
    if r.get('version') == sys.argv[1]: g[(r['T'], r['W'])].append(float(r['time']))
print(*min(g, key=lambda k: st.median(g[k])))
PY
}
set -- $(best cuda_tiled); BT=$1
OPT=$(best cuda_opt)
echo "fastest: tiled T=$BT, opt T W=$OPT"
{ echo "best_tiled_T=$BT best_opt_TW=$OPT"
  echo "naive:"; SW_MEM=1 bin/sw_cuda_naive $F $F $ID
  echo "tiled:"; SW_MEM=1 bin/sw_cuda_tiled $F $F $ID $BT
  echo "opt:";   SW_MEM=1 bin/sw_cuda_opt $F $F $ID $OPT; } > logs/cuda_memory.log 2>&1

# ---- 3. profiling ----
if command -v nsys >/dev/null; then
    for v in "naive" "tiled $BT" "opt $OPT"; do set -- $v; name=$1; shift
        nsys profile -q --force-overwrite=true -t cuda -o /tmp/nsys_$name bin/sw_cuda_$name $F $F $ID $* > /dev/null 2>&1
        nsys stats -q -r cuda_api_sum,cuda_gpu_kern_sum /tmp/nsys_$name.nsys-rep > logs/nsys_$name.log 2>&1
        echo "nsys_$name.log: $(wc -l < logs/nsys_$name.log) lines"
    done
else echo "nsys not found" | tee logs/nsys_missing.log; fi
if command -v ncu >/dev/null; then
    for v in "tiled $BT" "opt $OPT"; do set -- $v; name=$1; shift
        # one launch in the middle, where the tile-diagonal is longest
        ncu --kernel-name regex:'tile_kernel|wide_kernel' --launch-skip 97 --launch-count 1 \
            --section SpeedOfLight --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis \
            --section ComputeWorkloadAnalysis --section SchedulerStats \
            bin/sw_cuda_$name $F $F $ID $* > logs/ncu_$name.log 2>&1
        echo "ncu_$name.log: $(grep -c . logs/ncu_$name.log) lines"
    done
else echo "ncu not found" | tee logs/ncu_missing.log; fi
tar czf cuda_logs.tar.gz logs/cuda_* logs/ns* logs/ncu* && echo "DONE -> cuda_logs.tar.gz"
