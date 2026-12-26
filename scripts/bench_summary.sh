#!/bin/bash
# Summary table: every CPU version at the graded size, with peak memory.
source "$(dirname "$0")/bench_lib.sh"
F=$FULL; TIME="/usr/bin/time -f peak_kB=%M"
start_log summary
one() { # one "<labels>" command...   appends the result and the largest peak memory of any process
    local label=$1; shift; local out; out=$("$@" 2>&1)
    echo "$label $(grep '^best=' <<<"$out") peak_kB=$(grep -o 'peak_kB=[0-9]*' <<<"$out" | cut -d= -f2 | sort -n | tail -1)" >> "$LOG"; }
for run in $(seq $RUNS); do
    X="N=$F M=$F id=$ID run=$run"
    one "version=seq cores=1 $X" $TIME bin/sw_seq $F $F $ID
    one "version=omp_diag cores=14 $X" env OMP_NUM_THREADS=14 $TIME bin/sw_omp_diag $F $F $ID
    one "version=omp_tiled cores=14 T=512 $X" env OMP_NUM_THREADS=14 $TIME bin/sw_omp_tiled $F $F $ID 512
    one "version=mpi cores=14 P=14 Bh=16 $X" $MPIRUN -np 14 $TIME bin/sw_mpi $F $F $ID 16
    one "version=hybrid cores=14 P=2 threads=7 Bh=7168 T=512 $X" env OMP_NUM_THREADS=7 $MPIRUN -np 2 $TIME bin/sw_hybrid $F $F $ID 7168 512
    one "version=hybrid_pipe cores=14 P=2 threads=7 T=64 W=1024 $X" env OMP_NUM_THREADS=7 $MPIRUN -np 2 $TIME bin/sw_hybrid_pipe $F $F $ID 64 1024
done; finish
