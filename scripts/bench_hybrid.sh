#!/bin/bash
# Part D2: MPI + OpenMP with 12 cores in total, split in different ways.
#   hybrid       barrier after every tile-diagonal; block = 2 tile rows per thread
#   hybrid_pipe  no barriers, a thread waits only for the tile row above
source "$(dirname "$0")/bench_lib.sh"
S=$SWEEP

start_log hybrid
for run in $(seq $RUNS); do
    rec "version=mpi P=12 threads=1 Bh=16 N=$S M=$S id=$ID run=$run" $MPIRUN -np 12 bin/sw_mpi $S $S $ID 16
    for pt in "1 12" "2 6" "3 4" "4 3" "6 2"; do set -- $pt
        B=$((2 * $2 * 512))
        rec "version=hybrid P=$1 threads=$2 Bh=$B T=512 N=$S M=$S id=$ID run=$run" \
            env OMP_NUM_THREADS=$2 $MPIRUN -np $1 bin/sw_hybrid $S $S $ID $B 512
        rec "version=hybrid_pipe P=$1 threads=$2 T=64 W=1024 N=$S M=$S id=$ID run=$run" \
            env OMP_NUM_THREADS=$2 $MPIRUN -np $1 bin/sw_hybrid_pipe $S $S $ID 64 1024
    done
done; finish
