#!/bin/bash
# Part D2: MPI + OpenMP with 12 cores in total, split in different ways.
source "$(dirname "$0")/bench_lib.sh"
S=$SWEEP; BH=${BH:-16}; T=${HTILE:-256}

start_log hybrid
for run in $(seq $RUNS); do
    rec "version=mpi P=12 threads=1 Bh=$BH N=$S M=$S id=$ID run=$run" $MPIRUN -np 12 bin/sw_mpi $S $S $ID $BH
    for pt in "1 12" "2 6" "3 4" "4 3" "6 2"; do set -- $pt
        for HB in 2048 4096 8192; do
            rec "version=hybrid P=$1 threads=$2 Bh=$HB T=$T N=$S M=$S id=$ID run=$run" \
                env OMP_NUM_THREADS=$2 $MPIRUN -np $1 bin/sw_hybrid $S $S $ID $HB $T
        done
    done
done; finish
