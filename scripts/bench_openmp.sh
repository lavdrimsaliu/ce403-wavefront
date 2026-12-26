#!/bin/bash
# Part A: tile size, thread scaling, and the hardware ceiling.
# The run loop is outermost, so a slow phase of the machine hits all settings.
source "$(dirname "$0")/bench_lib.sh"
S=$SWEEP; THREADS="1 2 4 6 8 10 12 14 20"

run_openmp_tilesize() {
start_log openmp_tilesize
for run in $(seq $RUNS); do for T in 16 32 64 128 256 512 1024 2048 4096 8192; do
    rec "version=omp_tiled threads=14 T=$T N=$S M=$S id=$ID run=$run" \
        env OMP_NUM_THREADS=14 bin/sw_omp_tiled $S $S $ID $T
done; done; finish
}

run_openmp_threads() {
start_log openmp_threads
for run in $(seq $RUNS); do
    rec "version=seq threads=1 N=$S M=$S id=$ID run=$run" bin/sw_seq $S $S $ID
    for t in $THREADS; do
        rec "version=omp_diag threads=$t N=$S M=$S id=$ID run=$run" \
            env OMP_NUM_THREADS=$t bin/sw_omp_diag $S $S $ID
        rec "version=omp_tiled threads=$t T=${TILE:-512} N=$S M=$S id=$ID run=$run" \
            env OMP_NUM_THREADS=$t bin/sw_omp_tiled $S $S $ID ${TILE:-512}
    done
done; finish
}

# k independent copies of the sequential program at the same time: no
# dependencies, no synchronisation. Shows what the CPU itself can deliver.
run_cpu_ceiling() {
start_log cpu_ceiling
for run in $(seq $RUNS); do for k in $THREADS; do
    for c in $(seq $k); do
        rec "version=copies copies=$k copy=$c N=20000 M=20000 id=$ID run=$run" bin/sw_seq 20000 20000 $ID &
    done; wait
done; done; finish
}

# no argument = all sections, otherwise only the named ones
for section in ${*:-openmp_tilesize openmp_threads cpu_ceiling}; do run_$section; done
