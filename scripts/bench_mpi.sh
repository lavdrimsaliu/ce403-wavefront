#!/bin/bash
# Part B: ping-pong, block height, strong and weak scaling.
source "$(dirname "$0")/bench_lib.sh"
S=$SWEEP; BH=${BH:-16}

run_pingpong() {
start_log pingpong
$MPIRUN -np 2 bin/pingpong >> "$LOG" 2>>"$LOG.err"; finish
}

run_mpi_blockheight() {
start_log mpi_blockheight
for run in $(seq $RUNS); do for P in 4 8; do for B in 1 4 16 32 64 128 256 512 1024 2048 4096 8192; do
    rec "version=mpi P=$P Bh=$B N=$S M=$S id=$ID run=$run" $MPIRUN -np $P bin/sw_mpi $S $S $ID $B
done; done; done; finish
}

run_mpi_strong() {
start_log mpi_strong
for run in $(seq $RUNS); do for P in 1 2 4 6 8 10 12 14; do
    rec "version=mpi P=$P Bh=$BH N=$S M=$S id=$ID run=$run" $MPIRUN -np $P bin/sw_mpi $S $S $ID $BH
done; done; finish
}

run_mpi_weak() {
start_log mpi_weak
for run in $(seq $RUNS); do for P in 1 2 4 6 8 10 12 14; do
    rec "version=mpi P=$P Bh=$BH N=$S M=$((P * 10000)) id=$ID run=$run" \
        $MPIRUN -np $P bin/sw_mpi $S $((P * 10000)) $ID $BH
done; done; finish
}

# no argument = all sections, otherwise only the named ones
for section in ${*:-pingpong mpi_blockheight mpi_strong mpi_weak}; do run_$section; done
