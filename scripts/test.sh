#!/bin/bash
# Correctness tests for the CPU versions.
#   1. the public results of the assignment (ID 0)
#   2. awkward sizes and all 8 parameter sets, compared with the full-table version
# Jobs run in parallel; nothing is timed here. Exit code 0 = everything passed.
cd "$(dirname "$0")/.." || exit 1
export OMPI_MCA_rmaps_base_oversubscribe=1 OMPI_MCA_hwloc_base_binding_policy=none
# many tests share the cores: waiting threads and ranks must sleep, not spin
export OMP_WAIT_POLICY=passive OMPI_MCA_mpi_yield_when_idle=1

strip_time() { sed 's/ time=.*//'; }
check() {  # check <expected> <label> <command...>
    local want=$1 label=$2; shift 2
    local got; got=$("$@" 2>&1 | strip_time)
    if [ "$got" = "$want" ]; then echo "PASS $label"; else echo "FAIL $label: got '$got' want '$want'"; fi
}
all_versions() {  # all_versions <N> <M> <ID> <expected>
    local N=$1 M=$2 ID=$3 want=$4 s="$1x$2 id=$3"
    check "$want" "seq    $s" bin/sw_seq $N $M $ID
    for t in 1 3 8; do
        check "$want" "diag   $s threads=$t" env OMP_NUM_THREADS=$t bin/sw_omp_diag $N $M $ID
        for T in 1 7 64 512; do
            [ $T = 1 ] && [ $((N * M)) -gt 100000 ] && continue
            check "$want" "tiled  $s threads=$t T=$T" env OMP_NUM_THREADS=$t bin/sw_omp_tiled $N $M $ID $T
        done
    done
    for P in 1 3 4; do
        for Bh in 1 50 1024; do
            check "$want" "mpi    $s P=$P Bh=$Bh" mpirun -np $P bin/sw_mpi $N $M $ID $Bh
        done
        check "$want" "hybrid $s P=$P Bh=100 T=16" env OMP_NUM_THREADS=3 mpirun -np $P bin/sw_hybrid $N $M $ID 100 16
        check "$want" "pipe   $s P=$P 30x70" env OMP_NUM_THREADS=3 mpirun -np $P bin/sw_hybrid_pipe $N $M $ID 30 70
    done
}
random_case() { all_versions $1 $2 $3 "$(bin/sw_full $1 $2 $3 | strip_time)"; }
export -f strip_time check all_versions random_case

{
    echo "all_versions 10 10 0 'best=4 i=3 j=5 checksum=53'"
    echo "all_versions 1000 1000 0 'best=22 i=356 j=813 checksum=1026557'"
    echo "all_versions 2000 3000 0 'best=24 i=1994 j=2135 checksum=6187447'"
    echo "all_versions 20000 20000 0 'best=32 i=4969 j=18131 checksum=411094352'"
    for s in "1 1" "1 2" "2 1" "1 500" "500 1" "3 2" "17 1000" "1000 17" "129 127" "777 1301"; do
        for id in 1 2 3 4 5 6 7 8; do echo "random_case $s $id"; done
    done
    for id in 1006646; do echo "random_case 1 1 $id"; echo "random_case 1999 1501 $id"; echo "random_case 641 4099 $id"; done
} | xargs -P "${JOBS:-8}" -d '\n' -I{} bash -c '{}' > /tmp/test.out 2>&1

grep -v '^PASS' /tmp/test.out | head -20
echo "passed: $(grep -c '^PASS' /tmp/test.out)  failed: $(grep -vc '^PASS' /tmp/test.out)"
! grep -qv '^PASS' /tmp/test.out
