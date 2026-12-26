# CE-403 term project: parallel Smith-Waterman wavefronts

The same local sequence alignment (best score, its position, checksum of the whole
table) as sequential, OpenMP (anti-diagonal, tiled), MPI pipeline, CUDA (naive, tiled,
optimized) and MPI + OpenMP (extension D2, with and without barriers).
Personal ID used for all measurements: 1006646 (seed 1006646017, match 2, mismatch -3, gap -5).

## Files
| Path | Content |
|---|---|
| `src/common.h` | sequence generator, parameters from the ID, recurrence, tie-break, output |
| `src/sw_seq.c` | A.1 sequential, two row buffers |
| `src/sw_omp_diag.c` | A.2 OpenMP, three anti-diagonals |
| `src/block.h` | one block (`compute_block`) and a tile wavefront (`compute_tiled`) |
| `src/sw_omp_tiled.c` | A.3 OpenMP, T x T tiles |
| `src/pingpong.c` | B.1 ping-pong |
| `src/sw_mpi.c` | B.2-B.3 MPI pipeline; with `-DHYBRID` it is D2, first version |
| `src/sw_hybrid_pipe.c` | D2, improved version without barriers |
| `src/cuda_common.h` | GPU sequence generation and GPU reduction |
| `src/sw_cuda_{naive,tiled,opt}.cu` | C.1, C.2, C.3 |
| `src/sw_full.c` | full-table reference, tests only |
| `scripts/` | tests, benchmarks, analysis |
| `logs/` | raw output of the scripts; every number in the report comes from here |
| `report/` | LaTeX source and PDF |

## Build and run
On Linux with GCC, Open MPI and Python (numpy, matplotlib):

    make                                   # all CPU versions
    bin/sw_seq 1000 1000 0                 # N M ID
    OMP_NUM_THREADS=8 bin/sw_omp_diag 1000 1000 0
    OMP_NUM_THREADS=8 bin/sw_omp_tiled 1000 1000 0 512          # ... T
    mpirun -np 4 bin/sw_mpi 1000 1000 0 16                      # ... Bh
    OMP_NUM_THREADS=4 mpirun -np 2 bin/sw_hybrid 1000 1000 0 4096 256   # ... Bh T
    OMP_NUM_THREADS=4 mpirun -np 2 bin/sw_hybrid_pipe 1000 1000 0 64 1024    # ... T W
    make cuda                              # needs nvcc
    bin/sw_cuda_naive 1000 1000 0
    bin/sw_cuda_tiled 1000 1000 0 256      # ... T
    bin/sw_cuda_opt   1000 1000 0 256 1024 # ... T W

Every program prints `best=.. i=.. j=.. checksum=.. time=..`.

Without Linux, use the container (from this folder):

    docker build -t ce403-cpu docker
    docker run --rm -it --shm-size=1g -v "$PWD:/work" ce403-cpu bash

## Tests and measurements
    make test                  # public results + 80 awkward size / ID combinations
    scripts/run_all.sh         # everything on the CPU
    scripts/run_cuda.sh        # everything on a GPU machine

`colab/run_cuda.ipynb` is a self-contained notebook that runs `run_cuda.sh` on a free
Colab GPU. Recreate it with `python colab/make_notebook.py` after changing the sources.
`RUNS`, `SWEEP`, `FULL` and `ID` can be overridden, e.g. `RUNS=3 ID=5 scripts/bench_mpi.sh mpi_strong`.
