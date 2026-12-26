CC     = gcc
MPICC  = mpicc
NVCC   = nvcc
CFLAGS = -O3 -march=native -Wall -Wextra -std=gnu11 -fopenmp
NVFLAGS = -O3

CPU  = bin/sw_seq bin/sw_full bin/sw_omp_diag bin/sw_omp_tiled
MPI  = bin/sw_mpi bin/sw_hybrid bin/sw_hybrid_pipe bin/pingpong
CUDA = bin/sw_cuda_naive bin/sw_cuda_tiled bin/sw_cuda_opt

.PHONY: all cpu mpi cuda test clean
all: cpu mpi
cpu: $(CPU)
mpi: $(MPI)
cuda: $(CUDA)

bin:
	mkdir -p bin

bin/sw_%: src/sw_%.c src/common.h src/block.h | bin
	$(CC) $(CFLAGS) $< -o $@
bin/sw_mpi: src/sw_mpi.c src/common.h src/block.h | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/sw_hybrid: src/sw_mpi.c src/common.h src/block.h | bin
	$(MPICC) $(CFLAGS) -DHYBRID $< -o $@
bin/sw_hybrid_pipe: src/sw_hybrid_pipe.c src/common.h src/block.h | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/pingpong: src/pingpong.c src/common.h | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/sw_cuda_%: src/sw_cuda_%.cu src/cuda_common.h src/common.h | bin
	$(NVCC) $(NVFLAGS) $< -o $@

test: all
	bash scripts/test.sh

clean:
	rm -rf bin
