/* cuda_common.h - parts shared by the three CUDA versions:
 * sequence generation on the GPU, and best / i / j / checksum on the GPU.
 *
 * Reduction idea: every row i has its own accumulator
 *     rbest[i], rj[i]  best value of row i and the first column where it occurs
 *     rsum[i]          sum of row i (mod 2^32)
 * At any moment at most one thread works on row i, so no atomics are needed while
 * the table is computed, and because the columns of a row are visited from left to
 * right, a strict ">" keeps the smallest j. Only the final reduction over the N
 * rows uses atomics (N of them instead of N*M). */
#ifndef CUDA_COMMON_H
#define CUDA_COMMON_H

#include <cuda_runtime.h>
#include "common.h"

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

#define GROUP 256                       /* threads per block of the simple kernels */
static inline int blocks_for(int n) { return (n + GROUP - 1) / GROUP; }

/* s[k] = character k+1 of stream sid */
__global__ void gen_kernel(char *s, uint32_t sid, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) s[k] = seq_char(sid, (uint32_t)k + 1);
}

/* step 1: maximum over the rows, and the checksum */
__global__ void reduce_kernel(const int *rbest, const uint32_t *rsum, int N, int *top, uint32_t *sum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    atomicMax(top, rbest[i]);
    atomicAdd(sum, rsum[i]);
}
/* step 2: the smallest row that contains the maximum */
__global__ void first_row_kernel(const int *rbest, int N, const int *top, int *first) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && rbest[i] == *top) atomicMin(first, i);
}

typedef struct {
    int N, M;
    Params p;
    char *A, *B;                        /* sequences, on the GPU            */
    int *rbest, *rj; uint32_t *rsum;    /* one accumulator per row          */
    int *result;                        /* {top, first row, checksum}       */
    cudaEvent_t start, stop;
} Gpu;

static int *gpu_ints(size_t n, int byte) {     /* device array filled with one byte value */
    int *d;
    CHECK(cudaMalloc(&d, n * sizeof(int)));
    CHECK(cudaMemset(d, byte, n * sizeof(int)));
    return d;
}

static Gpu gpu_begin(int N, int M, uint32_t id) {
    Gpu g;
    g.N = N; g.M = M; g.p = params_from_id(id);
    CHECK(cudaMalloc(&g.A, N));
    CHECK(cudaMalloc(&g.B, M));
    gen_kernel<<<blocks_for(N), GROUP>>>(g.A, g.p.sidA, N);
    gen_kernel<<<blocks_for(M), GROUP>>>(g.B, g.p.sidB, M);
    g.rbest = gpu_ints(N, 0xFF);        /* 0xFFFFFFFF = -1 */
    g.rj    = gpu_ints(N, 0);
    g.rsum  = (uint32_t *)gpu_ints(N, 0);
    g.result = gpu_ints(3, 0);
    CHECK(cudaEventCreate(&g.start));
    CHECK(cudaEventCreate(&g.stop));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(g.start));
    return g;
}

/* final reduction on the GPU; only 4 integers are copied to the host */
static void gpu_end(Gpu *g) {
    int init[3] = {-1, g->N, 0}, r[3], j;
    CHECK(cudaMemcpy(g->result, init, sizeof init, cudaMemcpyHostToDevice));
    reduce_kernel<<<blocks_for(g->N), GROUP>>>(g->rbest, g->rsum, g->N, g->result, (uint32_t *)g->result + 2);
    first_row_kernel<<<blocks_for(g->N), GROUP>>>(g->rbest, g->N, g->result, g->result + 1);
    CHECK(cudaEventRecord(g->stop));
    CHECK(cudaEventSynchronize(g->stop));
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(r, g->result, sizeof r, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&j, g->rj + r[1], sizeof j, cudaMemcpyDeviceToHost));

    float ms;
    CHECK(cudaEventElapsedTime(&ms, g->start, g->stop));
    Best b = {r[0], r[1] + 1, j + 1};
    print_result(b, (uint32_t)r[2], ms / 1000.0);

    size_t free_b, total_b;
    CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (getenv("SW_MEM"))
        fprintf(stderr, "gpu_memory_used_MB=%.1f\n", (total_b - free_b) / 1048576.0);
}

#endif
