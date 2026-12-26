/* sw_cuda_naive.cu - Part C.1: one kernel launch per anti-diagonal, one thread per
 * cell, three diagonals in global memory. Usage: sw_cuda_naive N M ID
 * Same storage scheme as sw_omp_diag.c: diagonals are indexed by the row i. */
#include "cuda_common.h"

__global__ void diag_kernel(const char *A, const char *B, int *cur, const int *d1, const int *d2,
                            int d, int lo, int len, Params p, int *rbest, int *rj, uint32_t *rsum) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;                       /* last block may be partly empty */
    int i = lo + t, j = d - i;                  /* 1-based cell                   */
    int h = cell(d2[i-1], d1[i-1], d1[i], A[i-1], B[j-1], &p);
    cur[i] = h;
    rsum[i-1] += (uint32_t)h;                   /* row i belongs to this thread   */
    if (h > rbest[i-1]) { rbest[i-1] = h; rj[i-1] = j - 1; }
}

int main(int argc, char **argv) {
    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
    int *buf[3];
    for (int k = 0; k < 3; k++) buf[k] = gpu_ints((size_t)N + 1, 0);
    Gpu g = gpu_begin(N, M, id);

    for (int d = 2; d <= N + M; d++) {
        int lo = imax(1, d - M), hi = imin(N, d - 1), len = hi - lo + 1;
        diag_kernel<<<blocks_for(len), GROUP>>>(g.A, g.B, buf[d % 3], buf[(d-1) % 3], buf[(d-2) % 3],
                                                d, lo, len, g.p, g.rbest, g.rj, g.rsum);
    }
    gpu_end(&g);
    return 0;
}
