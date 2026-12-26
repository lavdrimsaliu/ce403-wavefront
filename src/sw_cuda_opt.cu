/* sw_cuda_opt.cu - Part C.3: optimized tiled kernel.
 * Usage: sw_cuda_opt N M ID [T] [W]     tile = T rows (threads) x W columns
 *
 * Three changes compared with sw_cuda_tiled.cu:
 *  1. Registers instead of shared memory. A thread walks along its own row, so
 *     "left" is its previous result and "diag" is its previous "up". Only "up"
 *     comes from another thread. One shared array line[W] replaces the three
 *     diagonals: line[c] is the newest value of column c (the row[] buffer of
 *     compute_block). In one step all threads touch different columns.
 *  2. Coalesced borders. The top border and the characters of B are copied to
 *     shared memory by all threads together before the loop, and the bottom border
 *     is copied back together after it. Inside the loop there is no global access
 *     on the critical path.
 *  3. Wide tiles. A tile needs T+W-1 steps for W useful steps per thread, so the
 *     efficiency is W/(T+W-1): 50 % for square tiles, 80 % for W = 4T. */
#include "cuda_common.h"

__global__ void wide_kernel(const char *A, const char *B, int N, int M, int T, int W, int td, int ti_lo,
                            int *row, int *col, int *slot, Params p,
                            int *rbest, int *rj, uint32_t *rsum) {
    extern __shared__ int sh[];                       /* W ints + W chars          */
    int  *line = sh;
    char *b    = (char *)(sh + W);
    int ti = ti_lo + blockIdx.x, tj = td - ti;
    int i0 = ti * T, j0 = tj * W;
    int h = imin(T, N - i0), w = imin(W, M - j0);
    int r = threadIdx.x;

    for (int c = r; c < w; c += T) { line[c] = row[j0 + c]; b[c] = B[j0 + c]; }
    int left = 0, diag = 0, best = -1, bestc = 0;
    uint32_t sum = 0;
    char a = 0;
    if (r < h) {
        a = A[i0 + r];
        left = col[i0 + r];
        diag = r == 0 ? slot[tj - ti] : col[i0 + r - 1];
    }
    __syncthreads();

    for (int s = 0; s < h + w - 1; s++) {
        int c = s - r;
        if (r < h && c >= 0 && c < w) {
            int up = line[c];
            int v = cell(diag, up, left, a, b[c], &p);
            line[c] = v;
            diag = up;
            left = v;
            sum += (uint32_t)v;
            if (v > best) { best = v; bestc = c; }
        }
        __syncthreads();
    }

    for (int c = r; c < w; c += T) row[j0 + c] = line[c];
    if (r < h) {
        int i = i0 + r;
        col[i] = left;
        if (r == h - 1) slot[tj - ti] = left;
        rsum[i] += sum;
        if (best > rbest[i]) { rbest[i] = best; rj[i] = j0 + bestc; }
    }
}

int main(int argc, char **argv) {
    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
    int T = imin(1024, imax(1, int_arg(argc, argv, 4, 256)));
    int W = imin(4096, imax(1, int_arg(argc, argv, 5, 1024)));
    int NT = (N + T - 1) / T, MT = (M + W - 1) / W;
    int *row = gpu_ints(M, 0), *col = gpu_ints(N, 0), *corners = gpu_ints((size_t)NT + MT, 0);
    Gpu g = gpu_begin(N, M, id);

    size_t shared = (size_t)W * (sizeof(int) + 1);
    for (int td = 0; td <= NT + MT - 2; td++) {
        int lo = imax(0, td - MT + 1), hi = imin(NT - 1, td);
        wide_kernel<<<hi - lo + 1, T, shared>>>(g.A, g.B, N, M, T, W, td, lo,
                                                row, col, corners + NT - 1, g.p, g.rbest, g.rj, g.rsum);
    }
    gpu_end(&g);
    return 0;
}
