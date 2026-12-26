/* sw_cuda_tiled.cu - Part C.2: one thread block per T x T tile, one launch per
 * tile-diagonal, cell anti-diagonals in shared memory.
 * Usage: sw_cuda_tiled N M ID [T]      (T <= 1024 = threads per block)
 *
 * Global memory only holds the tile borders, exactly as in block.h:
 *   row[], col[]  last row / last column computed so far
 *   slot[tj-ti]   corner value of the next tile on that diagonal
 *
 * Inside a tile, thread r owns row r. In step s it computes column c = s - r:
 *   up   = (r-1, c)    computed in step s-1  -> d1[r]
 *   left = (r,   c-1)  computed in step s-1  -> d1[r+1]
 *   diag = (r-1, c-1)  computed in step s-2  -> d2[r]
 * Shared arrays are indexed by r+1; index 0 holds the row above the tile. */
#include "cuda_common.h"

__global__ void tile_kernel(const char *A, const char *B, int N, int M, int T, int td, int ti_lo,
                            int *row, int *col, int *slot, Params p,
                            int *rbest, int *rj, uint32_t *rsum) {
    extern __shared__ int sh[];                       /* 3 * (T+1) ints            */
    int *cur = sh, *d1 = sh + (T + 1), *d2 = sh + 2 * (T + 1);
    int ti = ti_lo + blockIdx.x, tj = td - ti;
    int i0 = ti * T, j0 = tj * T;                     /* 0-based first cell        */
    int h = imin(T, N - i0), w = imin(T, M - j0);
    int r = threadIdx.x;

    /* read the left border before anybody overwrites it */
    int left0 = 0, diag0 = 0, best = -1, bestc = 0;
    uint32_t sum = 0;
    char a = 0;
    if (r < h) {
        a = A[i0 + r];
        left0 = col[i0 + r];
        diag0 = r == 0 ? slot[tj - ti] : col[i0 + r - 1];
    }
    if (r == 0) d1[0] = row[j0];
    __syncthreads();

    for (int s = 0; s < h + w - 1; s++) {
        int c = s - r;
        if (r < h && c >= 0 && c < w) {
            int up   = d1[r];
            int left = c == 0 ? left0 : d1[r + 1];
            int diag = c == 0 ? diag0 : d2[r];
            int v = cell(diag, up, left, a, B[j0 + c], &p);
            cur[r + 1] = v;
            sum += (uint32_t)v;
            if (v > best) { best = v; bestc = c; }
            if (r == h - 1) row[j0 + c] = v;          /* bottom border             */
            if (c == w - 1) col[i0 + r] = v;          /* right border              */
            if (r == h - 1 && c == w - 1) slot[tj - ti] = v;
        }
        if (r == 0 && s + 1 < w) cur[0] = row[j0 + s + 1];    /* row above, next column */
        __syncthreads();
        int *tmp = d2; d2 = d1; d1 = cur; cur = tmp;
    }

    if (r < h) {
        int i = i0 + r;
        rsum[i] += sum;
        if (best > rbest[i]) { rbest[i] = best; rj[i] = j0 + bestc; }
    }
}

int main(int argc, char **argv) {
    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
    int T = imin(1024, imax(1, int_arg(argc, argv, 4, 256)));
    int NT = (N + T - 1) / T, MT = (M + T - 1) / T;
    int *row = gpu_ints(M, 0), *col = gpu_ints(N, 0), *corners = gpu_ints((size_t)NT + MT, 0);
    Gpu g = gpu_begin(N, M, id);

    size_t shared = 3 * (size_t)(T + 1) * sizeof(int);
    for (int td = 0; td <= NT + MT - 2; td++) {
        int lo = imax(0, td - MT + 1), hi = imin(NT - 1, td);
        tile_kernel<<<hi - lo + 1, T, shared>>>(g.A, g.B, N, M, T, td, lo,
                                                row, col, corners + NT - 1, g.p, g.rbest, g.rj, g.rsum);
    }
    gpu_end(&g);
    return 0;
}
