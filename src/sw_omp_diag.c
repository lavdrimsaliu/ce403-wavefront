/* sw_omp_diag.c - Part A.2: OpenMP over the cells of one anti-diagonal.
 * Usage: OMP_NUM_THREADS=t sw_omp_diag N M ID
 *
 * Cell (i,j) lies on diagonal d = i + j. Its neighbours lie on
 *     d-1:  up   = (i-1, j)   and  left = (i, j-1)
 *     d-2:  diag = (i-1, j-1)
 * so all cells of one diagonal are independent, and three diagonals are enough.
 * Every diagonal is stored in an array indexed by the ROW i:
 *     up = d1[i-1],  left = d1[i],  diag = d2[i-1].
 * The borders H[0][j] (index 0) and H[i][0] (index i = d) are never written
 * before they are read, so they still hold the 0 from calloc. */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
    Params p = params_from_id(id);
    char *A = make_seq(p.sidA, 1, N);
    char *B = make_seq(p.sidB, 1, M);

    int *buf[3];
    for (int k = 0; k < 3; k++) buf[k] = xcalloc((size_t)N + 1, sizeof(int));
    Best best = BEST_NONE;
    uint32_t sum = 0;

    double t0 = omp_get_wtime();
    #pragma omp parallel reduction(+:sum)
    {
        Best mine = BEST_NONE;                 /* private, merged once at the end */
        for (int d = 2; d <= N + M; d++) {
            int *cur = buf[d % 3], *d1 = buf[(d-1) % 3], *d2 = buf[(d-2) % 3];
            int lo = imax(1, d - M), hi = imin(N, d - 1);

            #pragma omp for schedule(static)
            for (int i = lo; i <= hi; i++) {
                int j = d - i;
                int h = cell(d2[i-1], d1[i-1], d1[i], A[i-1], B[j-1], &p);
                cur[i] = h;
                sum += (uint32_t)h;
                if (h >= mine.score) best_update(&mine, h, i, j);
            }   /* implicit barrier: diagonal d is complete before d+1 starts */
        }
        #pragma omp critical
        best_update(&best, mine.score, mine.i, mine.j);
    }
    double t1 = omp_get_wtime();

    print_result(best, sum, t1 - t0);
    free(A); free(B);
    for (int k = 0; k < 3; k++) free(buf[k]);
    return 0;
}
