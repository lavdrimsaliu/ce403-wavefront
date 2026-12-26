/* sw_seq.c - Part A.1: sequential baseline.
 * Row by row, with two row buffers: O(M) memory. Usage: sw_seq N M ID */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
    Params p = params_from_id(id);
    char *A = make_seq(p.sidA, 1, N);          /* A[i-1] is character i */
    char *B = make_seq(p.sidB, 1, M);

    int *prev = xcalloc((size_t)M + 1, sizeof(int));   /* row i-1; row 0 is all zeros */
    int *cur  = xcalloc((size_t)M + 1, sizeof(int));   /* row i;   cur[0] stays 0     */
    Best best = BEST_NONE;
    uint32_t sum = 0;

    double t0 = omp_get_wtime();
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= M; j++) {
            int h = cell(prev[j-1], prev[j], cur[j-1], A[i-1], B[j-1], &p);
            cur[j] = h;
            sum += (uint32_t)h;
            /* cells are visited in row-major order, so ">" keeps the first one */
            if (h > best.score) { best.score = h; best.i = i; best.j = j; }
        }
        int *tmp = prev; prev = cur; cur = tmp;
    }
    double t1 = omp_get_wtime();

    print_result(best, sum, t1 - t0);
    free(A); free(B); free(prev); free(cur);
    return 0;
}
