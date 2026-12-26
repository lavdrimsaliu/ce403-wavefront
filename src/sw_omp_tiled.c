/* sw_omp_tiled.c - Part A.3: OpenMP wavefront over T x T tiles.
 * Usage: OMP_NUM_THREADS=t sw_omp_tiled N M ID [T]
 * The whole table is one rectangle with a zero border; see block.h. */
#include <omp.h>
#include "block.h"

int main(int argc, char **argv) {
    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
    int T = imax(1, int_arg(argc, argv, 4, 512));
    Params p = params_from_id(id);
    char *A = make_seq(p.sidA, 1, N);
    char *B = make_seq(p.sidB, 1, M);
    int *row = xcalloc((size_t)M, sizeof(int));     /* H[0][j] = 0 */
    int *col = xcalloc((size_t)N, sizeof(int));     /* H[i][0] = 0 */
    Best best = BEST_NONE;
    uint32_t sum = 0;

    double t0 = omp_get_wtime();
    compute_tiled(A, B, N, M, row, col, 0, 1, 1, &p, &best, &sum, T);
    double t1 = omp_get_wtime();

    print_result(best, sum, t1 - t0);
    free(A); free(B); free(row); free(col);
    return 0;
}
