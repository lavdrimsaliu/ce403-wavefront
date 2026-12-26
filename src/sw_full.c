/* sw_full.c - reference for TESTING ONLY: stores the complete table, exactly as
 * the recurrence is written in the assignment. Usage: sw_full N M ID [print] */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
    if ((double)N * M > 1e8) { fprintf(stderr, "sw_full: table too large\n"); return 1; }
    Params p = params_from_id(id);

    size_t W = (size_t)M + 1;
    int *H = xcalloc(((size_t)N + 1) * W, sizeof(int));
    double t0 = omp_get_wtime();
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= M; j++)
            H[i*W + j] = cell(H[(i-1)*W + j-1], H[(i-1)*W + j], H[i*W + j-1],
                              seq_char(p.sidA, i), seq_char(p.sidB, j), &p);

    Best best = BEST_NONE;
    uint32_t sum = 0;
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= M; j++) {
            best_update(&best, H[i*W + j], i, j);
            sum += (uint32_t)H[i*W + j];
        }
    double t1 = omp_get_wtime();

    if (int_arg(argc, argv, 4, 0))
        for (int i = 1; i <= N; i++) {
            for (int j = 1; j <= M; j++) fprintf(stderr, "%3d", H[i*W + j]);
            fprintf(stderr, "\n");
        }
    print_result(best, sum, t1 - t0);
    free(H);
    return 0;
}
