/* sw_mpi.c - Part B.2/B.3 (pure MPI) and Part D2 (MPI + OpenMP).
 * Usage: mpirun -np P sw_mpi    N M ID [Bh]        one core per rank
 *        mpirun -np P sw_hybrid N M ID [Bh] [T]    OMP_NUM_THREADS cores per rank
 *
 * Rank r owns the columns j0 .. j0+w-1 (about M/P of them). The rows are cut into
 * blocks of height Bh. For every block a rank
 *     1. receives the column to the left of its block from rank r-1,
 *     2. computes the block,
 *     3. sends the last column of its block to rank r+1.
 * Message = Bh+1 ints: msg[0] is the corner H[i0-1][j0-1], msg[1..h] the column.
 *
 * sw_hybrid is the same file compiled with -DHYBRID: only step 2 changes, the
 * block is then computed by the OpenMP tile wavefront of Part A. */
#include <mpi.h>
#include "block.h"

int main(int argc, char **argv) {
    int provided, rank, P;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided); /* only the main thread calls MPI */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
#ifdef HYBRID
    int Bh = imax(1, int_arg(argc, argv, 4, 4096));
    int T  = imax(1, int_arg(argc, argv, 5, 256));
#else
    int Bh = imax(1, int_arg(argc, argv, 4, 128));
#endif
    Params p = params_from_id(id);

    /* columns c0+1 .. c1 belong to this rank; works for any M, even M < P */
    int c0 = (int)((int64_t)M * rank / P), c1 = (int)((int64_t)M * (rank + 1) / P);
    int w = c1 - c0, j0 = c0 + 1;
    char *A = make_seq(p.sidA, 1, N);
    char *B = make_seq(p.sidB, j0, w);              /* only the part of B we need */
    int *row = xcalloc((size_t)w, sizeof(int));     /* H[0][j] = 0                */
    int *msg = xcalloc((size_t)Bh + 1, sizeof(int));
    Best best = BEST_NONE;
    uint32_t sum = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int r = 0; r < N; r += Bh) {
        int h = imin(Bh, N - r);
        if (rank > 0)
            MPI_Recv(msg, h + 1, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        else
            for (int k = 0; k <= h; k++) msg[k] = 0;             /* H[i][0] = 0 */

        int corner = msg[0];
        int next_corner = w > 0 ? row[w-1] : corner;  /* save before row[] is overwritten */
#ifdef HYBRID
        compute_tiled(A + r, B, h, w, row, msg + 1, corner, r + 1, j0, &p, &best, &sum, T);
#else
        compute_block(A + r, B, h, w, row, msg + 1, corner, r + 1, j0, &p, &best, &sum);
#endif
        msg[0] = next_corner;
        if (rank < P - 1)
            MPI_Send(msg, h + 1, MPI_INT, rank + 1, 0, MPI_COMM_WORLD);
    }

    /* ---- global result ----
     * checksum: unsigned addition modulo 2^32 is associative -> MPI_SUM.
     * best: MPI_MAXLOC returns the lowest RANK for ties, but a higher rank can
     * hold a cell with a smaller row. Two steps are needed:
     *   1. the maximum score, known to everybody;
     *   2. among the ranks that have it, the smallest row-major index
     *      (i-1)*M + (j-1), whose order is exactly the tie-break rule. */
    uint32_t total = 0;
    int top = 0;
    MPI_Reduce(&sum, &total, 1, MPI_UINT32_T, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Allreduce(&best.score, &top, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    int64_t pos = best.score == top ? (int64_t)(best.i - 1) * M + (best.j - 1) : INT64_MAX;
    int64_t first = 0;
    MPI_Reduce(&pos, &first, 1, MPI_INT64_T, MPI_MIN, 0, MPI_COMM_WORLD);
    double mine = MPI_Wtime() - t0, elapsed = 0;
    MPI_Reduce(&mine, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        Best g = {top, (int)(first / M) + 1, (int)(first % M) + 1};
        print_result(g, total, elapsed);
    }
    free(A); free(B); free(row); free(msg);
    MPI_Finalize();
    return 0;
}
