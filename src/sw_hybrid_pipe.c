/* sw_hybrid_pipe.c - Part D2, improved: MPI + OpenMP without barriers.
 * Usage: OMP_NUM_THREADS=t mpirun -np P sw_hybrid_pipe N M ID [T] [W]
 * Tiles have T rows and W columns: wide tiles keep the inner loop long, low tiles
 * keep the messages and the pipeline delay between ranks small.
 *
 * sw_hybrid synchronises ALL threads after every tile-diagonal, so every diagonal
 * lasts as long as its slowest tile. Here a thread takes a whole tile row and only
 * waits for what it really needs:
 *     1. receive the left border of the tile row from rank r-1,
 *     2. compute its tiles from left to right; before tile tj, wait until the
 *        tile row above has finished tile tj (counter done[]),
 *     3. send the right border to rank r+1.
 * Tile rows are taken in increasing order from a shared counter, so the row above
 * has always been started already: the lowest unfinished row can always continue
 * and there is no deadlock. The tag of a message is its tile row. */
#include <mpi.h>
#include <omp.h>
#include <sched.h>
#include "block.h"

int main(int argc, char **argv) {
    int provided, rank, P;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);   /* every thread calls MPI */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (provided < MPI_THREAD_MULTIPLE) {
        fprintf(stderr, "MPI_THREAD_MULTIPLE is not available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int N, M; uint32_t id;
    parse_args(argc, argv, &N, &M, &id);
    int T = imax(1, int_arg(argc, argv, 4, 64));
    int W = imax(1, int_arg(argc, argv, 5, 1024));
    Params p = params_from_id(id);

    int c0 = (int)((int64_t)M * rank / P), c1 = (int)((int64_t)M * (rank + 1) / P);
    int w = c1 - c0, j0 = c0 + 1;
    char *A = make_seq(p.sidA, 1, N);
    char *B = make_seq(p.sidB, j0, w);
    int *row = xcalloc((size_t)w, sizeof(int));         /* shared, as in block.h   */
    int NT = (N + T - 1) / T, MT = (w + W - 1) / W;     /* tile rows, tile columns */
    int *done = xcalloc((size_t)NT, sizeof(int));       /* finished tiles per row  */
    int next_row = 0;
    Best best = BEST_NONE;
    uint32_t sum = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    #pragma omp parallel
    {
        Best mine = BEST_NONE;
        uint32_t mysum = 0;
        int *msg = xcalloc((size_t)T + 1, sizeof(int)); /* private: corner + column */
        for (;;) {
            int ti;
            #pragma omp atomic capture
            ti = next_row++;
            if (ti >= NT) break;
            int r = ti * T, h = imin(T, N - r);

            if (rank > 0)
                MPI_Recv(msg, h + 1, MPI_INT, rank - 1, ti, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            else
                for (int k = 0; k <= h; k++) msg[k] = 0;
            int corner = msg[0];

            for (int tj = 0; tj < MT; tj++) {
                if (ti > 0)                              /* acquire: also see its row[] */
                    while (__atomic_load_n(&done[ti-1], __ATOMIC_ACQUIRE) <= tj) sched_yield();
                int c = tj * W, tw = imin(W, w - c);
                int next_corner = row[c + tw - 1];       /* row above, before overwriting */
                compute_block(A + r, B + c, h, tw, row + c, msg + 1, corner,
                              r + 1, j0 + c, &p, &mine, &mysum);
                corner = next_corner;
                __atomic_store_n(&done[ti], tj + 1, __ATOMIC_RELEASE);
            }
            msg[0] = corner;                             /* H[r][last column], row above */
            if (rank < P - 1)
                MPI_Send(msg, h + 1, MPI_INT, rank + 1, ti, MPI_COMM_WORLD);
        }
        #pragma omp critical
        {
            best_update(&best, mine.score, mine.i, mine.j);
            sum += mysum;
        }
        free(msg);
    }

    /* global result: same two-step reduction as in sw_mpi.c */
    uint32_t total = 0;
    int top = 0;
    MPI_Reduce(&sum, &total, 1, MPI_UINT32_T, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Allreduce(&best.score, &top, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    int64_t pos = best.score == top ? (int64_t)(best.i - 1) * M + (best.j - 1) : INT64_MAX;
    int64_t first = 0;
    MPI_Reduce(&pos, &first, 1, MPI_INT64_T, MPI_MIN, 0, MPI_COMM_WORLD);
    double mine_t = MPI_Wtime() - t0, elapsed = 0;
    MPI_Reduce(&mine_t, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        Best g = {top, (int)(first / M) + 1, (int)(first % M) + 1};
        print_result(g, total, elapsed);
    }
    free(A); free(B); free(row); free(done);
    MPI_Finalize();
    return 0;
}
