/* pingpong.c - Part B.1: time T(n) to send n bytes between two ranks.
 * Usage: mpirun -np 2 pingpong
 * Prints "n=<bytes> run=<k> time=<one-way seconds>", 5 runs per size. */
#include <mpi.h>
#include "common.h"

#define RUNS 5
#define MAXN (16 << 20)

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) {
        if (rank == 0) fprintf(stderr, "pingpong needs exactly 2 ranks\n");
        MPI_Finalize();
        return 1;
    }
    char *buf = xcalloc(MAXN, 1);
    for (int n = 1; n <= MAXN; n *= 2) {
        /* many round trips for small messages, so that the clock resolution
         * does not matter; few for large ones */
        int reps = n <= 4096 ? 5000 : n <= 262144 ? 500 : 30;
        for (int run = 0; run <= RUNS; run++) {          /* run 0 is the warm-up */
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            for (int r = 0; r < reps; r++) {
                if (rank == 0) {
                    MPI_Send(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                    MPI_Recv(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                } else {
                    MPI_Recv(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Send(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
                }
            }
            double one_way = (MPI_Wtime() - t0) / (2.0 * reps);
            if (rank == 0 && run > 0) printf("n=%d run=%d time=%.9f\n", n, run, one_way);
        }
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
