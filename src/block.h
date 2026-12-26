/* block.h - the two building blocks of all blocked CPU versions.
 *
 *   compute_block()   one rectangle, computed sequentially
 *   compute_tiled()   one rectangle, computed by an OpenMP wavefront of tiles
 *
 * Both have the same interface. A rectangle of h rows and w columns only needs
 * its border to be computed, and only leaves its border behind:
 *
 *            corner | row[0 .. w-1]        in : last row of the block above
 *            -------+--------------
 *            col[0] |                      in : last column of the block to the left
 *             ...   |   h x w cells
 *            col[h-1]                      out: row[] = own last row
 *                                               col[] = own last column
 *
 * (i0, j0) is the global 1-based position of the first cell.
 */
#ifndef BLOCK_H
#define BLOCK_H

#include "common.h"

static inline void compute_block(const char *a, const char *b, int h, int w,
                          int *row, int *col, int corner, int i0, int j0,
                          const Params *p, Best *best, uint32_t *sum) {
    const Params q = *p;             /* local copy: lets the compiler use registers */
    uint32_t s = 0;
    for (int i = 0; i < h; i++) {
        int diag = corner;           /* H[i-1][-1]                                 */
        int left = col[i];           /* H[i][-1]                                   */
        corner = left;               /* ... which is the diagonal of the next row  */
        int rbest = -1, rj = 0;      /* best of this row, first j wins             */
        for (int j = 0; j < w; j++) {
            int up = row[j];         /* still the value of row i-1                 */
            int v = cell(diag, up, left, a[i], b[j], &q);
            diag = up;
            left = v;
            row[j] = v;              /* now the value of row i                     */
            s += (uint32_t)v;
            if (v > rbest) { rbest = v; rj = j; }
        }
        col[i] = left;               /* last column (unchanged input if w == 0)    */
        if (rbest >= 0) best_update(best, rbest, i0 + i, j0 + rj);
    }
    *sum += s;
}

/* Wavefront over T x T tiles. Tile (ti,tj) needs the tiles above, to the left and
 * above-left, so all tiles with the same ti + tj can run in parallel.
 *
 * row[] and col[] are shared: tile column tj owns its piece of row[], tile row ti
 * owns its piece of col[]. The corner value cannot be taken from them (the
 * neighbours have already overwritten it), so it is kept in corners[]: tiles
 * (ti,tj) and (ti+1,tj+1) have the same tj - ti and therefore use the same slot. */
static inline void compute_tiled(const char *a, const char *b, int h, int w,
                          int *row, int *col, int corner, int i0, int j0,
                          const Params *p, Best *best, uint32_t *sum, int T) {
    if (h == 0 || w == 0) return;
    int NT = (h + T - 1) / T, MT = (w + T - 1) / T;       /* tile rows, tile columns */
    int *corners = (int *)xcalloc((size_t)NT + MT, sizeof(int));
    int *slot = corners + NT - 1;                         /* slot[tj - ti]           */
    slot[0] = corner;
    for (int tj = 1; tj < MT; tj++) slot[tj]  = row[tj*T - 1];
    for (int ti = 1; ti < NT; ti++) slot[-ti] = col[ti*T - 1];

    #pragma omp parallel
    {
        Best mine = BEST_NONE;
        uint32_t mysum = 0;
        for (int d = 0; d <= NT + MT - 2; d++) {
            int lo = imax(0, d - MT + 1), hi = imin(NT - 1, d);
            #pragma omp for schedule(dynamic, 1)
            for (int ti = lo; ti <= hi; ti++) {
                int tj = d - ti;
                int r = ti * T, c = tj * T;
                int th = imin(T, h - r), tw = imin(T, w - c);
                compute_block(a + r, b + c, th, tw, row + c, col + r, slot[tj - ti],
                              i0 + r, j0 + c, p, &mine, &mysum);
                slot[tj - ti] = row[c + tw - 1];          /* own bottom-right cell   */
            }   /* implicit barrier between tile-diagonals */
        }
        #pragma omp critical
        {
            best_update(best, mine.score, mine.i, mine.j);
            *sum += mysum;
        }
    }
    free(corners);
}

#endif
