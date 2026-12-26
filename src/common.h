/* common.h - everything that ALL versions share (C, MPI and CUDA):
 *   - the sequence generator given in the assignment (unchanged)
 *   - personal parameters derived from the ID
 *   - the "best cell" type and its tie-break rule
 *   - argument parsing and the one-line output
 */
#ifndef COMMON_H
#define COMMON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* The same functions must also compile as GPU code under nvcc. */
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

/* ---------- sequence generator (Section 2.1, must not be changed) ---------- */
HD static inline uint32_t fmix32(uint32_t x) { /* MurmurHash3 finalizer */
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
/* k-th character (k = 1, 2, ...) of the sequence with stream id sid */
HD static inline char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

/* ---------- personal parameters (Section 3) ---------- */
typedef struct {
    int match, mismatch, gap;
    uint32_t sidA, sidB;        /* stream ids of the two sequences */
} Params;

static inline Params params_from_id(uint32_t k) {
    static const int MATCH[8]    = { 2,  3,  2,  3,  2,  3,  2,  3};
    static const int MISMATCH[8] = {-3, -3, -2, -4, -4, -3, -3, -4};
    static const int GAP[8]      = {-4, -5, -4, -5, -3, -6, -5, -6};
    uint32_t seed = 1000u * k + 17u;
    Params p;
    p.match = MATCH[k % 8]; p.mismatch = MISMATCH[k % 8]; p.gap = GAP[k % 8];
    p.sidA = 2u * seed;     p.sidB = 2u * seed + 1u;
    return p;
}

/* ---------- one cell of the recurrence (Section 2.2) ---------- */
HD static inline int cell(int diag, int up, int left, char a, char b, const Params *p) {
    int h = diag + (a == b ? p->match : p->mismatch);
    if (up   + p->gap > h) h = up   + p->gap;
    if (left + p->gap > h) h = left + p->gap;
    return h > 0 ? h : 0;
}

/* ---------- best cell and tie-break (Section 2.3) ---------- */
typedef struct { int score, i, j; } Best;

/* Start below 0, so that even an all-zero table reports its first cell (1,1). */
static const Best BEST_NONE = {-1, 0, 0};

/* Higher score wins; for equal scores the first cell in row-major order wins.
 * The result does not depend on the order in which candidates are offered. */
static inline void best_update(Best *b, int score, int i, int j) {
    if (score > b->score ||
        (score == b->score && (i < b->i || (i == b->i && j < b->j)))) {
        b->score = score; b->i = i; b->j = j;
    }
}

/* ---------- small helpers ---------- */
HD static inline int imin(int a, int b) { return a < b ? a : b; }
HD static inline int imax(int a, int b) { return a > b ? a : b; }

/* Zero-initialised array; never asks for 0 bytes. */
static inline void *xcalloc(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
    return p;
}

/* Characters first .. first+n-1 of stream sid, stored from index 0. */
static inline char *make_seq(uint32_t sid, int first, int n) {
    char *s = (char *)xcalloc((size_t)n, 1);
    for (int k = 0; k < n; k++) s[k] = seq_char(sid, (uint32_t)(first + k));
    return s;
}

/* Every program is called as:  prog N M ID [option1] [option2] */
static inline int int_arg(int argc, char **argv, int pos, int fallback) {
    return argc > pos ? atoi(argv[pos]) : fallback;
}
static inline void parse_args(int argc, char **argv, int *N, int *M, uint32_t *id) {
    if (argc < 4 || atoi(argv[1]) < 1 || atoi(argv[2]) < 1) {
        fprintf(stderr, "usage: %s N M ID [options]   (N, M >= 1)\n", argv[0]);
        exit(1);
    }
    *N = atoi(argv[1]); *M = atoi(argv[2]);
    *id = (uint32_t)strtoul(argv[3], NULL, 10);
}

static inline void print_result(Best b, uint32_t checksum, double seconds) {
    printf("best=%d i=%d j=%d checksum=%u time=%.6f\n", b.score, b.i, b.j, checksum, seconds);
}

#endif
