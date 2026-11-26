/* utils.c — reserva de memoria, inicialización, referencia y cronómetro. */
#define _POSIX_C_SOURCE 200809L
#include "matmul.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

float *mat_alloc(size_t rows, size_t cols)
{
    size_t bytes = rows * cols * sizeof(float);
    /* aligned_alloc exige que el tamaño sea múltiplo de la alineación */
    size_t padded = (bytes + 63) & ~(size_t)63;
    float *X = aligned_alloc(64, padded ? padded : 64);
    if (!X) {
        fprintf(stderr, "mat_alloc: sin memoria para %zu x %zu\n", rows, cols);
        exit(EXIT_FAILURE);
    }
    memset(X, 0, padded);
    return X;
}

void mat_free(float *X) { free(X); }

/* Generador xorshift32: rápido, determinista y reproducible entre máquinas. */
static unsigned xorshift32(unsigned *s)
{
    unsigned x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *s = x;
}

void mat_fill_random(float *X, size_t rows, size_t cols, unsigned seed)
{
    unsigned s = seed ? seed : 1u;
    for (size_t i = 0; i < rows * cols; ++i)
        X[i] = (float)((xorshift32(&s) / 4294967295.0) * 2.0 - 1.0);
}

void mat_zero(float *X, size_t rows, size_t cols)
{
    memset(X, 0, rows * cols * sizeof(float));
}

void matmul_reference(const float *A, const float *B, float *C, int M, int N, int K)
{
    double *row = malloc((size_t)N * sizeof(double));
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) row[j] = 0.0;
        for (int k = 0; k < K; ++k) {
            double a = A[(size_t)i * K + k];
            const float *b = &B[(size_t)k * N];
            for (int j = 0; j < N; ++j) row[j] += a * b[j];
        }
        for (int j = 0; j < N; ++j) C[(size_t)i * N + j] = (float)row[j];
    }
    free(row);
}

double mat_max_rel_error(const float *C, const float *R, size_t rows, size_t cols)
{
    double max_diff = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < rows * cols; ++i) {
        double d = fabs((double)C[i] - (double)R[i]);
        double r = fabs((double)R[i]);
        if (d > max_diff) max_diff = d;
        if (r > max_ref) max_ref = r;
        if (isnan(C[i])) return INFINITY;
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

double wall_time(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
