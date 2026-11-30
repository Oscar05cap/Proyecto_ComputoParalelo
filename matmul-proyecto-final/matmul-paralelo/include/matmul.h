/*
 * matmul.h — Interfaz común de todas las versiones de la multiplicación de matrices.
 *
 * Convención (igual que SGEMM de BLAS/cuBLAS, con alpha = 1 y beta = 0):
 *     C[M x N] = A[M x K] * B[K x N]
 * Todas las matrices son de precisión simple (float, FP32, como en deep learning)
 * y se almacenan por filas (row-major):  X[i][j]  ->  X[i * ld + j].
 *
 * Proyecto integrador · Cómputo Paralelo 6BM1 · ESCOM-IPN · 27/1
 */
#ifndef MATMUL_H
#define MATMUL_H

#include <stddef.h>

#ifdef __cplusplus   /* para poder incluirlo desde CUDA/C++ (v3_gpu/) */
extern "C" {
#endif

/* ---------- V1: versiones secuenciales (src/matmul_seq.c) ---------- */

/* V1a. Ingenua "de libro": orden i-j-k. El ciclo interno recorre B por columnas
 * (salto de N floats), lo que destruye la localidad espacial. */
void matmul_naive(const float *A, const float *B, float *C, int M, int N, int K);

/* V1b. Ingenua con intercambio de ciclos: orden i-k-j. Mismo número de
 * operaciones, pero el ciclo interno recorre B y C por filas (contiguo). */
void matmul_ikj(const float *A, const float *B, float *C, int M, int N, int K);

/* V1c. Por bloques (tiling) para caché: divide i, k, j en bloques de tamaño bs
 * para que los trozos de A, B y C que se usan juntos quepan en L1/L2. */
void matmul_blocked(const float *A, const float *B, float *C, int M, int N, int K, int bs);

/* Núcleos compartidos por V1 y V2 (src/matmul_seq.c). Calculan las filas
 * i0..i1-1 de C (o un bloque) y los usan tanto las funciones secuenciales como
 * las de OpenMP, que solo reparten los rangos entre hilos. */
void naive_rows(const float *A, const float *B, float *C, int N, int K, int i0, int i1);
void ikj_rows(const float *A, const float *B, float *C, int N, int K, int i0, int i1);
void block_kernel(const float *A, const float *B, float *C, int N, int K,
                  int i0, int i1, int k0, int k1, int j0, int j1);

/* ---------- V2: memoria compartida con OpenMP (src/matmul_omp.c) ---------- */

/* V2a. Ingenua i-j-k con las filas de C repartidas entre hilos. */
void matmul_omp_naive(const float *A, const float *B, float *C, int M, int N, int K);

/* V2b. i-k-j con las filas de C repartidas entre hilos. */
void matmul_omp_ikj(const float *A, const float *B, float *C, int M, int N, int K);

/* V2c. Por bloques: cada hilo es dueño de bloques (ii, jj) de C completos. */
void matmul_omp_blocked(const float *A, const float *B, float *C, int M, int N, int K, int bs);

/* ---------- Utilidades (src/utils.c) ---------- */

float *mat_alloc(size_t rows, size_t cols);            /* alineada a 64 B, puesta a 0 */
void   mat_free(float *X);
void   mat_fill_random(float *X, size_t rows, size_t cols, unsigned seed); /* U(-1, 1) */
void   mat_zero(float *X, size_t rows, size_t cols);
/* Variantes paralelas para --init par (src/utils.c). La fila r se llena con un
 * generador sembrado con (seed, r): el resultado no depende del número de hilos. */
float *mat_alloc_uninit(size_t rows, size_t cols);      /* alineada a 64 B, SIN poner a 0 */
void   mat_fill_random_rows(float *X, size_t rows, size_t cols, unsigned seed, int threads);
void   mat_zero_par(float *X, size_t rows, size_t cols, int threads);
/* Referencia de alta precisión: acumula en double. */
void   matmul_reference(const float *A, const float *B, float *C, int M, int N, int K);
/* Error relativo por norma: max|C - R| / max|R|. Se acepta si < 1e-4 (FP32). */
double mat_max_rel_error(const float *C, const float *R, size_t rows, size_t cols);
double wall_time(void);                                 /* segundos, reloj monotónico */

#ifdef __cplusplus
}
#endif

#endif /* MATMUL_H */
