/* matmul_seq.c — V1: versiones secuenciales (línea base).
 *
 * Las tres funciones hacen exactamente 2*M*N*K operaciones de punto flotante;
 * solo cambia el ORDEN en que se recorre la memoria.
 */
#include "matmul.h"

#define MIN(a, b) ((a) < (b) ? (a) : (b))

/* Los núcleos (*_rows y block_kernel, declarados en matmul.h) NO son static: la V2 los
 * reutiliza tal cual y OpenMP solo reparte las filas o bloques entre hilos.
 * Así V1 y V2 ejecutan exactamente el mismo código máquina por elemento y,
 * además, los calificadores `restrict` de los parámetros siguen visibles para
 * el compilador (dentro de una región `omp parallel` gcc los pierde y versiona
 * el ciclo con una comprobación de aliasing; medimos ~20 % más lento). */

/* Filas i0..i1-1 de C con el orden i-j-k. */
void naive_rows(const float *restrict A, const float *restrict B, float *restrict C,
                int N, int K, int i0, int i1)
{
    for (int i = i0; i < i1; ++i)
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = sum;
        }
}

/* Filas i0..i1-1 de C con el orden i-k-j. */
void ikj_rows(const float *restrict A, const float *restrict B, float *restrict C,
              int N, int K, int i0, int i1)
{
    for (int i = i0; i < i1; ++i) {
        float *restrict c = &C[(size_t)i * N];
        for (int j = 0; j < N; ++j) c[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float a = A[(size_t)i * K + k];
            const float *restrict b = &B[(size_t)k * N];
            for (int j = 0; j < N; ++j)
                c[j] += a * b[j];
        }
    }
}

/* V1a — Ingenua i-j-k (la del libro).
 * Para cada C[i][j] se recorre una fila de A (contigua) y una COLUMNA de B
 * (salto de N floats = N*4 bytes). Con N >= 512 cada acceso a B cae en una
 * línea de caché distinta: ~1 fallo de caché por multiplicación-suma. */
void matmul_naive(const float *restrict A, const float *restrict B, float *restrict C,
                  int M, int N, int K)
{
    naive_rows(A, B, C, N, K, 0, M);
}

/* V1b — Intercambio de ciclos i-k-j.
 * a = A[i][k] queda fijo en un registro y el ciclo interno hace
 * C[i][:] += a * B[k][:], recorriendo B y C de forma contigua.
 * El compilador puede vectorizar el ciclo interno (AVX2/AVX-512). */
void matmul_ikj(const float *restrict A, const float *restrict B, float *restrict C,
                int M, int N, int K)
{
    ikj_rows(A, B, C, N, K, 0, M);
}

/* Micro-núcleo de un bloque: C[i0:i1, j0:j1] += A[i0:i1, k0:k1] * B[k0:k1, j0:j1] */
void block_kernel(const float *restrict A, const float *restrict B, float *restrict C,
                  int N, int K, int i0, int i1, int k0, int k1, int j0, int j1)
{
    for (int i = i0; i < i1; ++i) {
        float *restrict c = &C[(size_t)i * N];
        for (int k = k0; k < k1; ++k) {
            const float a = A[(size_t)i * K + k];
            const float *restrict b = &B[(size_t)k * N];
            for (int j = j0; j < j1; ++j)
                c[j] += a * b[j];
        }
    }
}

/* V1c — Por bloques (tiling).
 * Con bloques de bs x bs, el trozo de B (bs*bs*4 bytes) se reutiliza bs veces
 * mientras sigue en caché, en lugar de traerse de memoria en cada fila i.
 * Ejemplo: bs = 64 -> bloque de B = 16 KiB, cabe en L1d (32-48 KiB).
 *
 * Orden ii-jj-kk: se fija un bloque de SALIDA C[ii, jj] (se queda en caché) y
 * se le acumulan los productos A[ii, kk] * B[kk, jj] para todos los kk.
 * Es el mismo orden que usa la V2c, de modo que la V2c con 1 hilo hace
 * exactamente las mismas operaciones, en el mismo orden, que esta función
 * (resultados idénticos bit a bit y speedup comparable "manzanas con manzanas"). */
void matmul_blocked(const float *restrict A, const float *restrict B, float *restrict C,
                    int M, int N, int K, int bs)
{
    for (int ii = 0; ii < M; ii += bs)
        for (int jj = 0; jj < N; jj += bs) {
            const int i1 = MIN(ii + bs, M), j1 = MIN(jj + bs, N);
            for (int i = ii; i < i1; ++i)
                for (int j = jj; j < j1; ++j)
                    C[(size_t)i * N + j] = 0.0f;
            for (int kk = 0; kk < K; kk += bs)
                block_kernel(A, B, C, N, K, ii, i1, kk, MIN(kk + bs, K), jj, j1);
        }
}
