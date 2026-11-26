/* matmul_omp.c — V2: memoria compartida con OpenMP.
 *
 * Diseño (método de Foster, ver docs/H1_avance1.md):
 *  - Particionamiento: descomposición de DOMINIO sobre la matriz de salida C.
 *    Cada elemento C[i][j] es independiente de los demás.
 *  - Comunicación: ninguna entre tareas; A y B son de solo lectura y se
 *    comparten. Cada hilo escribe solo en SUS filas/bloques de C, así que no
 *    hay condiciones de carrera ni necesidad de reducciones o candados.
 *  - Aglomeración: filas completas de C (V2a, V2b) o bloques bs x bs de C (V2c).
 *  - Mapeo: schedule(static) — el trabajo por fila/bloque es idéntico, así que
 *    un reparto estático equilibra la carga sin costo de planificación.
 */
#include "matmul.h"

#include <omp.h>

#define MIN(a, b) ((a) < (b) ? (a) : (b))

/* naive_rows, ikj_rows y block_kernel (declarados en matmul.h) son los mismos
 * núcleos de la V1. Llamarlos desde la región paralela, en lugar de copiar los
 * ciclos aquí, conserva los `restrict` y garantiza la misma aritmética que la V1. */

/* V2a — Ingenua i-j-k paralela: se reparten las filas i entre los hilos. */
void matmul_omp_naive(const float *restrict A, const float *restrict B, float *restrict C,
                      int M, int N, int K)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i)
        naive_rows(A, B, C, N, K, i, i + 1);
}

/* V2b — i-k-j paralela: cada hilo calcula filas completas de C. */
void matmul_omp_ikj(const float *restrict A, const float *restrict B, float *restrict C,
                    int M, int N, int K)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i)
        ikj_rows(A, B, C, N, K, i, i + 1);
}

/* V2c — Por bloques paralela.
 * Se paralelizan los dos ciclos de bloques de SALIDA (ii, jj) con collapse(2):
 * hay (M/bs)*(N/bs) tareas independientes (p. ej. 1024 tareas para N=2048,
 * bs=64), suficientes para repartir entre muchos núcleos. El ciclo kk NO se
 * paraleliza porque varios kk escriben el mismo bloque de C (habría carrera).
 * Cada hilo pone en cero su propio bloque de C ("first touch"), lo que además
 * coloca esas páginas en la memoria del nodo NUMA del hilo. */
void matmul_omp_blocked(const float *restrict A, const float *restrict B, float *restrict C,
                        int M, int N, int K, int bs)
{
#pragma omp parallel for collapse(2) schedule(static)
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
