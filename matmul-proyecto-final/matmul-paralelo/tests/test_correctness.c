/* test_correctness.c — Verifica que TODAS las versiones dan el mismo resultado.
 *
 * 1) Cada versión se compara contra una referencia que acumula en double
 *    (error relativo por norma < 1e-4).
 * 2) Cada versión OpenMP se compara BIT A BIT contra su gemela secuencial
 *    (omp_naive == naive, omp_ikj == ikj, omp_blocked == blocked) para
 *    1..8 hilos. Es posible porque cada C[i][j] lo calcula un solo hilo con
 *    las sumas en el mismo orden: paralelizar no cambia la aritmética.
 *
 * Se prueban tamaños no cuadrados y que NO son múltiplos del bloque
 * (bordes de los bloques), incluido el caso 1x1x1.
 */
#include "matmul.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void expect_close(const char *what, const float *C, const float *R, int M, int N)
{
    double e = mat_max_rel_error(C, R, (size_t)M, (size_t)N);
    if (!(e < 1e-4)) {
        printf("  FALLA %-34s err = %.3e\n", what, e);
        failures++;
    }
}

static void expect_identical(const char *what, const float *X, const float *Y, int M, int N)
{
    if (memcmp(X, Y, (size_t)M * N * sizeof(float)) != 0) {
        printf("  FALLA %-34s no es idéntico bit a bit\n", what);
        failures++;
    }
}

int main(void)
{
    const int shapes[][3] = {   /* M, N, K */
        {1, 1, 1}, {7, 5, 3}, {64, 64, 64}, {65, 63, 67}, {100, 37, 129},
        {128, 256, 96}, {200, 200, 200}, {257, 131, 190},
    };
    const int block_sizes[] = {8, 16, 32, 64, 100};
    const int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int nbs = (int)(sizeof(block_sizes) / sizeof(block_sizes[0]));
    char label[128];

    for (int s = 0; s < nshapes; ++s) {
        const int M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
        printf("Forma %dx%d por %dx%d\n", M, K, K, N);

        float *A = mat_alloc(M, K), *B = mat_alloc(K, N);
        float *R = mat_alloc(M, N), *S = mat_alloc(M, N), *P = mat_alloc(M, N);
        mat_fill_random(A, M, K, 1000 + s);
        mat_fill_random(B, K, N, 2000 + s);
        matmul_reference(A, B, R, M, N, K);

        /* --- naive / omp_naive --- */
        matmul_naive(A, B, S, M, N, K);
        expect_close("naive vs referencia", S, R, M, N);
        for (int p = 1; p <= 8; ++p) {
            omp_set_num_threads(p);
            mat_zero(P, M, N);
            matmul_omp_naive(A, B, P, M, N, K);
            snprintf(label, sizeof label, "omp_naive(%d hilos) == naive", p);
            expect_identical(label, P, S, M, N);
        }

        /* --- ikj / omp_ikj --- */
        matmul_ikj(A, B, S, M, N, K);
        expect_close("ikj vs referencia", S, R, M, N);
        for (int p = 1; p <= 8; ++p) {
            omp_set_num_threads(p);
            mat_fill_random(P, M, N, 7);          /* basura: debe sobrescribirse */
            matmul_omp_ikj(A, B, P, M, N, K);
            snprintf(label, sizeof label, "omp_ikj(%d hilos) == ikj", p);
            expect_identical(label, P, S, M, N);
        }

        /* --- blocked / omp_blocked --- */
        for (int b = 0; b < nbs; ++b) {
            const int bs = block_sizes[b];
            mat_fill_random(S, M, N, 9);
            matmul_blocked(A, B, S, M, N, K, bs);
            snprintf(label, sizeof label, "blocked(bs=%d) vs referencia", bs);
            expect_close(label, S, R, M, N);
            for (int p = 1; p <= 8; ++p) {
                omp_set_num_threads(p);
                mat_fill_random(P, M, N, 7);
                matmul_omp_blocked(A, B, P, M, N, K, bs);
                snprintf(label, sizeof label, "omp_blocked(bs=%d,%d h) == blocked", bs, p);
                expect_identical(label, P, S, M, N);
            }
        }

        mat_free(A); mat_free(B); mat_free(R); mat_free(S); mat_free(P);
    }

    /* La inicialización paralela (--init par) debe dar los mismos datos con
     * cualquier número de hilos. */
    {
        const int R = 333, Cc = 257;
        float *X1 = mat_alloc_uninit(R, Cc), *Xp = mat_alloc_uninit(R, Cc);
        mat_fill_random_rows(X1, R, Cc, 42, 1);
        for (int p = 2; p <= 8; ++p) {
            mat_fill_random_rows(Xp, R, Cc, 42, p);
            snprintf(label, sizeof label, "mat_fill_random_rows(%d hilos) == 1 hilo", p);
            expect_identical(label, Xp, X1, R, Cc);
        }
        mat_free(X1); mat_free(Xp);
    }

    if (failures) {
        printf("\n%d PRUEBAS FALLARON\n", failures);
        return EXIT_FAILURE;
    }
    printf("\nTodas las pruebas pasaron: V1 coincide con la referencia y V2 == V1 bit a bit.\n");
    return EXIT_SUCCESS;
}
