/* cpu_peak.c — Techos del modelo roofline para la CPU, MEDIDOS.
 *
 *  1) Pico de cómputo FP32: cada hilo encadena FMA vectoriales sobre 12
 *     acumuladores independientes (suficientes para ocultar la latencia de la
 *     FMA, ~4 ciclos, con 2 unidades por núcleo). Usa vectores de 16 floats si
 *     hay AVX-512 y de 8 si hay AVX2. No toca memoria: solo registros.
 *  2) Ancho de banda a memoria principal: STREAM "triad"  a[i] = b[i] + s*c[i]
 *     sobre arreglos de 3 × 128 MiB (mucho más grandes que la L3 de un núcleo
 *     típico). Bytes contados: 2 lecturas + 1 escritura por elemento.
 *  3) Ancho de banda de la caché L3: el mismo triad con 3 × 1 MiB POR HILO
 *     (3 MiB por hilo: no cabe en una L2 de 1–2 MiB, sí en la L3). Es el techo
 *     de las versiones que vuelven a leer B completa en cada fila cuando B cabe
 *     en la L3 (roofline jerárquico).
 *
 * Uso: ./bin/cpu_peak [hilos]     (por omisión, todos)
 * Salida: líneas clave=valor que lee scripts/analyze.py.
 */
#include "matmul.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__AVX512F__)
#define VLEN 16
#elif defined(__AVX__)
#define VLEN 8
#else
#define VLEN 4
#endif
typedef float vf __attribute__((vector_size(VLEN * sizeof(float))));
#define NACC 12

static double fma_peak(int threads, long iters)
{
    double best = 0.0;
    for (int rep = 0; rep < 5; ++rep) {
        double t0 = wall_time();
        float sink = 0.0f;
#pragma omp parallel num_threads(threads) reduction(+ : sink)
        {
            vf acc[NACC], x, y;
            for (int v = 0; v < VLEN; ++v) { x[v] = 0.999999f; y[v] = 1e-7f; }
            for (int a = 0; a < NACC; ++a) acc[a] = x * (float)(a + omp_get_thread_num());
            for (long it = 0; it < iters; ++it)
                for (int a = 0; a < NACC; ++a)
                    acc[a] = acc[a] * x + y;        /* se compila como vfmadd */
            for (int a = 0; a < NACC; ++a)
                for (int v = 0; v < VLEN; ++v) sink += acc[a][v];
        }
        double t = wall_time() - t0;
        double gflops = 2.0 * VLEN * NACC * (double)iters * threads / t * 1e-9;
        if (gflops > best) best = gflops;
        if (sink == 42.0f) printf("#\n");           /* evita que se elimine el cálculo */
    }
    return best;
}

static double triad_bw(int threads, size_t n, int reps)
{
    float *a = mat_alloc_uninit(n, 1), *b = mat_alloc_uninit(n, 1), *c = mat_alloc_uninit(n, 1);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (long i = 0; i < (long)n; ++i) { a[i] = 0.0f; b[i] = 1.0f; c[i] = 2.0f; }  /* first touch */
    double best = 0.0;
    const float s = 3.0f;
    for (int rep = 0; rep < 10; ++rep) {
        double t0 = wall_time();
#pragma omp parallel num_threads(threads)
        for (int r = 0; r < reps; ++r) {
#pragma omp for schedule(static)
            for (long i = 0; i < (long)n; ++i) a[i] = b[i] + s * c[i];
        }
        double t = wall_time() - t0;
        double gbs = 3.0 * n * sizeof(float) * reps / t * 1e-9;
        if (gbs > best) best = gbs;
    }
    if (a[n / 2] != 7.0f) fprintf(stderr, "triad: resultado inesperado\n");
    mat_free(a); mat_free(b); mat_free(c);
    return best;
}

int main(int argc, char **argv)
{
    int threads = argc > 1 ? atoi(argv[1]) : omp_get_max_threads();
    if (threads < 1) threads = 1;
    const size_t n = (size_t)32 << 20;   /* 32 M floats = 128 MiB por arreglo */
    const size_t nl3 = (size_t)256 << 10; /* 256 K floats = 1 MiB por arreglo y por hilo */
    printf("cpu_threads=%d\nsimd_width_floats=%d\n", threads, VLEN);
    printf("peak_fp32_gflops_1thread=%.1f\n", fma_peak(1, 20000000L));
    printf("peak_fp32_gflops=%.1f\n", fma_peak(threads, 20000000L));
    printf("bw_triad_gbs_1thread=%.1f\n", triad_bw(1, n, 1));
    printf("bw_triad_gbs=%.1f\n", triad_bw(threads, n, 1));
    printf("bw_l3_gbs_1thread=%.1f\n", triad_bw(1, nl3, 50));
    printf("bw_l3_gbs=%.1f\n", triad_bw(threads, nl3 * threads, 50));
    return 0;
}
