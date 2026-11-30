/* bench.c — Programa de medición para todas las versiones.
 *
 * Uso:
 *   ./bin/matmul_bench --algo ALGO --n N [--m M --k K] [--bs 128] [--threads P]
 *                      [--reps 5] [--warmup 1] [--check] [--csv archivo.csv]
 *                      [--init serial|par]
 *
 *   ALGO: naive | ikj | blocked            (V1, secuenciales)
 *         omp_naive | omp_ikj | omp_blocked (V2, OpenMP)
 *
 * Cada repetición se cronometra por separado y se escribe una fila en el CSV:
 *   algo,M,N,K,bs,threads,rep,time_s,gflops,rel_err,t_setup_s,init
 *
 * --init par: reserva e inicializa A, B y C en paralelo con los mismos hilos
 *   (generador sembrado por fila, así los datos no dependen del número de hilos).
 *   Sirve para medir cuánto baja la fracción serial f de Amdahl.
 * GFLOP/s = 2*M*N*K / tiempo / 1e9.
 */
#include "matmul.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { SEQ, OMP } kind_t;

typedef struct {
    const char *name;
    kind_t kind;
    int blocked;
    void (*fn)(const float *, const float *, float *, int, int, int);
    void (*fn_bs)(const float *, const float *, float *, int, int, int, int);
} algo_t;

static const algo_t ALGOS[] = {
    {"naive",       SEQ, 0, matmul_naive,     NULL},
    {"ikj",         SEQ, 0, matmul_ikj,       NULL},
    {"blocked",     SEQ, 1, NULL,             matmul_blocked},
    {"omp_naive",   OMP, 0, matmul_omp_naive, NULL},
    {"omp_ikj",     OMP, 0, matmul_omp_ikj,   NULL},
    {"omp_blocked", OMP, 1, NULL,             matmul_omp_blocked},
};
#define N_ALGOS (int)(sizeof(ALGOS) / sizeof(ALGOS[0]))

static void usage(const char *prog)
{
    fprintf(stderr,
            "Uso: %s --algo ALGO --n N [--m M --k K] [--bs BS] [--threads P]\n"
            "          [--reps R] [--warmup W] [--check] [--csv archivo] [--init serial|par]\n"
            "ALGO: naive ikj blocked omp_naive omp_ikj omp_blocked\n", prog);
    exit(EXIT_FAILURE);
}

static void run(const algo_t *a, const float *A, const float *B, float *C,
                int M, int N, int K, int bs)
{
    if (a->blocked) a->fn_bs(A, B, C, M, N, K, bs);
    else            a->fn(A, B, C, M, N, K);
}

int main(int argc, char **argv)
{
    const char *algo_name = NULL, *csv_path = NULL;
    int M = 0, N = 0, K = 0, bs = 128, threads = 0, reps = 5, warmup = 1, check = 0;
    int par_init = 0;
    unsigned seed = 42;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--algo")    && i + 1 < argc) algo_name = argv[++i];
        else if (!strcmp(argv[i], "--n")       && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--m")       && i + 1 < argc) M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--k")       && i + 1 < argc) K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bs")      && i + 1 < argc) bs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps")    && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup")  && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed")    && i + 1 < argc) seed = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv")     && i + 1 < argc) csv_path = argv[++i];
        else if (!strcmp(argv[i], "--check")) check = 1;
        else if (!strcmp(argv[i], "--init")    && i + 1 < argc) {
            ++i;
            if      (!strcmp(argv[i], "par"))    par_init = 1;
            else if (!strcmp(argv[i], "serial")) par_init = 0;
            else usage(argv[0]);
        }
        else usage(argv[0]);
    }
    if (!algo_name || N <= 0 || bs <= 0 || reps <= 0) usage(argv[0]);
    if (M <= 0) M = N;
    if (K <= 0) K = N;

    const algo_t *a = NULL;
    for (int i = 0; i < N_ALGOS; ++i)
        if (!strcmp(ALGOS[i].name, algo_name)) a = &ALGOS[i];
    if (!a) usage(argv[0]);

    if (a->kind == OMP && threads > 0) omp_set_num_threads(threads);
    const int used_threads = (a->kind == OMP) ? omp_get_max_threads() : 1;

    /* --- Reserva e inicialización: la parte serial del programa (fracción f de
     *     Amdahl), salvo con --init par, que la reparte entre used_threads hilos --- */
    double t0 = wall_time();
    float *A, *B, *C;
    if (par_init) {
        A = mat_alloc_uninit((size_t)M, (size_t)K);
        B = mat_alloc_uninit((size_t)K, (size_t)N);
        C = mat_alloc_uninit((size_t)M, (size_t)N);
        mat_fill_random_rows(A, (size_t)M, (size_t)K, seed, used_threads);
        mat_fill_random_rows(B, (size_t)K, (size_t)N, seed + 1, used_threads);
        mat_zero_par(C, (size_t)M, (size_t)N, used_threads);
    } else {
        A = mat_alloc((size_t)M, (size_t)K);
        B = mat_alloc((size_t)K, (size_t)N);
        C = mat_alloc((size_t)M, (size_t)N);
        mat_fill_random(A, (size_t)M, (size_t)K, seed);
        mat_fill_random(B, (size_t)K, (size_t)N, seed + 1);
    }
    const double t_setup = wall_time() - t0;

    float *R = NULL;
    if (check) {
        R = mat_alloc((size_t)M, (size_t)N);
        matmul_reference(A, B, R, M, N, K);
    }

    FILE *csv = NULL;
    if (csv_path) {
        csv = fopen(csv_path, "a");
        if (!csv) { perror(csv_path); return EXIT_FAILURE; }
        fseek(csv, 0, SEEK_END);
        if (ftell(csv) == 0)
            fprintf(csv, "algo,M,N,K,bs,threads,rep,time_s,gflops,rel_err,t_setup_s,init\n");
    }

    for (int w = 0; w < warmup; ++w) run(a, A, B, C, M, N, K, bs);  /* calienta cachés/páginas */

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    double sum = 0.0, sum2 = 0.0, best = INFINITY, err = NAN;
    int ok = 1;

    for (int r = 0; r < reps; ++r) {
        mat_zero(C, (size_t)M, (size_t)N);
        double ts = wall_time();
        run(a, A, B, C, M, N, K, bs);
        double t = wall_time() - ts;

        if (check) {
            err = mat_max_rel_error(C, R, (size_t)M, (size_t)N);
            if (!(err < 1e-4)) ok = 0;
        }
        sum += t; sum2 += t * t;
        if (t < best) best = t;
        if (csv)
            fprintf(csv, "%s,%d,%d,%d,%d,%d,%d,%.6f,%.4f,%.3e,%.6f,%s\n",
                    a->name, M, N, K, a->blocked ? bs : 0, used_threads, r, t,
                    flops / t * 1e-9, err, t_setup, par_init ? "par" : "serial");
    }

    const double mean = sum / reps;
    const double sd = reps > 1 ? sqrt(fmax(0.0, (sum2 - reps * mean * mean) / (reps - 1))) : 0.0;
    printf("%-12s M=%d N=%d K=%d bs=%d hilos=%d | t = %.4f ± %.4f s (min %.4f) | %.2f GFLOP/s"
           " | setup %.3f s",
           a->name, M, N, K, a->blocked ? bs : 0, used_threads, mean, sd, best,
           flops / mean * 1e-9, t_setup);
    if (check) printf(" | err %.2e %s", err, ok ? "OK" : "FALLA");
    printf("\n");

    if (csv) fclose(csv);
    mat_free(A); mat_free(B); mat_free(C); mat_free(R);
    return ok ? EXIT_SUCCESS : 2;
}
