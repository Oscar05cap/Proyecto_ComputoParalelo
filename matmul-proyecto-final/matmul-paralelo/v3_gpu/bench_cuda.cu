/* bench_cuda.cu — Medición de la V3 (GPU).
 *
 * Uso:
 *   ./bin/bench_cuda --algo ALGO --n N [--m M --k K] [--reps 5] [--warmup 2]
 *                    [--check] [--csv archivo.csv] [--seed S]
 *   ./bin/bench_cuda --info          datos de la GPU + ancho de banda medido
 *
 *   ALGO: gpu_naive | gpu_tiled16 | gpu_tiled32 | gpu_reg | cublas
 *
 * En cada repetición se miden por separado, con eventos de CUDA:
 *   t_h2d     copia de A y B de la CPU a la GPU   (memoria "pinned")
 *   t_kernel  la multiplicación
 *   t_d2h     copia de C de regreso a la CPU
 * GFLOP/s del kernel = 2MNK / t_kernel; GFLOP/s "total" incluye las copias.
 *
 * --check: con MNK <= 2048³ compara contra la referencia de CPU (double).
 *          Para tamaños mayores la referencia de CPU tarda demasiado y se
 *          compara contra cuBLAS (y cuBLAS contra gpu_tiled32).
 */
#include "matmul_cuda.cuh"
#include "matmul.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static void usage(const char *p)
{
    std::fprintf(stderr,
                 "Uso: %s --algo ALGO --n N [--m M --k K] [--reps R] [--warmup W]\n"
                 "          [--check] [--csv archivo] [--seed S]\n"
                 "     %s --info\n"
                 "ALGO: gpu_naive gpu_tiled16 gpu_tiled32 gpu_reg cublas\n", p, p);
    std::exit(EXIT_FAILURE);
}

/* Núcleos CUDA (FP32) por SM según la arquitectura, para el pico teórico. */
static int cores_per_sm(int major, int minor)
{
    switch (major) {
    case 3: return 192;
    case 5: return 128;
    case 6: return minor == 0 ? 64 : 128;
    case 7: return 64;                      /* V100, T4 */
    case 8: return minor == 0 ? 64 : 128;   /* A100 : A10/L4/RTX 30-40 */
    default: return 128;                    /* Hopper, Blackwell */
    }
}

static float elapsed_s(cudaEvent_t a, cudaEvent_t b)
{
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1e-3f;
}

static int run_info()
{
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int clk_khz = 0, mem_khz = 0, bus_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
    const int cps = cores_per_sm(p.major, p.minor);
    /* pico FP32 = SMs × núcleos/SM × 2 flops (FMA) × reloj */
    const double peak = (double)p.multiProcessorCount * cps * 2.0 * clk_khz * 1e3 * 1e-9;
    /* ancho de banda teórico = 2 (DDR) × reloj de memoria × ancho de bus */
    const double bw_th = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) * 1e-9;

    /* Ancho de banda medido: copia dentro de la GPU (lee + escribe) y CPU<->GPU. */
    const size_t bytes = (size_t)256 << 20;
    void *d1, *d2, *h;
    CUDA_CHECK(cudaMalloc(&d1, bytes));
    CUDA_CHECK(cudaMalloc(&d2, bytes));
    CUDA_CHECK(cudaMallocHost(&h, bytes));
    std::memset(h, 1, bytes);
    CUDA_CHECK(cudaMemset(d1, 0, bytes));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int reps = 10;
    double best_d2d = 0, best_h2d = 0, best_d2h = 0;
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaEventRecord(e0));
        CUDA_CHECK(cudaMemcpy(d2, d1, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        best_d2d = std::fmax(best_d2d, 2.0 * bytes / elapsed_s(e0, e1) * 1e-9);
        CUDA_CHECK(cudaEventRecord(e0));
        CUDA_CHECK(cudaMemcpy(d1, h, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        best_h2d = std::fmax(best_h2d, bytes / elapsed_s(e0, e1) * 1e-9);
        CUDA_CHECK(cudaEventRecord(e0));
        CUDA_CHECK(cudaMemcpy(h, d1, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        best_d2h = std::fmax(best_d2h, bytes / elapsed_s(e0, e1) * 1e-9);
    }
    std::printf("name=%s\ncompute_capability=%d.%d\nsms=%d\ncores_per_sm=%d\n"
                "clock_mhz=%.0f\nmem_clock_mhz=%.0f\nbus_bits=%d\nmem_gib=%.1f\n"
                "shared_kib_per_block=%zu\npeak_fp32_gflops=%.1f\nbw_theoretical_gbs=%.1f\n"
                "bw_d2d_measured_gbs=%.1f\nbw_h2d_pinned_gbs=%.2f\nbw_d2h_pinned_gbs=%.2f\n",
                p.name, p.major, p.minor, p.multiProcessorCount, cps, clk_khz / 1e3,
                mem_khz / 1e3, bus_bits, p.totalGlobalMem / 1073741824.0,
                p.sharedMemPerBlock / 1024, peak, bw_th, best_d2d, best_h2d, best_d2h);
    CUDA_CHECK(cudaFree(d1)); CUDA_CHECK(cudaFree(d2)); CUDA_CHECK(cudaFreeHost(h));
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    return 0;
}

int main(int argc, char **argv)
{
    const char *algo_name = nullptr, *csv_path = nullptr;
    int M = 0, N = 0, K = 0, reps = 5, warmup = 2, check = 0;
    unsigned seed = 42;

    for (int i = 1; i < argc; ++i) {
        if      (!std::strcmp(argv[i], "--info")) return run_info();
        else if (!std::strcmp(argv[i], "--algo")   && i + 1 < argc) algo_name = argv[++i];
        else if (!std::strcmp(argv[i], "--n")      && i + 1 < argc) N = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--m")      && i + 1 < argc) M = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--k")      && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps")   && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed")   && i + 1 < argc) seed = (unsigned)std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv")    && i + 1 < argc) csv_path = argv[++i];
        else if (!std::strcmp(argv[i], "--check")) check = 1;
        else usage(argv[0]);
    }
    if (!algo_name || N <= 0 || reps <= 0) usage(argv[0]);
    if (M <= 0) M = N;
    if (K <= 0) K = N;
    const GpuAlgo algo = gpu_algo_from_name(algo_name);
    if (algo == GPU_N_ALGOS) usage(argv[0]);

    /* Crear el contexto de CUDA tarda ~0.1–0.5 s la primera vez: se mide aparte. */
    double t0 = wall_time();
    CUDA_CHECK(cudaFree(nullptr));
    const double t_ctx = wall_time() - t0;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    char dev[256];
    std::snprintf(dev, sizeof dev, "%s", prop.name);
    for (char *c = dev; *c; ++c) if (*c == ',') *c = ' ';

    const size_t szA = (size_t)M * K, szB = (size_t)K * N, szC = (size_t)M * N;

    /* --- parte serial: reservar e inicializar en el host --- */
    t0 = wall_time();
    float *A, *B, *C;
    CUDA_CHECK(cudaMallocHost((void **)&A, szA * sizeof(float)));   /* pinned: copias más rápidas */
    CUDA_CHECK(cudaMallocHost((void **)&B, szB * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&C, szC * sizeof(float)));
    mat_fill_random(A, M, K, seed);
    mat_fill_random(B, K, N, seed + 1);
    const double t_setup = wall_time() - t0;

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc((void **)&dA, szA * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&dB, szB * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&dC, szC * sizeof(float)));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    /* FP32 estricto (sin TF32 ni Tensor Cores), para comparar manzanas con manzanas. */
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    /* --- referencia para --check --- */
    std::vector<float> ref;
    const char *ref_name = "-";
    if (check) {
        ref.resize(szC);
        const double work = (double)M * N * K;
        if (work <= 2048.0 * 2048.0 * 2048.0) {
            matmul_reference(A, B, ref.data(), M, N, K);
            ref_name = "cpu_double";
        } else {
            const GpuAlgo ra = (algo == GPU_CUBLAS) ? GPU_TILED32 : GPU_CUBLAS;
            CUDA_CHECK(cudaMemcpy(dA, A, szA * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, B, szB * sizeof(float), cudaMemcpyHostToDevice));
            gpu_matmul(ra, dA, dB, dC, M, N, K, handle);
            CUDA_CHECK(cudaMemcpy(ref.data(), dC, szC * sizeof(float), cudaMemcpyDeviceToHost));
            ref_name = gpu_algo_name(ra);
        }
    }

    FILE *csv = nullptr;
    if (csv_path) {
        csv = std::fopen(csv_path, "a");
        if (!csv) { std::perror(csv_path); return EXIT_FAILURE; }
        std::fseek(csv, 0, SEEK_END);
        if (std::ftell(csv) == 0)
            std::fprintf(csv, "algo,M,N,K,tile,rep,t_kernel_s,t_h2d_s,t_d2h_s,gflops_kernel,"
                              "gflops_total,rel_err,ref,t_setup_s,t_ctx_s,device\n");
    }

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    /* Calentamiento: carga del módulo, primera llamada a cuBLAS, relojes de la GPU. */
    CUDA_CHECK(cudaMemcpy(dA, A, szA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B, szB * sizeof(float), cudaMemcpyHostToDevice));
    for (int w = 0; w < warmup; ++w) gpu_matmul(algo, dA, dB, dC, M, N, K, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    const double flops = 2.0 * M * N * K;
    double sum = 0, sum2 = 0, sum_tot = 0, err = NAN;
    bool ok = true;
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaMemset(dC, 0, szC * sizeof(float)));
        CUDA_CHECK(cudaEventRecord(e0));
        CUDA_CHECK(cudaMemcpy(dA, A, szA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B, szB * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e1));
        gpu_matmul(algo, dA, dB, dC, M, N, K, handle);
        CUDA_CHECK(cudaEventRecord(e2));
        CUDA_CHECK(cudaMemcpy(C, dC, szC * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(e3));
        CUDA_CHECK(cudaEventSynchronize(e3));

        const double th = elapsed_s(e0, e1), tk = elapsed_s(e1, e2), td = elapsed_s(e2, e3);
        if (check) {
            err = mat_max_rel_error(C, ref.data(), M, N);
            if (!(err < 1e-4)) ok = false;
        }
        sum += tk; sum2 += tk * tk; sum_tot += th + tk + td;
        if (csv)
            std::fprintf(csv, "%s,%d,%d,%d,%d,%d,%.7f,%.7f,%.7f,%.2f,%.2f,%.3e,%s,%.6f,%.4f,%s\n",
                         gpu_algo_name(algo), M, N, K, gpu_algo_tile(algo), r, tk, th, td,
                         flops / tk * 1e-9, flops / (th + tk + td) * 1e-9, err, ref_name,
                         t_setup, t_ctx, dev);
    }

    const double mean = sum / reps;
    const double sd = reps > 1 ? std::sqrt(std::fmax(0.0, (sum2 - reps * mean * mean) / (reps - 1))) : 0.0;
    std::printf("%-12s M=%d N=%d K=%d | kernel %.5f ± %.5f s | %.1f GFLOP/s | con copias %.1f GFLOP/s"
                " | %s",
                gpu_algo_name(algo), M, N, K, mean, sd, flops / mean * 1e-9,
                flops / (sum_tot / reps) * 1e-9, dev);
    if (check) std::printf(" | err %.2e vs %s %s", err, ref_name, ok ? "OK" : "FALLA");
    std::printf("\n");

    if (csv) std::fclose(csv);
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaEventDestroy(e2)); CUDA_CHECK(cudaEventDestroy(e3));
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFreeHost(A)); CUDA_CHECK(cudaFreeHost(B)); CUDA_CHECK(cudaFreeHost(C));
    return ok ? EXIT_SUCCESS : 2;
}
