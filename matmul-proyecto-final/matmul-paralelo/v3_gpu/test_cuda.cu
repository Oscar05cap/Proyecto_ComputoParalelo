/* test_cuda.cu — Corrección de la V3: todas las variantes GPU contra la referencia.
 *
 * Mismas formas que tests/test_correctness.c (incluye tamaños que no son
 * múltiplos de los mosaicos 16, 32 y 64, y el caso 1×1×1). Tolerancia: error
 * relativo por norma < 1e-4, igual que la V1 y la V2. (No se exige igualdad bit
 * a bit con la V1 porque la GPU suma en otro orden: k por mosaicos, y cuBLAS
 * con su propio orden.)
 *
 * En GPU:          make -C v3_gpu test
 * Sin GPU (emulado): make -C v3_gpu emu-test
 */
#include "matmul_cuda.cuh"
#include "matmul.h"

#include <cstdio>

int main()
{
    const int shapes[][3] = {   /* M, N, K */
        {1, 1, 1}, {7, 5, 3}, {33, 17, 65}, {64, 64, 64}, {65, 63, 67},
        {100, 37, 129}, {128, 256, 96}, {257, 131, 190},
    };
    const int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Dispositivo: %s\n", prop.name);

    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    int failures = 0;

    for (int s = 0; s < nshapes; ++s) {
        const int M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
        float *A = mat_alloc(M, K), *B = mat_alloc(K, N);
        float *R = mat_alloc(M, N), *C = mat_alloc(M, N);
        mat_fill_random(A, M, K, 1000 + s);
        mat_fill_random(B, K, N, 2000 + s);
        matmul_reference(A, B, R, M, N, K);

        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc((void **)&dA, sizeof(float) * M * K));
        CUDA_CHECK(cudaMalloc((void **)&dB, sizeof(float) * K * N));
        CUDA_CHECK(cudaMalloc((void **)&dC, sizeof(float) * M * N));
        CUDA_CHECK(cudaMemcpy(dA, A, sizeof(float) * M * K, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B, sizeof(float) * K * N, cudaMemcpyHostToDevice));

        std::printf("Forma %dx%d por %dx%d:", M, K, K, N);
        for (int a = 0; a < GPU_N_ALGOS; ++a) {
            /* Basura en C: el kernel debe escribir TODOS los elementos. */
            CUDA_CHECK(cudaMemset(dC, 0x7f, sizeof(float) * M * N));
            gpu_matmul((GpuAlgo)a, dA, dB, dC, M, N, K, h);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(C, dC, sizeof(float) * M * N, cudaMemcpyDeviceToHost));
            const double e = mat_max_rel_error(C, R, M, N);
            const bool ok = e < 1e-4;
            std::printf("  %s %s", gpu_algo_name((GpuAlgo)a), ok ? "OK" : "FALLA");
            if (!ok) { std::printf("(err %.2e)", e); ++failures; }
        }
        std::printf("\n");

        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
        mat_free(A); mat_free(B); mat_free(R); mat_free(C);
    }
    CUBLAS_CHECK(cublasDestroy(h));

    if (failures) {
        std::printf("\n%d PRUEBAS FALLARON\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("\nTodas las variantes GPU coinciden con la referencia (error < 1e-4).\n");
    return EXIT_SUCCESS;
}
