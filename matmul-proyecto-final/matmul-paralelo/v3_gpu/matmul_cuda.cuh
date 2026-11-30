/* matmul_cuda.cuh — V3: multiplicación de matrices en GPU.
 *
 * Misma convención que la V1/V2:  C[M×N] = A[M×K]·B[K×N], FP32, por filas.
 * Los punteros dA, dB, dC son memoria de la GPU (cudaMalloc).
 *
 * Variantes (de menos a más reutilización de datos):
 *   GPU_NAIVE    un hilo por C[i][j]; lee A y B directo de memoria global
 *   GPU_TILED16  tiling en memoria compartida, mosaicos de 16×16
 *   GPU_TILED32  tiling en memoria compartida, mosaicos de 32×32
 *   GPU_REG      tiling en memoria compartida + tiling en registros
 *                (bloque 64×64, cada hilo calcula 8 elementos de C)
 *   GPU_CUBLAS   cublasSgemm (biblioteca de NVIDIA, la que usa PyTorch)
 */
#ifndef MATMUL_CUDA_CUH
#define MATMUL_CUDA_CUH

#ifdef CUDA_EMU
#include "cuda_emu.h"
#else
#include <cublas_v2.h>
#include <cuda_runtime.h>
/* KLAUNCH(k, g, b)(args) es exactamente k<<<g, b>>>(args). La macro existe solo
 * para que el mismo archivo compile también con el emulador de CPU (cuda_emu.h). */
#define KLAUNCH(k, g, b) k<<<g, b>>>
#endif

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                         cudaGetErrorString(err_));                               \
            std::exit(EXIT_FAILURE);                                              \
        }                                                                         \
    } while (0)

#define CUBLAS_CHECK(call)                                                        \
    do {                                                                          \
        cublasStatus_t st_ = (call);                                              \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                       \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,  \
                         (int)st_);                                               \
            std::exit(EXIT_FAILURE);                                              \
        }                                                                         \
    } while (0)

enum GpuAlgo { GPU_NAIVE, GPU_TILED16, GPU_TILED32, GPU_REG, GPU_CUBLAS, GPU_N_ALGOS };

/* Nombre corto (para CSV y línea de comandos) y tamaño de mosaico de cada variante. */
const char *gpu_algo_name(GpuAlgo a);
int gpu_algo_tile(GpuAlgo a);
/* Devuelve GPU_N_ALGOS si el nombre no existe. */
GpuAlgo gpu_algo_from_name(const char *name);

/* Lanza la variante elegida (asíncrono: sincroniza quien mide). */
void gpu_matmul(GpuAlgo algo, const float *dA, const float *dB, float *dC,
                int M, int N, int K, cublasHandle_t handle);

#endif /* MATMUL_CUDA_CUH */
