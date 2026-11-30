/* cuda_emu.h — Emulador mínimo de CUDA y cuBLAS sobre CPU, SOLO para pruebas.
 *
 * Para qué sirve: compilar los MISMOS kernels de matmul_cuda.cu con g++ y
 * comprobar en una máquina sin GPU que los índices, los bordes y las barreras
 * (__syncthreads) son correctos. No mide rendimiento: es lentísimo.
 *
 *   make -C v3_gpu emu-test     (g++ -fopenmp -DCUDA_EMU)
 *
 * Cómo emula:
 *  - Los bloques de la malla se ejecutan uno tras otro.
 *  - Dentro de un bloque, cada hilo CUDA es un hilo OpenMP
 *    (blockDim.x * blockDim.y * blockDim.z hilos), así que se ejecutan de verdad
 *    en paralelo y se intercalan como en la GPU.
 *  - __syncthreads()  ->  #pragma omp barrier
 *  - __shared__       ->  static (una sola copia que comparten los hilos del bloque)
 *  - cudaMalloc/cudaMemcpy -> malloc/memcpy; los eventos usan el reloj del host.
 *  - cublasSgemm: implementación de referencia en orden por COLUMNAS (column-major),
 *    con la misma firma y semántica que BLAS, para comprobar que nuestra llamada
 *    con matrices por filas está bien planteada.
 * Lo que NO emula: warps, coalescencia, bancos de memoria compartida, límites de
 * registros ni el modelo de memoria débil. Esto se valida en la GPU real.
 */
#ifndef CUDA_EMU_H
#define CUDA_EMU_H

#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* ---------------- calificadores y tipos del lenguaje ---------------- */
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __shared__ static

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

/* blockIdx, blockDim y gridDim son iguales para todos los hilos del bloque;
 * threadIdx es propio de cada hilo (thread_local). */
inline dim3 blockIdx, blockDim, gridDim;
inline thread_local dim3 threadIdx;

inline void __syncthreads() {
    _Pragma("omp barrier")
}

namespace emu {
template <class F>
struct Launch {
    dim3 grid, block;
    F kernel;
    template <class... Args>
    void operator()(Args... args) const {
        const int nthreads = (int)(block.x * block.y * block.z);
        gridDim = grid;
        blockDim = block;
        for (unsigned bz = 0; bz < grid.z; ++bz)
            for (unsigned by = 0; by < grid.y; ++by)
                for (unsigned bx = 0; bx < grid.x; ++bx) {
                    blockIdx = dim3(bx, by, bz);
#pragma omp parallel num_threads(nthreads)
                    {
                        if (omp_get_num_threads() != nthreads) {
#pragma omp single
                            {
                                std::fprintf(stderr, "cuda_emu: se pidieron %d hilos y OpenMP dio %d "
                                             "(exporta OMP_DYNAMIC=false)\n", nthreads, omp_get_num_threads());
                                std::exit(3);
                            }
                        }
                        const unsigned t = (unsigned)omp_get_thread_num();
                        threadIdx = dim3(t % block.x, (t / block.x) % block.y, t / (block.x * block.y));
                        kernel(args...);
                    }
                }
    }
};
template <class F>
Launch<F> launch(dim3 g, dim3 b, F k) { return Launch<F>{g, b, k}; }
}  // namespace emu

/* En CUDA:  KLAUNCH(k, g, b)(args)  ->  k<<<g, b>>>(args)  (ver matmul_cuda.cuh) */
#define KLAUNCH(k, g, b) emu::launch(dim3(g), dim3(b), k)

/* ---------------- API de runtime (subconjunto) ---------------- */
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost,
                      cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
enum cudaDeviceAttr { cudaDevAttrClockRate, cudaDevAttrMemoryClockRate,
                      cudaDevAttrGlobalMemoryBusWidth, cudaDevAttrMultiProcessorCount };

struct cudaDeviceProp {
    char name[256];
    int major, minor, multiProcessorCount;
    size_t totalGlobalMem, sharedMemPerBlock;
};

inline const char *cudaGetErrorString(cudaError_t e) { return e ? "error emulado" : "sin error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaFree(void *p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void *p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMalloc(void **p, size_t n) {
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaMallocHost(void **p, size_t n) { return cudaMalloc(p, n); }
inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind) {
    std::memcpy(d, s, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void *d, int v, size_t n) { std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int) {
    std::memset(p, 0, sizeof *p);
    std::strcpy(p->name, "CPU (cuda_emu)");
    p->major = 0; p->minor = 0; p->multiProcessorCount = 1;
    p->totalGlobalMem = (size_t)1 << 30; p->sharedMemPerBlock = 48 * 1024;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceGetAttribute(int *v, cudaDeviceAttr, int) { *v = 0; return cudaSuccess; }

/* Eventos: marca de tiempo del host (la ejecución emulada es síncrona). */
struct EmuEvent { std::chrono::steady_clock::time_point t; };
typedef EmuEvent *cudaEvent_t;
inline cudaError_t cudaEventCreate(cudaEvent_t *e) { *e = new EmuEvent; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, int = 0) {
    e->t = std::chrono::steady_clock::now();
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
    return cudaSuccess;
}

/* ---------------- cuBLAS (subconjunto) ---------------- */
typedef int cublasStatus_t;
enum { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N, CUBLAS_OP_T };
enum cublasMath_t { CUBLAS_DEFAULT_MATH, CUBLAS_PEDANTIC_MATH };
struct EmuBlas { int dummy; };
typedef EmuBlas *cublasHandle_t;

inline cublasStatus_t cublasCreate(cublasHandle_t *h) { *h = new EmuBlas; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDestroy(cublasHandle_t h) { delete h; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t) { return CUBLAS_STATUS_SUCCESS; }

/* C = alpha * op(A) * op(B) + beta * C, con todas las matrices en column-major: X(i, j) = X[i + j * ldX].
 * op(A) es m×k, op(B) es k×n, C es m×n. Igual que la especificación de BLAS. */
inline cublasStatus_t cublasSgemm(cublasHandle_t, cublasOperation_t ta, cublasOperation_t tb,
                                  int m, int n, int k, const float *alpha,
                                  const float *A, int lda, const float *B, int ldb,
                                  const float *beta, float *C, int ldc) {
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int l = 0; l < k; ++l) {
                const float a = (ta == CUBLAS_OP_N) ? A[i + (size_t)l * lda] : A[l + (size_t)i * lda];
                const float b = (tb == CUBLAS_OP_N) ? B[l + (size_t)j * ldb] : B[j + (size_t)l * ldb];
                s += (double)a * b;
            }
            float &c = C[i + (size_t)j * ldc];
            c = (float)(*alpha * s + (*beta != 0.0f ? *beta * c : 0.0f));
        }
    return CUBLAS_STATUS_SUCCESS;
}

#endif /* CUDA_EMU_H */
