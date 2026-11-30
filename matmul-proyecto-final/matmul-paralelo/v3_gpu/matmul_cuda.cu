/* matmul_cuda.cu — V3: kernels CUDA y llamada a cuBLAS.
 *
 * Diseño con Foster (ver docs/H1_avance1.md, sección 3):
 *  - Particionamiento: un elemento C[i][j] por hilo (descomposición de dominio
 *    sobre la salida, igual que en la V2 pero con millones de hilos ligeros).
 *  - Comunicación: A y B se copian una vez a la GPU (host -> device) y C de
 *    regreso (device -> host). Dentro de un bloque de hilos se comparten
 *    mosaicos de A y B en memoria compartida (__shared__), sincronizados con
 *    __syncthreads(). Entre bloques no hay comunicación.
 *  - Aglomeración: bloques de hilos de 16×16 / 32×32 (un mosaico de C por bloque)
 *    y, en GPU_REG, 8 elementos de C por hilo en registros.
 *  - Mapeo: la malla de bloques la reparte el hardware entre los SM.
 *
 * Indexación: threadIdx.x / blockIdx.x recorren COLUMNAS (j) y .y recorren
 * FILAS (i). Así, los 32 hilos de un warp (x consecutivos) leen B[k][j..j+31]
 * y escriben C[i][j..j+31] en direcciones contiguas: accesos coalescidos.
 */
#include "matmul_cuda.cuh"

#include <cstring>

/* ------------------------------------------------------------------------- */
/* K1. Ingenuo: un hilo por elemento de C, todo desde memoria global.          */
/* Cada hilo lee K floats de A y K de B: 2K lecturas para 2K flops            */
/* (0.25 flop/byte si nada se reutilizara; la caché L1/L2 de la GPU ayuda).    */
/* ------------------------------------------------------------------------- */
constexpr int NAIVE_BX = 32, NAIVE_BY = 8;   /* 256 hilos: un warp por fila de C */

__global__ void k_naive(const float *__restrict__ A, const float *__restrict__ B,
                        float *__restrict__ C, int M, int N, int K)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k)
            sum += A[(size_t)row * K + k] * B[(size_t)k * N + col];
        C[(size_t)row * N + col] = sum;
    }
}

/* ------------------------------------------------------------------------- */
/* K2. Tiling en memoria compartida (el equivalente GPU de la V1c por bloques). */
/* Un bloque de T×T hilos calcula un mosaico T×T de C. En cada paso, los       */
/* hilos cargan JUNTOS un mosaico de A y uno de B en __shared__ (un elemento   */
/* cada uno), se sincronizan y los reutilizan T veces: T veces menos lecturas  */
/* a memoria global que el ingenuo.                                            */
/* ------------------------------------------------------------------------- */
template <int T>
__global__ void k_tiled(const float *__restrict__ A, const float *__restrict__ B,
                        float *__restrict__ C, int M, int N, int K)
{
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * T + ty;
    const int col = blockIdx.x * T + tx;
    float sum = 0.0f;

    for (int t = 0; t < K; t += T) {
        /* Fuera de la matriz se carga 0: así los bordes no necesitan otro código. */
        As[ty][tx] = (row < M && t + tx < K) ? A[(size_t)row * K + t + tx] : 0.0f;
        Bs[ty][tx] = (t + ty < K && col < N) ? B[(size_t)(t + ty) * N + col] : 0.0f;
        __syncthreads();                     /* el mosaico completo ya está cargado */

        for (int k = 0; k < T; ++k)
            sum += As[ty][k] * Bs[k][tx];    /* Bs[k][tx]: sin conflictos de banco */
        __syncthreads();                     /* nadie sobrescribe As/Bs antes de tiempo */
    }
    if (row < M && col < N)
        C[(size_t)row * N + col] = sum;
}

/* ------------------------------------------------------------------------- */
/* K3. Tiling en memoria compartida + tiling en registros ("1D blocktiling").  */
/* Bloque de 512 hilos que calcula un mosaico BM×BN = 64×64 de C. Cada hilo   */
/* calcula TM = 8 elementos de una columna y los acumula en registros.         */
/* Por cada valor de Bs leído de memoria compartida se hacen TM = 8 FMA, en   */
/* vez de 1 como en K2: la memoria compartida deja de ser el cuello de botella.*/
/* ------------------------------------------------------------------------- */
constexpr int REG_BM = 64, REG_BN = 64, REG_BK = 8, REG_TM = 8;
constexpr int REG_THREADS = REG_BM * REG_BN / REG_TM;   /* 512 */

__global__ void k_reg(const float *__restrict__ A, const float *__restrict__ B,
                      float *__restrict__ C, int M, int N, int K)
{
    __shared__ float As[REG_BM * REG_BK];   /* 64×8 */
    __shared__ float Bs[REG_BK * REG_BN];   /* 8×64 */

    const int tid = threadIdx.x;
    const int blockRow = blockIdx.y * REG_BM;
    const int blockCol = blockIdx.x * REG_BN;

    /* Qué parte de C calcula este hilo: columna threadCol, filas threadRow*TM .. +TM-1 */
    const int threadCol = tid % REG_BN;
    const int threadRow = tid / REG_BN;          /* 0..7 */

    /* Qué elemento de los mosaicos carga este hilo (512 hilos, 512 elementos cada uno) */
    const int aRow = tid / REG_BK, aCol = tid % REG_BK;   /* As: 64 filas × 8 columnas */
    const int bRow = tid / REG_BN, bCol = tid % REG_BN;   /* Bs:  8 filas × 64 columnas */

    float acc[REG_TM];
    for (int r = 0; r < REG_TM; ++r) acc[r] = 0.0f;

    for (int t = 0; t < K; t += REG_BK) {
        const int ar = blockRow + aRow, ac = t + aCol;
        As[aRow * REG_BK + aCol] = (ar < M && ac < K) ? A[(size_t)ar * K + ac] : 0.0f;
        const int br = t + bRow, bc = blockCol + bCol;
        Bs[bRow * REG_BN + bCol] = (br < K && bc < N) ? B[(size_t)br * N + bc] : 0.0f;
        __syncthreads();

        for (int k = 0; k < REG_BK; ++k) {
            const float b = Bs[k * REG_BN + threadCol];          /* 1 lectura ... */
            for (int r = 0; r < REG_TM; ++r)                       /* ... 8 FMA     */
                acc[r] += As[(threadRow * REG_TM + r) * REG_BK + k] * b;
        }
        __syncthreads();
    }

    const int col = blockCol + threadCol;
    for (int r = 0; r < REG_TM; ++r) {
        const int row = blockRow + threadRow * REG_TM + r;
        if (row < M && col < N)
            C[(size_t)row * N + col] = acc[r];
    }
}

/* ------------------------------------------------------------------------- */
/* cuBLAS. cuBLAS trabaja en orden por COLUMNAS (Fortran). Una matriz por      */
/* filas X (r×c), leída por columnas, es Xᵀ (c×r) con ld = c. Por eso:         */
/*     C = A·B  (por filas)   <=>   Cᵀ = Bᵀ·Aᵀ  (por columnas)                  */
/* y basta con llamar a Sgemm con B y A intercambiadas, sin transponer nada:   */
/*     m = N, n = M, k = K,  "A" = dB (ld N),  "B" = dA (ld K),  "C" = dC (ld N) */
/* ------------------------------------------------------------------------- */
static void cublas_rowmajor(cublasHandle_t h, const float *dA, const float *dB, float *dC,
                            int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                             &alpha, dB, N, dA, K, &beta, dC, N));
}

static unsigned ceil_div(int a, int b) { return (unsigned)((a + b - 1) / b); }

void gpu_matmul(GpuAlgo algo, const float *dA, const float *dB, float *dC,
                int M, int N, int K, cublasHandle_t handle)
{
    switch (algo) {
    case GPU_NAIVE: {
        dim3 block(NAIVE_BX, NAIVE_BY);
        dim3 grid(ceil_div(N, NAIVE_BX), ceil_div(M, NAIVE_BY));
        KLAUNCH(k_naive, grid, block)(dA, dB, dC, M, N, K);
        break;
    }
    case GPU_TILED16: {
        dim3 block(16, 16), grid(ceil_div(N, 16), ceil_div(M, 16));
        KLAUNCH(k_tiled<16>, grid, block)(dA, dB, dC, M, N, K);
        break;
    }
    case GPU_TILED32: {
        dim3 block(32, 32), grid(ceil_div(N, 32), ceil_div(M, 32));
        KLAUNCH(k_tiled<32>, grid, block)(dA, dB, dC, M, N, K);
        break;
    }
    case GPU_REG: {
        dim3 block(REG_THREADS), grid(ceil_div(N, REG_BN), ceil_div(M, REG_BM));
        KLAUNCH(k_reg, grid, block)(dA, dB, dC, M, N, K);
        break;
    }
    case GPU_CUBLAS:
        cublas_rowmajor(handle, dA, dB, dC, M, N, K);
        break;
    default:
        std::fprintf(stderr, "gpu_matmul: algoritmo inválido\n");
        std::exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaGetLastError());   /* errores de configuración del lanzamiento */
}

static const char *const NAMES[GPU_N_ALGOS] = {"gpu_naive", "gpu_tiled16", "gpu_tiled32",
                                               "gpu_reg", "cublas"};
static const int TILES[GPU_N_ALGOS] = {0, 16, 32, 64, 0};

const char *gpu_algo_name(GpuAlgo a) { return NAMES[a]; }
int gpu_algo_tile(GpuAlgo a) { return TILES[a]; }

GpuAlgo gpu_algo_from_name(const char *name)
{
    for (int i = 0; i < GPU_N_ALGOS; ++i)
        if (!std::strcmp(name, NAMES[i])) return (GpuAlgo)i;
    return GPU_N_ALGOS;
}
