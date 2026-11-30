# V3 — Multiplicación de matrices en GPU (CUDA + cuBLAS)

| Variante | Archivo / función | Idea | Intensidad aritmética (modelo) |
|---|---|---|---:|
| `gpu_naive` | `k_naive` | un hilo por `C[i][j]`, bloques de 32×8; todo desde memoria global | 3.2 FLOP/B |
| `gpu_tiled16` / `gpu_tiled32` | `k_tiled<T>` | mosaicos T×T de A y B en `__shared__`, reutilizados T veces | T/4 = 4 / 8 |
| `gpu_reg` | `k_reg` | mosaico de C de 64×64 por bloque de 512 hilos; cada hilo acumula 8 elementos en registros (8 FMA por lectura de `__shared__`) | 16 |
| `cublas` | `cublasSgemm` | biblioteca de NVIDIA (la que usa PyTorch para `torch.mm` en FP32) | ≈ 32 (estimado) |

Todas usan FP32 y matrices por filas, igual que la V1 y la V2.

**cuBLAS con matrices por filas.** cuBLAS usa orden por columnas. Una matriz por filas X leída por columnas es Xᵀ, así que se calcula `Cᵀ = Bᵀ·Aᵀ`: se llama a `cublasSgemm(h, N, N, N, M, K, &1, dB, N, dA, K, &0, dC, N)`, intercambiando A y B y sin transponer nada (ver `cublas_rowmajor` en `matmul_cuda.cu`). Se fija `CUBLAS_DEFAULT_MATH` (FP32 estricto, sin Tensor Cores ni TF32) para comparar contra nuestros kernels en igualdad de condiciones.

## Cómo correrlo

En Google Colab, abre `colab_v3.ipynb` (entorno con GPU T4) y ejecuta todo: compila, prueba, mide y descarga `resultados_v3.zip`, que se descomprime en la raíz del repositorio.

A mano, en cualquier máquina con GPU NVIDIA y `nvcc`:

```bash
make -C v3_gpu            # bin/bench_cuda y bin/test_cuda  (ARCH=-arch=native)
make -C v3_gpu test       # las 5 variantes contra la referencia de CPU (error < 1e-4)
./v3_gpu/bin/bench_cuda --info                                  # GPU, picos, anchos de banda
./v3_gpu/bin/bench_cuda --algo gpu_reg --n 4096 --reps 5 --check
./scripts/run_h3.sh       # todos los experimentos de la V3 → results/h3/
python3 scripts/analyze.py
```

`bench_cuda` mide con eventos de CUDA, por separado, la copia CPU→GPU de A y B, el kernel y la copia GPU→CPU de C, con memoria *pinned* (`cudaMallocHost`), 2 corridas de calentamiento y 5 repeticiones. Con `--check` compara contra la referencia de CPU en `double` si MNK ≤ 2048³. Para tamaños mayores compara contra cuBLAS (y cuBLAS contra `gpu_tiled32`).

## Pruebas sin GPU: el emulador

`cuda_emu.h` permite compilar los **mismos** kernels con `g++` en una máquina sin GPU:

```bash
make -C v3_gpu emu-test          # mismas pruebas que make test, en CPU (≈10 s)
./v3_gpu/emu_mutation_test.sh    # ¿el emulador detecta errores? (≈1 min)
```

Cada hilo CUDA se ejecuta como un hilo OpenMP, `__syncthreads()` es una barrera de OpenMP, `__shared__` es una variable `static` que comparten los hilos del bloque, y `cublasSgemm` es una implementación de referencia en orden por columnas. `emu_mutation_test.sh` introduce a propósito 6 errores típicos (quitar una barrera, no rellenar con 0 los bordes, intercambiar fila y columna, indexar mal los registros, llamar a cuBLAS como si fuera por filas) y comprueba que las pruebas fallan en los 6 casos.

El emulador **no** reproduce el rendimiento ni los detalles del hardware (warps, coalescencia, bancos, registros). Sirve para comprobar la lógica antes de gastar tiempo de GPU. La palabra final la tienen `make -C v3_gpu test` y `bench_cuda --check` en la GPU real.

La única diferencia del código para el emulador es la macro `KLAUNCH(k, g, b)(args)`, que en CUDA se expande exactamente a `k<<<g, b>>>(args)`.
