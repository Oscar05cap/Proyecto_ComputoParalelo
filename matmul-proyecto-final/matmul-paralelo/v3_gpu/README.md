# V3 — GPU (pendiente para la entrega final del 7 dic)

Plan acordado en H0 y H1:

1. **Kernel CUDA ingenuo**: un hilo por elemento `C[i][j]` (malla 2D de bloques de 16×16 o 32×32 hilos).
2. **Kernel CUDA con tiling en memoria compartida**: cada bloque de hilos carga trozos `TILE×TILE` de A y B en `__shared__` y los reutiliza. Es la misma idea que `matmul_blocked` de V1, pero aquí la "caché" la administra el programador.
3. **cuBLAS**: `cublasSgemm`. Ojo: cuBLAS usa orden por columnas (*column-major*). Para matrices por filas se calcula `Cᵀ = Bᵀ·Aᵀ`, es decir, se llama con B y A intercambiadas y sin transponer.
4. Medición con `cudaEvent` (≥ 5 repeticiones), separando el tiempo del kernel del tiempo de copia host↔device (`cudaMemcpy`). Esta copia es la parte "serial" relevante para Amdahl en GPU.
5. Verificación: el resultado de cada kernel se compara contra `matmul_reference` (error relativo < 1e-4).
6. Plataforma: Google Colab (T4) o Kaggle (P100/T4). Se reporta el modelo de la GPU con `nvidia-smi`.

Archivos previstos: `matmul_cuda.cu`, `bench_cuda.cu`, `Makefile` (`nvcc -O3 -arch=sm_75 -lcublas`) y `colab_v3.ipynb`.
