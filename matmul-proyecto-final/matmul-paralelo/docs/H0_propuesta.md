# H0 — Propuesta de proyecto

**Cómputo Paralelo · Grupo 6BM1 · ESCOM-IPN · Semestre 27/1**
**Tema 4:** Multiplicación de matrices como núcleo del deep learning: ingenua → por bloques (caché) → OpenMP → comparación contra cuBLAS.

**Equipo:** [Integrante 1] · [Integrante 2] · [Integrante 3]
**Repositorio:** [URL del repositorio Git]

---

## Problema

Casi todo el cómputo de una red neuronal se reduce a multiplicar matrices (GEMM). Una capa densa calcula `Y = X·W`, donde `X` es el lote de entradas (lote × entradas) y `W` son los pesos (entradas × salidas). Las convoluciones también se convierten en una GEMM (transformación *im2col*), y la atención de los Transformers son dos GEMM (`Q·Kᵀ` y `softmax(·)·V`). Por eso las bibliotecas de deep learning delegan este cálculo a cuBLAS (GPU) o a MKL/OpenBLAS (CPU), y por eso conviene entender de dónde sale su velocidad.

Calcularemos `C = A·B` en precisión simple (FP32, la que usan los frameworks de entrenamiento) para matrices de N×N con N entre 256 y 2048 (y mayores en GPU), y mediremos cuánto mejora cada versión y por qué.

## Datos

Matrices sintéticas con valores uniformes en (−1, 1), generadas con una semilla fija (xorshift32) para que cualquiera reproduzca los mismos números. Los tamaños cubren capas reales: por ejemplo, una capa densa de 1024→1024 neuronas con un lote de 1024 muestras es exactamente una GEMM de 1024×1024×1024. También probamos tamaños que **no** son potencias de 2 (1000, 1048) y formas rectangulares, para revisar los bordes de los bloques.

## Por qué es paralelizable

* **Cada elemento `C[i][j]` es independiente**: es el producto punto de la fila `i` de A con la columna `j` de B. No hay dependencias entre elementos de salida, así que se puede repartir C entre hilos sin sincronización (paralelismo de datos).
* **Mucho cómputo por dato**: se hacen 2N³ operaciones sobre 3N² datos. La intensidad aritmética crece con N, así que, con buena reutilización de caché, el problema queda limitado por el cómputo y no por la memoria. Por eso escala bien en CPU con varios núcleos y en GPU.
* **El reto es la memoria, no la aritmética**: la versión ingenua desperdicia la caché. Ordenar los ciclos y dividir en bloques (*tiling*) es el mismo principio que usan los kernels de GPU con memoria compartida, así que el aprendizaje se traslada directamente a V3.

## Versiones que entregaremos

| Versión | Descripción | Tecnología |
|---|---|---|
| **V1** Secuencial | (a) ingenua i-j-k, (b) intercambio de ciclos i-k-j, (c) por bloques para caché. Línea base perfilada. | C11, gcc -O3 |
| **V2** Memoria compartida | Las tres variantes de V1 con las filas o bloques de C repartidos entre hilos. | OpenMP |
| **V3** GPU | Kernel CUDA propio (ingenuo y con *tiling* en memoria compartida) comparado contra `cublasSgemm`. | CUDA + cuBLAS en Google Colab |

Todas las versiones se validan contra una referencia que acumula en `double`, y las versiones paralelas deben dar **los mismos resultados que V1**.

## Métricas y plan

Tiempo (≥ 5 repeticiones, promedio ± desviación), GFLOP/s, speedup, eficiencia, Ley de Amdahl, Gustafson-Barsis y Karp-Flatt, variando hilos y tamaño. Como puntos extra, un modelo *roofline* de CPU y GPU.

| Hito | Fecha | Entregable |
|---|---|---|
| H0 | 14 sep | Esta propuesta y el repositorio con README |
| H1 | 29 oct | V1 funcionando, diseño con Foster y perfilado |
| H2 | 23 nov | V2 OpenMP y primeras métricas de speedup y eficiencia |
| Final | 7 dic | V3 (CUDA/cuBLAS) y reporte final en PDF |
| Defensa | 10 dic | Presentación de 12 min y demo en vivo |

**Reparto inicial de trabajo:** [Integrante 1] V1 y perfilado · [Integrante 2] V2 OpenMP y scripts de medición · [Integrante 3] V3 CUDA/cuBLAS y análisis. Cada quien revisa el código de otro antes de integrarlo (*pull request*).
