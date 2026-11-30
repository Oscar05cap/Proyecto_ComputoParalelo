# Multiplicación de matrices como núcleo del deep learning

**Proyecto integrador · Cómputo Paralelo 6BM1 · ESCOM-IPN · Semestre 27/1**
Tema 4: ingenua → por bloques (caché) → OpenMP → comparación contra cuBLAS.

**Equipo:** [Integrante 1] · [Integrante 2] · [Integrante 3]

Calculamos `C = A·B` en FP32 (la operación GEMM que domina el entrenamiento y la inferencia de redes neuronales) y medimos cuánto y por qué mejora cada versión.

| Versión               | Qué hace                                                                                            | Archivo            | Estado                 |
| --------------------- | --------------------------------------------------------------------------------------------------- | ------------------ | ---------------------- |
| **V1a** Ingenua i-j-k | Triple ciclo de libro; recorre B por columnas                                                       | `src/matmul_seq.c` | H1                     |
| **V1b** Ingenua i-k-j | Intercambio de ciclos; recorre B y C por filas, se vectoriza                                        | `src/matmul_seq.c` | H1                     |
| **V1c** Por bloques   | *Tiling* ii-jj-kk con bloques de `bs×bs` para caché                                                 | `src/matmul_seq.c` | H1                     |
| **V2a/b/c** OpenMP    | Las tres anteriores con filas o bloques de C repartidos entre hilos                                 | `src/matmul_omp.c` | H2                     |
| **V3** GPU            | Kernels CUDA (ingenuo, *tiling* 16/32 en memoria compartida, *tiling* + registros) vs `cublasSgemm` | `v3_gpu/`          | Final (medir en Colab) |

## Estructura

```
include/matmul.h          interfaz común de todas las versiones
src/matmul_seq.c          V1 (y los núcleos que reutiliza V2)
src/matmul_omp.c          V2 OpenMP
src/utils.c               memoria alineada, datos aleatorios con semilla, referencia en double, cronómetro
src/bench.c               programa de medición (CSV)
src/cpu_peak.c            techos del roofline: pico FMA y ancho de banda (DRAM y L3) medidos
tests/test_correctness.c  pruebas: V1 vs referencia y V2 == V1 bit a bit
scripts/                  run_h1.sh, profile_h1.sh, run_h2.sh, run_h3.sh (GPU), demo.sh, analyze.py
results/raw/              CSV crudos (una fila por repetición)
results/h1_summary.md     tablas H1 (generadas)
results/h2_summary.md     tablas H2 + inicialización paralela + roofline CPU (generadas)
results/h3/               mediciones de la V3 en Colab (GPU y CPU de esa misma máquina)
results/h3_summary.md     tablas V3 (generadas)
results/archive_h2_nov24/ mediciones tal como se entregaron en H1/H2 (antes de activar FMA)
results/profile/          salidas de gprof y cachegrind
results/hardware.txt      CPU, memoria y compilador usados
docs/                     H0_propuesta.md, H1_avance1.md, H2_avance2.md, figs/
v3_gpu/                   V3: kernels CUDA, cuBLAS, bench, pruebas, emulador sin GPU, notebook de Colab
```

## Requisitos (versiones con las que se probó)

| Herramienta | Versión | Para qué |
|---|---|---|
| GCC con OpenMP | 13.3.0 (OpenMP 4.5) | compilar V1 y V2 |
| GNU Make | 4.3 | compilación |
| Python | 3.13 + pandas 3.0 + matplotlib 3.11 + numpy 2.5 | tablas y gráficas |
| GNU gprof | 2.42 (binutils) | perfilado (opcional) |
| Valgrind | 3.22.0 | cachegrind (opcional) |
| CUDA Toolkit + cuBLAS | el de Google Colab (nvcc ≥ 11.6 para `-arch=native`) | V3 |

En Ubuntu/WSL: `sudo apt install build-essential valgrind python3-pip && pip install pandas matplotlib`.
En macOS, el `clang` de Apple no trae OpenMP: usa `brew install gcc libomp` y compila con `make CC=gcc-14`.

## Compilar y probar

```bash
make                   # bin/matmul_bench, bin/test_correctness, bin/cpu_peak  (gcc -O3 -march=native -ffp-contract=fast -fopenmp)
make test              # V1 contra la referencia; V2 idéntica bit a bit a V1
make -C v3_gpu test    # (con GPU) las 5 variantes de la V3 contra la referencia
make -C v3_gpu emu-test   # (sin GPU) los mismos kernels CUDA en el emulador de CPU
```

**V3 en Google Colab:** abre `v3_gpu/colab_v3.ipynb` con un entorno GPU T4 y ejecuta todas las celdas. Al final descarga `resultados_v3.zip`; descomprímelo en la raíz del repositorio y vuelve a correr `python3 scripts/analyze.py`.

**Demo para la defensa:** `./scripts/demo.sh` (pruebas + ingenua → bloques → OpenMP → CUDA → cuBLAS, en ~2 min).

## Ejecutar una medición

```bash
./bin/matmul_bench --algo blocked --n 2048 --bs 128 --reps 5 --check
./bin/matmul_bench --algo omp_blocked --n 2048 --bs 128 --threads 8 --reps 5 --check
```

Algoritmos: `naive`, `ikj`, `blocked` (V1) y `omp_naive`, `omp_ikj`, `omp_blocked` (V2).
Opciones: `--m --k` (matrices rectangulares), `--warmup W` (corridas de calentamiento, 1 por omisión), `--seed`, `--csv archivo` (agrega una fila por repetición).

## Reproducir todos los experimentos

```bash
./scripts/profile_h1.sh     # gprof + cachegrind              (~2 min)
./scripts/run_h1.sh         # línea base V1 y barrido de bs   (~10 min)
./scripts/run_h2.sh         # V2: escalamiento fuerte y débil, inicialización paralela (~10 min)
./scripts/run_h3.sh         # V3 (necesita GPU NVIDIA, p. ej. Colab)            (~10 min)
python3 scripts/analyze.py  # regenera results/*_summary.md y docs/figs/*.png
```

Variables útiles: `REPS=10`, `BS=128`, `THREADS="1 2 4 6 8 12"`, `OVERSUB=1` (agrega 2×núcleos), `SIZES="512 1024 2048"`.
Los scripts fijan `OMP_PROC_BIND=close` y `OMP_PLACES=cores` para que las mediciones sean estables. Cierra otros programas mientras miden y conecta la laptop a la corriente.

> **Importante:** los números de CPU en `results/` se midieron el 29 nov en una máquina virtual de **2 vCPU** (Intel Xeon @ 2.3 GHz, ver `results/hardware.txt`). Sirven para validar el método, pero 2 núcleos son pocos para estudiar el escalamiento. Si pueden, vuelvan a correr `run_h2.sh` en una computadora del equipo con más núcleos y regeneren las tablas con `analyze.py`. Los de GPU salen de `run_h3.sh` en Colab.

## Metodología de medición

* Cada configuración se repite **5 veces** (`REPS`) después de 1 corrida de calentamiento; se reporta promedio ± desviación estándar.
* Solo se cronometra la multiplicación (`clock_gettime(CLOCK_MONOTONIC)`). La reserva de memoria y la inicialización se miden aparte (`t_setup`), porque son la parte serial del programa para la Ley de Amdahl.
* Rendimiento: GFLOP/s = 2·N³ / tiempo / 10⁹.
* Corrección: `--check` compara contra una referencia que acumula en `double` (error relativo por norma < 10⁻⁴). `make test` además exige que cada versión OpenMP sea **idéntica bit a bit** a su versión V1 con 1 a 8 hilos.

## Documentos de avance

* [H0 — Propuesta](docs/H0_propuesta.md)
* [H1 — V1, diseño con Foster y perfilado](docs/H1_avance1.md)
* [H2 — V2 OpenMP, speedup y eficiencia](docs/H2_avance2.md)
* Reporte final: documento compartido (exportar a PDF); presentación de la defensa y guion en `docs/defensa_guion.md`

## Uso de IA

Declarado según las reglas del curso: [completar qué herramientas se usaron y para qué, por ejemplo: "Claude (Anthropic) para generar el esqueleto del código, los scripts de medición y el borrador de los documentos; el equipo revisó, ejecutó y modificó todo"]. Regla de oro: cada integrante debe poder explicar y modificar en vivo cualquier parte del código.
