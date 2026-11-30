# H2 — Avance 2: V2 con OpenMP, speedup y eficiencia

**Cómputo Paralelo · Grupo 6BM1 · ESCOM-IPN · 27/1**
**Tema 4:** Multiplicación de matrices como núcleo del deep learning.
**Equipo:** [Integrante 1] · [Integrante 2] · [Integrante 3]

> **Nota (29 nov):** este documento es el avance tal como se entregó. Sus cifras corresponden a la corrida del 24 nov, archivada en `results/archive_h2_nov24/`, y sus figuras están en `docs/figs_h2/`. Después se activó la contracción a FMA (`-ffp-contract=fast`, +16 %; ver `results/fma_ab.txt`) y se volvió a medir todo. Las cifras finales están en el reporte final.

> Cifras generadas con `scripts/run_h2.sh` y `scripts/analyze.py`. La tabla completa (todas las versiones, tamaños y hilos, con desviaciones) está en `results/archive_h2_nov24/h2_summary.md`, y los datos crudos en `results/archive_h2_nov24/raw/h2_*.csv`.

## 1. Resumen

La V2 reparte las filas o bloques de la matriz de salida C entre hilos de OpenMP. Las tres variantes dan **resultados idénticos bit a bit** a la V1 con 1 a 8 hilos. Con 2 núcleos, la versión por bloques alcanza un **speedup de 1.82–1.95 (eficiencia de 0.91–0.98)** y llega a 41–55 GFLOP/s. Con N = 2048 calcula la multiplicación en 0.43 s, **93 veces más rápido** que la ingenua secuencial de H1 (39.7 s). Las leyes de Amdahl y Gustafson explican bien los resultados con la fracción serial medida (la inicialización de A y B). Encontramos además un speedup **superlineal** reproducible en las versiones ingenuas y un caso de rendimiento en el que OpenMP le impedía al compilador vectorizar bien, que corregimos.

**Limitación importante:** estas mediciones son de una máquina virtual con **2 núcleos**. Sirven para validar la V2, las métricas y los scripts, pero no alcanzan para estudiar cómo cambia la eficiencia con muchos hilos. Para el reporte final repetiremos `run_h2.sh` en la computadora del equipo con [8–16] núcleos (sección 7).

## 2. Implementación de la V2 (`src/matmul_omp.c`)

Siguiendo el diseño con Foster de H1, cada hilo es dueño de un conjunto de filas o bloques de C. A y B son compartidas y de solo lectura, así que **no hay condiciones de carrera, candados ni reducciones**.

```c
/* V2a / V2b: filas de C repartidas entre hilos */
#pragma omp parallel for schedule(static)
for (int i = 0; i < M; ++i)
    ikj_rows(A, B, C, N, K, i, i + 1);          /* el MISMO núcleo que usa la V1 */

/* V2c: bloques de salida (ii, jj) repartidos entre hilos */
#pragma omp parallel for collapse(2) schedule(static)
for (int ii = 0; ii < M; ii += bs)
    for (int jj = 0; jj < N; jj += bs) {
        poner_en_cero_bloque(C, ii, jj);         /* first touch del hilo dueño */
        for (int kk = 0; kk < K; kk += bs)       /* kk NO se paraleliza */
            block_kernel(A, B, C, N, K, ii, ..., kk, ..., jj, ...);
    }
```

Decisiones y por qué:

| Decisión | Razón |
|---|---|
| Paralelizar (ii, jj) y **no** kk | Bloques con distinto kk escriben el mismo bloque de C: paralelizar kk requeriría una reducción y rompería la independencia. |
| `collapse(2)` en V2c | Con N = 2048 y bs = 128 hay solo 16 valores de ii, pero 256 pares (ii, jj). Con más de 16 hilos, paralelizar solo ii dejaría hilos ociosos. |
| `schedule(static)` | Todas las tareas hacen el mismo trabajo. Un reparto dinámico solo agregaría costo de planificación. |
| Cada hilo pone en cero su propio bloque | La escritura queda en la caché del núcleo que lo va a usar (y en su nodo NUMA en máquinas con varios sockets). |
| Reutilizar los núcleos de la V1 | V1 y V2 ejecutan el mismo código por elemento; OpenMP solo reparte rangos. Ver el hallazgo de abajo. |
| `OMP_PROC_BIND=close`, `OMP_PLACES=cores` | Evita que el sistema operativo mueva los hilos de núcleo durante la medición. |

**Hallazgo: OpenMP le quitaba al compilador la información de `restrict`.** En la primera versión copiamos los ciclos de la V1 dentro del `#pragma omp parallel for`. Con 1 hilo, `omp_ikj` resultó **18–22 % más lenta** que `ikj` (1.25 s contra 1.03 s con N = 2048). El reporte de vectorización (`gcc -fopt-info-vec`) mostró la causa: *"loop versioned for vectorization because of possible aliasing"*. Al crear la región paralela, gcc pasa los punteros a una función interna (*outlined*) y pierde los calificadores `restrict`, así que agrega una comprobación de traslape en tiempo de ejecución y un camino más lento. Llamar desde la región paralela a los mismos núcleos de la V1 (`naive_rows`, `ikj_rows`, `block_kernel`), que tienen `restrict` en sus parámetros, lo corrigió. Ahora la V2 con 1 hilo tarda lo mismo que la V1 (S(1) = 0.96–1.10, dentro del ruido).

### Corrección

`make test` comprueba, para 8 formas de matriz (incluidas 1×1×1, 65×63×67 y 257×190×131, que no son múltiplos del bloque) y 5 tamaños de bloque:

* que cada versión V1 coincide con la referencia en `double` (error < 10⁻⁴), y
* que **cada versión V2 con 1, 2, …, 8 hilos es idéntica bit a bit a su versión V1** (`memcmp`).

La igualdad exacta se cumple porque cada `C[i][j]` lo calcula un solo hilo con las sumas en el mismo orden: paralelizar no cambia la aritmética de punto flotante. Además, `bench --check` verificó todas las corridas de esta sección (error relativo ≤ 1.9·10⁻⁶).

## 3. Metodología experimental

* **Hardware:** VM con 2 vCPU Intel Xeon @ 2.1 GHz (AVX-512), 1 hilo por núcleo, L1d 48 KiB y L2 2 MiB por núcleo, L3 260 MiB compartida, 7.8 GiB de RAM, 1 nodo NUMA (`results/hardware.txt`). Compilador GCC 13.3, `-O3 -march=native -fopenmp`.
* **Repeticiones:** 5 por configuración, después de 1 corrida de calentamiento. Se reporta promedio ± desviación estándar.
* **Qué se cronometra:** solo la multiplicación, con `clock_gettime(CLOCK_MONOTONIC)`. La reserva e inicialización de A y B se mide aparte (`t_setup`) y es la parte serial del programa.
* **Hilos:** p = 1, 2 y, para ilustrar la sobresuscripción, p = 4 (más hilos que núcleos; marcado con † y excluido de Karp-Flatt y Amdahl).
* **Tamaños:** N = 512, 1024 y 2048 (la ingenua solo hasta 1024, porque con 2048 tarda 40 s por repetición). bs = 128 (elegido en H1).
* **Referencia T₁:** el tiempo de la **V1 secuencial equivalente** (`ikj` para `omp_ikj`, etc.), medido en la misma corrida. No se usa la V2 con 1 hilo, para no esconder la sobrecarga de OpenMP.
* **Métricas:** S(p) = T₁/Tₚ, E(p) = S/p, Karp-Flatt e = (1/S − 1/p)/(1 − 1/p). La incertidumbre de S se propaga desde las desviaciones de T₁ y Tₚ.

## 4. Resultados: escalamiento fuerte

![Speedup](figs_h2/h2_speedup.png)

![Eficiencia](figs_h2/h2_efficiency.png)

Resultados con p = 2 (la tabla completa, con p = 1 y p = 4, está en `results/archive_h2_nov24/h2_summary.md`):

| Versión | N | T₁ V1 (s) | T₂ V2 (s) | GFLOP/s | Speedup S | Eficiencia E | Karp-Flatt e |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ingenua i-j-k | 512 | 0.156 | 0.0816 | 3.3 | 1.91 ± 0.19 | 0.96 | +0.046 |
| Ingenua i-j-k | 1024 | 4.01 | 1.536 | 1.4 | **2.61 ± 0.18** | **1.31** | −0.235 |
| Ingenua i-k-j | 512 | 0.0106 | 0.0061 | 46.0 | 1.73 ± 0.57 | 0.87 | +0.155 |
| Ingenua i-k-j | 1024 | 0.154 | 0.0657 | 32.7 | **2.35 ± 0.08** | **1.18** | −0.150 |
| Ingenua i-k-j | 2048 | 1.09 | 0.579 | 29.8 | 1.88 ± 0.17 | 0.94 | +0.065 |
| Por bloques | 512 | 0.0095 | 0.0049 | **54.9** | 1.95 ± 0.05 | 0.98 | +0.025 |
| Por bloques | 1024 | 0.0853 | 0.0459 | 47.6 | 1.86 ± 0.30 | 0.93 | +0.075 |
| Por bloques | 2048 | 0.781 | 0.429 | 40.8 | 1.82 ± 0.30 | 0.91 | +0.097 |

Lo que muestran los datos:

1. **La versión por bloques escala de forma consistente** (E = 0.91–0.98) y es la más rápida en términos absolutos. Su Karp-Flatt es pequeño y positivo (0.03–0.10): hay una pequeña parte que no se reparte (sobrecarga de crear el equipo de hilos, la barrera final y la competencia por la L3 y la memoria) y crece un poco con N, cuando los bloques de A y B que cada hilo trae de L3 ocupan más.
2. **Paralelizar no compensa un mal acceso a memoria.** La ingenua con 2 hilos (1.4 GFLOP/s con N = 1024) sigue siendo 34× más lenta que la versión por bloques con 2 hilos (47.6 GFLOP/s).
3. **Sobresuscripción (p = 4 con 2 núcleos):** no mejora nada. El speedup se queda igual (bloques N = 2048: 1.95 con p = 4 contra 1.82 con p = 2, dentro del ruido) y la eficiencia cae a la mitad (0.45–0.68), porque 4 hilos se turnan en 2 núcleos.
4. **Ruido de la VM:** la máquina es compartida en la nube. Algunas configuraciones tienen desviaciones de ±15–33 % en S (por ejemplo, i-k-j con N = 512, donde Tₚ ≈ 5 ms). Con más repeticiones (`REPS=10`) y en una máquina dedicada las barras deberían reducirse.

### Speedup superlineal (S > p)

Con N = 1024, la ingenua i-j-k obtiene S = 2.61 y la i-k-j S = 2.35 con solo 2 hilos (E > 1, Karp-Flatt negativo). Como no es lo esperado, lo repetimos en rondas alternadas (`results/archive_h2_nov24/superlineal_replicas.txt`) y en la corrida independiente de la sección 6:

| Versión | N | Speedup con p = 2 en distintas corridas |
|---|---:|---|
| Ingenua i-j-k | 1024 | 2.61 · 2.94 · 2.77 · 3.00 |
| Ingenua i-k-j | 1000 | 2.44 · 2.62 · 2.09 |
| Ingenua i-k-j | 1024 | 2.35 · 1.98 · 2.22 · 2.23 |
| Por bloques | 512–2048 | siempre 1.82–1.95 |

Es reproducible, y solo aparece en las versiones que **leen B completa (4 MiB con N = 1024) en cada fila**, algo que no cabe en la L2 de 2 MiB y se sirve desde la L3 compartida. La versión por bloques, que reutiliza sus datos desde la L2 privada, nunca lo muestra. **Nuestra hipótesis** es la compartición constructiva en la L3: con `schedule(static)`, los dos hilos recorren las mismas filas (i-k-j) o columnas (i-j-k) de B casi al mismo tiempo, así que las líneas que trae un hilo las encuentra el otro ya cargadas, y cada hilo espera menos a la memoria que el programa con un solo hilo. No pudimos confirmarlo porque la VM no expone contadores de *hardware* (`perf` no está disponible). Lo verificaremos en la máquina del equipo con `perf stat -e LLC-loads,LLC-load-misses` para 1 y 2 hilos.

## 5. Análisis con las leyes de rendimiento

### Ley de Amdahl

La fracción serial **f** es la parte del programa que no se paraleliza: reservar e inicializar A y B, medida como f = T_setup / (T_setup + T₁). Amdahl predice el speedup del **programa completo** como S_A(p) = 1 / (f + (1 − f)/p). Lo comparamos con el speedup medido del programa completo, S_prog = (T_setup + T₁) / (T_setup + Tₚ):

| Versión | N | f | S_A(2) predicho | S_prog(2) medido | Límite 1/f (p → ∞) |
|---|---:|---:|---:|---:|---:|
| Por bloques | 512 | 0.222 | 1.64 | 1.69 | 4.5 |
| Por bloques | 1024 | 0.109 | 1.80 | 1.72 | 9.2 |
| Por bloques | 2048 | 0.052 | 1.90 | 1.75 | 19.2 |
| Ingenua i-k-j | 2048 | 0.037 | 1.93 | 1.82 | 26.9 |
| Ingenua i-j-k | 1024 | 0.003 | 1.99 | 2.60 | 370 |

* Para la versión por bloques, Amdahl acierta con un error de ±0.15. La diferencia que queda (medido < predicho con N grande) es la sobrecarga que Amdahl no modela y que Karp-Flatt sí capta (sección siguiente).
* **Paradoja útil:** entre más rápido es el núcleo, mayor es f y menor el speedup máximo. La ingenua casi no tiene parte serial (f = 0.3 %) porque es muy lenta, no porque esté mejor diseñada. Con la versión por bloques y N = 2048, aunque tuviéramos infinitos núcleos el programa no pasaría de 19×. Predicción para la máquina del equipo: con 8 núcleos, S_A = 5.9, y con 16, S_A = 9.0.
* **Mejora identificada:** paralelizar la inicialización (cada hilo llena sus propias filas de A y B) bajaría f. En deep learning pasa lo mismo con la carga de datos: si el *dataloader* es serial, la GPU espera. En la V3, el papel de f lo tendrán las copias `cudaMemcpy` entre CPU y GPU.

### Métrica de Karp-Flatt

e = (1/S − 1/p)/(1 − 1/p) estima la fracción serial **a partir del speedup medido del núcleo**, que no incluye la inicialización. Por eso mide solo las pérdidas del propio paralelismo: crear hilos, la barrera, el desbalance y la competencia por la caché o la memoria.

* **Por bloques:** e = 0.025 / 0.075 / 0.097 para N = 512 / 1024 / 2048. Es pequeño, pero crece con N. Esto apunta a la competencia por recursos compartidos (L3 y ancho de banda) más que a una parte serial fija, que debería ser constante o bajar con N.
* **Ingenua i-j-k e i-k-j con N = 1024:** e < 0. Un Karp-Flatt negativo es la firma del speedup superlineal de la sección 4.
* **Limitación:** con p = 2 hay un solo valor de e por configuración. La utilidad principal de Karp-Flatt es ver **cómo cambia e con p**: si se mantiene constante, el límite es una parte serial; si crece con p, es sobrecarga de paralelización. Esto es lo primero que haremos con los núcleos de la máquina del equipo.

### Ley de Gustafson-Barsis (escalamiento débil)

![Escalamiento débil](figs_h2/h2_weak.png)

Aquí el problema crece con los hilos para mantener constante el trabajo por hilo: N(p) ≈ 1024·p^(1/3), redondeado a un múltiplo de bs (N = 1024 con p = 1 y N = 1280 con p = 2). Gustafson predice un speedup escalado S_G(p) = p − f·(p − 1).

| p | N(p) | T V1 (s) | T V2 (s) | Speedup escalado medido | S_G (Gustafson) | Eficiencia débil |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 0.100 | 0.089 | 1.13 | 1.00 | 1.00 |
| 2 | 1280 | 0.168 | 0.087 | **1.93** | 1.84 | **0.99** |

Con el doble de trabajo y el doble de núcleos, el tiempo de la V2 se mantuvo constante (0.089 s → 0.087 s): la eficiencia débil es 0.99. El speedup escalado medido (1.93) supera ligeramente al de Gustafson (1.84), porque la f usada en la fórmula incluye la inicialización y el speedup medido es solo del núcleo. Esto confirma lo que dice Gustafson: **para problemas grandes, como las capas de las redes neuronales actuales, el paralelismo escala mucho mejor de lo que sugiere Amdahl con un tamaño fijo**. (Con p = 4 y N = 1664, el resultado de 1.92 solo refleja que hay 2 núcleos.)

## 6. Efecto de N potencia de 2 con hilos

La corrida `h2_alias` repite la comparación de H1 con hilos: la ingenua con N = 1000 escala de forma lineal (S = 2.11, E = 1.06), mientras que con N = 1024 es superlineal (S = 2.94). Los conflictos de L2 que la hacen 5 veces más lenta en secuencial (H1, sección 4.3) también la hacen especialmente sensible a lo que pasa en la L3 compartida, lo que es consistente con la hipótesis de la sección 4.

## 7. Conclusiones y siguientes pasos

1. **V2 terminada y correcta:** tres variantes OpenMP, idénticas bit a bit a la V1 con cualquier número de hilos, sin candados ni condiciones de carrera.
2. **La versión por bloques es la base correcta para paralelizar:** es la más rápida (hasta 55 GFLOP/s con 2 núcleos) y la que escala de forma más predecible (E ≥ 0.91). Respecto a la ingenua secuencial, la mejora total con N = 2048 es de 93×: unas 53× por usar bien la caché y unas 1.8× por usar 2 núcleos.
3. **Amdahl:** la inicialización serial, pequeña en tiempo absoluto (42 ms), limita el speedup máximo a 19× con N = 2048. Es la primera mejora pendiente para la V2.
4. **Pendiente para la entrega final (7 dic):**
   * Repetir `REPS=10 ./scripts/run_h2.sh` en la computadora del equipo con todos sus núcleos para obtener curvas de S, E y Karp-Flatt con varios valores de p, y volver a elegir bs con `run_h1.sh`.
   * Verificar la hipótesis de la superlinealidad con `perf stat`.
   * Paralelizar la inicialización y medir cuánto baja f.
   * V3: kernel CUDA con *tiling* en memoria compartida y comparación contra `cublasSgemm` en Colab (plan en `v3_gpu/README.md`).
   * Puntos extra: modelo *roofline* (intensidad aritmética de cada versión contra el pico de cómputo y de ancho de banda de la CPU y la GPU).

## Uso de IA

[Completar: herramientas usadas y para qué. Ejemplo: "Usamos Claude (Anthropic) para generar el esqueleto del código C, los scripts de medición y análisis y el borrador de este documento. El equipo ejecutó y revisó todos los experimentos, verificó las explicaciones y modificó …"]

## Contribución individual en este hito

| Integrante | Aportación | Commits |
|---|---|---|
| [Integrante 1] | | |
| [Integrante 2] | | |
| [Integrante 3] | | |
