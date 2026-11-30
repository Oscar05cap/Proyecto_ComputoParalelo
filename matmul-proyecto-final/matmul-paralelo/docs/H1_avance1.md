# H1 — Avance 1: V1 secuencial, diseño con Foster y perfilado

**Cómputo Paralelo · Grupo 6BM1 · ESCOM-IPN · 27/1**
**Tema 4:** Multiplicación de matrices como núcleo del deep learning.
**Equipo:** [Integrante 1] · [Integrante 2] · [Integrante 3]

> **Nota (29 nov):** este documento es el avance tal como se entregó. Sus cifras corresponden a la corrida del 24 nov, archivada en `results/archive_h2_nov24/`, y sus figuras están en `docs/figs_h2/`. Después se activó la contracción a FMA (`-ffp-contract=fast`, +16 %; ver `results/fma_ab.txt`) y se volvió a medir todo. Las cifras finales están en el reporte final.

> Todas las cifras de este documento se generaron con `scripts/profile_h1.sh`, `scripts/run_h1.sh` y `scripts/analyze.py`. Las tablas completas están en `results/archive_h2_nov24/h1_summary.md` y los datos crudos en `results/archive_h2_nov24/raw/`.
> **Hardware:** máquina virtual con 2 vCPU Intel Xeon @ 2.1 GHz (AVX-512), L1d 48 KiB y L2 2 MiB por núcleo, L3 compartida de 260 MiB y 7.8 GiB de RAM. GCC 13.3 con `-O3 -march=native`.

## 1. Resumen

La V1 son tres versiones secuenciales que hacen **exactamente las mismas 2N³ operaciones** y solo difieren en el orden en que recorren la memoria. Con N = 2048, la versión por bloques es **53× más rápida** que la ingenua de libro (0.74 s contra 39.7 s). El perfilado muestra que el 99–100 % del tiempo está en el núcleo de la multiplicación, que la versión ingenua falla en la caché L1 en prácticamente cada acceso a B, y que con N potencia de 2 además falla en la L2 por conflictos de asociatividad. Estos resultados dicen qué paralelizar en la V2 y qué cuidar (la localidad de la caché) para que el paralelismo rinda.

## 2. Implementación de la V1

Las tres funciones están en `src/matmul_seq.c` y calculan `C[M×N] = A[M×K]·B[K×N]` en FP32, con matrices guardadas por filas (*row-major*) y alineadas a 64 bytes.

| Versión | Orden | Idea | Ciclo interno |
|---|---|---|---|
| **V1a** ingenua | i-j-k | `C[i][j] = Σ_k A[i][k]·B[k][j]` | recorre B **por columnas**: salto de N·4 bytes |
| **V1b** intercambio | i-k-j | `C[i][:] += A[i][k]·B[k][:]` | recorre B y C **por filas**: contiguo y vectorizable |
| **V1c** por bloques | ii-jj-kk + i-k-j | divide C, A y B en bloques `bs×bs` que caben en caché | igual que V1b, dentro del bloque |

```c
/* V1c: se fija un bloque de salida C[ii,jj] y se le acumulan A[ii,kk]·B[kk,jj] */
for (ii = 0; ii < M; ii += bs)
  for (jj = 0; jj < N; jj += bs) {
    poner_en_cero(C[ii:ii+bs, jj:jj+bs]);
    for (kk = 0; kk < K; kk += bs)
      block_kernel(A, B, C, ..., ii, kk, jj);   /* i-k-j dentro del bloque */
  }
```

Decisiones de diseño:

* **FP32**, porque es la precisión con la que entrenan los frameworks y la que usaremos con `cublasSgemm` en la V3.
* **`restrict`** en todos los punteros, para que el compilador sepa que A, B y C no se traslapan y pueda vectorizar el ciclo interno (AVX-512: 16 floats por instrucción).
* **Bloques que no dividen a N**: los bordes se manejan con `MIN(ii + bs, M)`. Se prueban formas como 257×190×131 y el caso 1×1×1.
* El orden ii-jj-kk deja el bloque de C en caché mientras se acumula, y es el mismo orden que usará la V2. Así la V2 con 1 hilo ejecuta las mismas operaciones en el mismo orden que la V1.

**Verificación.** `make test` compara cada versión contra una referencia que acumula en `double`. El error relativo por norma es de 10⁻⁶ a 10⁻⁷ en todos los casos (tolerancia: 10⁻⁴). `bench --check` repite esa verificación en cada medición.

## 3. Diseño de la versión paralela con el método de Foster

```
             A (M×K)          B (K×N)                 C (M×N)
          ┌───────────┐   ┌───────────┐          ┌─────┬─────┬─────┐
  fila i →│███████████│ × │   █       │  =       │ t00 │ t01 │ t02 │  t = tarea:
          │           │   │   █ col j │          ├─────┼─────┼─────┤  un bloque bs×bs de C
          └───────────┘   └───────────┘          │ t10 │ t11 │ t12 │  (o una fila de C)
       solo lectura,       solo lectura,         └─────┴─────┴─────┘
       compartida          compartida            cada tarea escribe SOLO su bloque
```

**Particionamiento (descomposición de dominio sobre la salida).** La tarea más fina es calcular un elemento `C[i][j]`, que es el producto punto de la fila *i* de A con la columna *j* de B. Hay N² tareas independientes (≈ 4.2 millones con N = 2048), todas del mismo tamaño (2K flops). Es mucho más que el número de procesadores y no hay dependencias entre ellas, así que cumple la lista de verificación de Foster. Descartamos partir la dimensión k (la de la suma), porque varias tareas escribirían el mismo `C[i][j]` y harían falta reducciones o candados.

**Comunicación.** Cada tarea lee una fila de A y una columna de B y escribe un solo elemento de C. En memoria compartida no hay comunicación explícita: A y B son de **solo lectura** y las comparten todos los hilos. Tampoco hay escrituras concurrentes, porque cada `C[i][j]` pertenece a una única tarea. La comunicación es local, estructurada y estática, y no se necesita sincronización salvo la barrera implícita al final del `parallel for`. En la V3 (GPU), la "comunicación" es la copia host→device de A y B y device→host de C.

**Aglomeración.** Una tarea de un solo elemento es demasiado pequeña (y además desperdicia la caché: cada tarea volvería a leer su columna de B). Agrupamos así:

| Variante | Tarea aglomerada | Nº de tareas (N = 2048) | Por qué |
|---|---|---|---|
| V2a, V2b | una fila completa de C | 2048 | sencillo; las filas de A se leen una sola vez |
| V2c | un bloque `bs×bs` de C | (2048/128)² = 256 | el bloque de C y los bloques de A y B que lo alimentan se reutilizan desde la caché: más cómputo por byte traído de memoria |
| V3 | un *tile* de 16×16 o 32×32 hilos CUDA | (2048/32)² = 4096 bloques | mismo principio, con memoria compartida de la GPU |

La aglomeración por bloques es la que aumenta la **intensidad aritmética**: con bloques de `bs×bs`, cada elemento de B traído a caché se usa bs veces en lugar de una.

**Mapeo.** Todas las tareas aglomeradas tienen el mismo trabajo, así que un reparto **estático** (`schedule(static)`) equilibra la carga sin el costo de un planificador dinámico. En la V2c se usa `collapse(2)` sobre (ii, jj) para que haya suficientes tareas para muchos núcleos: con N = 2048 y bs = 128 hay 256 bloques, que alcanzan para 32 hilos con 8 bloques cada uno. Los hilos se fijan a núcleos (`OMP_PROC_BIND=close`). En la GPU, el *hardware* asigna los bloques CUDA a los multiprocesadores (SM).

**Grafo de dependencias.** Es un grafo plano: N² tareas sin aristas entre ellas, más una barrera final. El trabajo total es W = 2N³ y la ruta crítica con tareas-fila es de 2N² operaciones (una fila completa). El paralelismo disponible W/ruta crítica = N, mucho mayor que cualquier número de núcleos de CPU.

## 4. Perfilado de la línea base: ¿dónde se va el tiempo?

### 4.1 gprof: el tiempo está en el núcleo

`make profile` compila con `-pg -fno-inline`. Corrida con N = 1024 (`results/archive_h2_nov24/profile/gprof_*.txt`):

| Versión | Función caliente | % de las muestras de gprof | Inicialización medida con `t_setup` |
|---|---|---:|---:|
| Ingenua i-j-k | `naive_rows` | 100 % (4.21 s) | 0.01 s (0.3 %) |
| Ingenua i-k-j | `ikj_rows` | 100 % (0.15 s) | 0.01 s (7 %) |
| Por bloques | `block_kernel` (512 llamadas = (1024/128)³) | 100 % (0.08 s) | 0.01 s (10 %) |

gprof muestrea cada 10 ms, así que no alcanza a ver la inicialización (10–40 ms). Por eso el programa la mide aparte con su propio cronómetro (`t_setup`, columna derecha; los porcentajes usan los tiempos de la sección 5).

Conclusión: **el núcleo de la multiplicación es el único punto caliente**, y eso es lo que paraleliza la V2. La inicialización de A y B (reserva de memoria y llenado con números aleatorios) es serial y tarda lo mismo en todas las versiones (≈ 10 ms con N = 1024 y ≈ 42 ms con N = 2048). Su **peso relativo crece conforme el núcleo se vuelve más rápido**: es despreciable frente a la ingenua, pero es el 5 % del programa con la versión por bloques y N = 2048, y el 22 % con N = 512. Esa es la fracción serial *f* que limita el speedup según Amdahl (sección 5 de H2).

### 4.2 Cachegrind: fallos de caché por versión

`valgrind --tool=cachegrind --cache-sim=yes` con N = 512 (binario AVX2, porque Valgrind no emula AVX-512):

| Versión | Accesos a datos | Fallos L1d | Tasa de fallos L1d | Fallos por multiplicación-suma |
|---|---:|---:|---:|---:|
| Ingenua i-j-k | 207 M | 134.6 M | 65.0 % | **1.00** |
| Ingenua i-k-j | 39.7 M | 8.52 M | 21.5 % | 0.063 (= 1/16) |
| Por bloques (bs = 128) | 44.6 M | 8.64 M | 19.4 % | 0.064 |

Hay N³ = 134.2 M multiplicaciones-suma, y la ingenua tiene **134.6 M fallos de L1: uno por cada operación**. El ciclo interno salta N·4 = 2 KiB entre lecturas de B, así que cada lectura cae en una línea de caché distinta y no aprovecha los otros 15 floats de la línea. Con i-k-j el ciclo interno es contiguo: hay un fallo cada 16 floats (una línea de 64 bytes), 16 veces menos. Además se vectoriza, por eso hay 5 veces menos accesos.

Con N = 512, B ocupa 1 MiB y cabe completa en la L2 (2 MiB), así que la versión por bloques todavía no gana sobre i-k-j (28.3 contra 30.1 GFLOP/s). La diferencia aparece cuando B ya no cabe en L2: desde N = 768 (B = 2.25 MiB), i-k-j cae a 15–21 GFLOP/s mientras la versión por bloques se mantiene en 23–26 GFLOP/s (sección 5).

### 4.3 Hallazgo: N potencia de 2 castiga a la ingenua por conflictos en la L2

Al medir notamos que la ingenua tarda **4.30 s con N = 1024 pero solo 0.80 s con N = 1000 y 0.96 s con N = 1048**, aunque N = 1024 tiene apenas 7 % más operaciones que N = 1000.

![Potencias de 2](figs_h2/h1_alias.png)

Cachegrind solo modela la L1 y el último nivel (aquí la L3 de 260 MiB, donde todo cabe), así que lo corrimos otra vez simulando la L2 real como último nivel (`--LL=2097152,16,64`: 2 MiB, 16 vías, líneas de 64 B):

| Ingenua | Fallos L1d | Fallos L2 | Fallos L2 / fallos L1 |
|---|---:|---:|---:|
| N = 1000 | 1 064 M | 63 M | 6 % |
| N = 1024 | 1 076 M | **1 076 M** | **100 %** |

**Explicación.** La L2 tiene 2048 conjuntos (2 MiB / 64 B / 16 vías). Una columna de B son N líneas separadas por N·4 bytes. Con N = 1024 la separación es exactamente 4096 B = 64 líneas, así que la columna solo usa 2048/64 = **32 conjuntos × 16 vías = 512 líneas**, pero necesita 1024. Las líneas se expulsan entre sí antes de que la iteración `j+1` (que usa la misma línea) las reutilice. Con N = 1000 la separación no es potencia de 2: la columna se reparte entre muchos conjuntos, cabe completa en L2 y cada línea se aprovecha 16 veces. Las versiones i-k-j y por bloques recorren B por filas y no sufren este problema (13.9 y 25.0 GFLOP/s con N = 1024).

Es una lección práctica para deep learning: por eso las bibliotecas rellenan (*padding*) las dimensiones de las matrices, o empaquetan los bloques en memoria contigua antes de multiplicarlos.

## 5. Resultados de la línea base

![Rendimiento V1](figs_h2/h1_gflops_vs_n.png)

| N | Ingenua i-j-k | Ingenua i-k-j | Por bloques (bs = 128) | Bloques vs ingenua |
|---:|---:|---:|---:|---:|
| 256 | 0.0241 s · 1.4 GFLOP/s | 0.0013 s · 25.3 | 0.0015 s · 23.6 | 17× |
| 512 | 0.163 s · 1.7 | 0.0089 s · 30.1 | 0.0095 s · 28.3 | 17× |
| 1024 | 4.42 s · 0.5 | 0.139 s · 15.5 | 0.086 s · 24.9 | 51× |
| 2048 | 39.7 s · 0.4 | 1.09 s · 15.7 | 0.744 s · 23.1 | **53×** |

(5 repeticiones; las desviaciones estándar están en `results/archive_h2_nov24/h1_summary.md` y son ≤ 6 % del promedio, salvo en N = 256, donde los tiempos son de ~1 ms y llegan al 15 %.)

### Elección del tamaño de bloque

![Tamaño de bloque](figs_h2/h1_block_size.png)

Bloques chicos (16–32) desperdician el ciclo interno vectorizado: con AVX-512, un renglón de 16 floats es una sola instrucción, y el costo de los ciclos externos domina. Bloques muy grandes (256 con N = 2048) ya no caben en L2. El máximo está entre bs = 192 y 256 (24.5–27.3 GFLOP/s), pero el rendimiento varía poco desde bs = 96. Elegimos **bs = 128** como compromiso: con N = 2048 queda a 6 % del mejor (23.0 contra 24.5 GFLOP/s); con N = 1024 la diferencia es mayor en el barrido (23.6 contra 27.3, aunque con mucha variación: ±0.02 s), y en la línea base dio 24.9. Lo preferimos a bs = 192 porque divide exactamente a las potencias de 2 (sin bloques de borde angostos) y porque un bloque de B (64 KiB) más uno de C (64 KiB) caben con holgura en los 2 MiB de L2. En la máquina del equipo hay que repetir este barrido, porque el óptimo depende del tamaño de su L2.

## 6. Conclusiones para la V2

1. **Qué paralelizar:** el núcleo (`naive_rows`, `ikj_rows`, `block_kernel`), que es casi todo el tiempo (90–99.8 % con N = 1024). Las tareas son independientes, así que basta con repartir filas o bloques de C, sin candados.
2. **Qué cuidar:** el acceso a memoria importa más que el número de núcleos. La versión ingenua secuencial es 53× más lenta que la versión por bloques. Paralelizar la ingenua con, por ejemplo, 8 núcleos seguiría siendo varias veces más lento que la versión por bloques en un solo núcleo.
3. **Qué limita el speedup:** la inicialización serial (5–22 % del programa con la versión por bloques). Para la V2 la mantenemos serial para medir su efecto con Amdahl. Paralelizarla (*first-touch*) es una mejora pendiente.
4. **Riesgo identificado:** varios hilos comparten la L3 y el ancho de banda a memoria. La versión por bloques, que reutiliza datos desde la L2 privada de cada núcleo, debería escalar mejor que las que leen B completa en cada fila.
