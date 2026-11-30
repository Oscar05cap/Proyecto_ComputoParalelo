# Defensa — guion de 12 minutos, demo en vivo y preguntas individuales

**Jueves 10 dic.** 12 min de presentación + demo, y después preguntas individuales (pueden ajustar la calificación de cada quien). Regla del curso: *si no puedes explicarlo y modificarlo en vivo, no lo entregues*.

## Reparto del tiempo

| Min | Diapositivas | Quién | Mensaje |
|---:|---|---|---|
| 0:00–1:30 | Portada, problema | [Integrante 1] | GEMM es el núcleo del deep learning; el reto es la memoria, no la aritmética |
| 1:30–3:00 | Diseño con Foster | [Integrante 1] | Descomposición de dominio sobre C: N² tareas independientes; aglomeración por bloques |
| 3:00–5:00 | V1, perfilado y hallazgos | [Integrante 1] | El orden de acceso a memoria vale 124×; potencias de 2 y conflictos de L2 |
| 5:00–7:00 | V2 OpenMP | [Integrante 2] | Speedup y eficiencia, Amdahl con la inicialización serial, Karp-Flatt, Gustafson |
| 7:00–9:00 | V3 GPU | [Integrante 3] | Cada kernel acerca a cuBLAS; las copias CPU↔GPU como nueva fracción serial |
| 9:00–10:00 | Resultados GPU, roofline y conclusiones | [Integrante 3] | Quién está limitado por memoria y quién por cómputo |
| 10:00–12:00 | **Demo en vivo** | [Integrante 2] | `./scripts/demo.sh` en Colab |

## Demo en vivo (2 min)

Preparación (antes de la defensa): abrir `v3_gpu/colab_v3.ipynb` en Colab con GPU T4, correr las celdas 1–2 (clonar y compilar) **antes** de empezar a presentar. Tener una pestaña de respaldo con el notebook ya ejecutado por si falla la red.

En vivo, una sola celda:

```bash
!./scripts/demo.sh 1024 4096
```

Qué decir mientras corre:
1. "Primero las pruebas: la V2 es idéntica bit a bit a la V1 con 1 a 8 hilos, y las 5 variantes de GPU coinciden con la referencia."
2. "CPU con N = 1024: la ingenua tarda segundos; por bloques, décimas; con OpenMP, la mitad."
3. "GPU con N = 4096: el kernel ingenuo, el de memoria compartida, el de registros y cuBLAS. Fíjense en la columna de GFLOP/s: cada optimización se acerca a cuBLAS."

**Si el profesor pide una modificación en vivo**, las más probables y dónde se hacen:
- *Cambiar el tamaño de bloque de la CPU:* `--bs 64` en la línea de comandos (no hay que recompilar).
- *Cambiar el número de hilos:* `--threads 1`.
- *Cambiar el mosaico de la GPU:* en `gpu_matmul` (`matmul_cuda.cu`) existe `k_tiled<16>` y `k_tiled<32>`; agregar `k_tiled<8>` es copiar el `case`.
- *Quitar un `__syncthreads()` y ver qué pasa:* `make -C v3_gpu test` debe fallar (o `./v3_gpu/emu_mutation_test.sh` lo demuestra sin GPU).
- *Usar `schedule(dynamic)`:* cambiar el pragma en `matmul_omp.c`; el resultado sigue siendo idéntico y el tiempo casi igual (las tareas pesan lo mismo).

## Banco de preguntas individuales (con respuesta corta)

### Problema y diseño
1. **¿Por qué la multiplicación de matrices es el núcleo del deep learning?** Capas densas (Y = X·W), convoluciones vía im2col y atención (Q·Kᵀ, ·V) son GEMM; ahí se va la mayor parte del cómputo de entrenamiento e inferencia.
2. **¿Qué es la descomposición de dominio aquí?** Partir la matriz de salida C: cada elemento (o bloque) es una tarea independiente que solo lee A y B.
3. **¿Por qué no se paraleliza el ciclo k?** Varias tareas escribirían el mismo C[i][j]: habría condición de carrera, y arreglarlo requiere una reducción.
4. **¿Qué es la aglomeración y por qué bloques y no elementos?** Juntar tareas para reducir sobrecarga y reutilizar datos: un bloque de bs×bs reutiliza cada dato traído a caché bs veces.
5. **¿Cuántas operaciones hace la multiplicación?** 2N³ (N³ multiplicaciones y N³ sumas). Con N = 2048, 17.2 GFLOP.

### V1 y memoria
6. **¿Por qué i-k-j es mucho más rápida que i-j-k si hace las mismas operaciones?** i-j-k recorre B por columnas: cada acceso cae en otra línea de caché (cachegrind: 1 fallo de L1 por operación). i-k-j recorre B y C por filas: 1 fallo cada 16 floats, y se vectoriza.
7. **¿Por qué N = 1024 es 11.6 veces más lento que N = 1000 en la ingenua?** La L2 tiene 2048 conjuntos de 16 vías. Con N = 1024, una columna de B (saltos de 4096 B) cae en solo 32 conjuntos = 512 líneas, pero necesita 1024: se expulsa a sí misma. Simulado con cachegrind: 100 % de los fallos de L1 fallan también en L2 (contra 6 % con N = 1000).
8. **¿Cómo eligieron el tamaño de bloque?** Barrido de bs = 16 a 256: bloques chicos desperdician el vector AVX-512. El máximo está en 192–256; elegimos 128, a 4 % del mejor con N = 2048, porque divide a las potencias de 2 y un bloque de B más uno de C (128 KiB) cabe en la L2.
9. **¿Qué es `restrict` y por qué importa?** Promete que los punteros no se traslapan; sin él el compilador no puede vectorizar sin comprobaciones. OpenMP lo "perdía" y la V2 era 20 % más lenta con 1 hilo.
10. **¿Qué es FMA y qué pasó con `-std=c11`?** Fused multiply-add: a·b + c en una instrucción. En modo ISO, gcc no la usa a menos que se le pida (`-ffp-contract=fast`); activarla dio +16 %.

### V2, métricas y leyes
11. **¿Cómo garantizan que no hay condiciones de carrera?** Cada hilo escribe solo sus filas/bloques de C; A y B son de solo lectura. La prueba: V2 == V1 bit a bit con 1–8 hilos.
12. **¿Por qué V2 da exactamente los mismos bits que V1?** Cada C[i][j] lo calcula un solo hilo con las sumas en el mismo orden; paralelizar no cambia el orden de la aritmética de punto flotante.
13. **¿Qué es la fracción serial en su programa?** Reservar e inicializar A y B (serial). Su peso crece cuanto más rápido es el núcleo: Amdahl limita el speedup a 1/f.
14. **¿Qué dice Karp-Flatt y qué valores obtuvieron?** e = (1/S − 1/p)/(1 − 1/p): la fracción serial "experimental" a partir del speedup medido. Pequeña y positiva para bloques (sobrecarga y competencia por la caché); negativa donde hubo speedup superlineal.
15. **¿Qué es el speedup superlineal y por qué apareció?** S > p. En la máquina del 24 nov, reproducible (2.3–3.0) solo en las versiones que leen B completa desde la L3 en cada fila. Hipótesis: los dos hilos recorren las mismas líneas de B casi a la vez y se las "prestan" en la L3 compartida (compartición constructiva). En la máquina final esas versiones tienen tanto ruido (±25 %, L3 compartida con otras VMs) que S > 2 no es significativo. No pudimos medirlo con contadores (no hay `perf` en la VM).
16. **Amdahl vs Gustafson: ¿cuál aplica?** Amdahl: tamaño fijo → el speedup está limitado por 1/f. Gustafson: el problema crece con p (como las redes grandes) → speedup escalado ≈ p − f(p − 1). En escalamiento débil medimos eficiencia de 0.93 (N 1024 → 1280, tiempo 62 → 65 ms).
17. **¿Por qué con 4 hilos no mejora?** La VM tiene 2 núcleos: 4 hilos se turnan (sobresuscripción) y la eficiencia cae a la mitad.

### V3 GPU
18. **¿Cómo se mapean hilos a elementos de C?** `threadIdx.x`/`blockIdx.x` → columna, `.y` → fila. Así, 32 hilos de un warp leen B[k][j..j+31] y escriben C contiguo: accesos coalescidos.
19. **¿Para qué son los dos `__syncthreads()` del kernel con memoria compartida?** El primero: que el mosaico esté completo antes de usarlo. El segundo: que nadie lo sobrescriba con el siguiente mientras otro hilo aún lo lee. Quitar cualquiera da resultados incorrectos (lo demuestran las pruebas de mutación).
20. **¿Por qué el kernel con registros es más rápido que el de memoria compartida?** Cada valor leído de memoria compartida se usa en 8 FMA (acumulados en registros) en lugar de 1: la memoria compartida deja de ser el cuello de botella. Intensidad aritmética 16 vs 8 FLOP/byte.
21. **¿Por qué cuBLAS sigue siendo más rápido?** Mosaicos más grandes con *tiling* 2D en registros, cargas vectorizadas (float4), doble búfer para solapar carga y cómputo, y ajuste por arquitectura hecho por NVIDIA.
22. **¿Cómo llaman a cuBLAS con matrices por filas?** cuBLAS es por columnas: una matriz por filas vista por columnas es su transpuesta. Se calcula Cᵀ = Bᵀ·Aᵀ intercambiando A y B, sin transponer.
23. **¿Por qué miden aparte las copias CPU↔GPU?** Son la parte que la GPU no acelera: en N chicos dominan el tiempo (Amdahl en GPU). En deep learning por eso los datos se quedan en la GPU entre capas.
24. **¿Cómo probaron la V3 sin GPU?** Con un emulador: los mismos kernels compilados con g++, cada hilo CUDA = hilo OpenMP, `__syncthreads` = barrera. Validamos el emulador con 6 errores introducidos a propósito: los 6 se detectan.

### Roofline
25. **¿Qué es la intensidad aritmética?** FLOP por byte traído de memoria. Si está por debajo del punto de quiebre (pico / ancho de banda) el programa está limitado por memoria; si está arriba, por cómputo.
26. **¿Qué muestra su roofline de CPU?** Techos medidos: pico FMA 401 GFLOP/s, DRAM 23.9 GB/s, L3 42 GB/s. Las ingenuas están limitadas por memoria (I ≈ 0.5); i-k-j llega al 80 % del techo de la L3. La versión por bloques ya está en la zona de cómputo, pero usa el 14–15 % del pico: le falta *tiling* en registros (lo que hacen MKL/OpenBLAS y lo que hicimos en la GPU con `k_reg`).
27. **¿Qué cifras clave deben saberse de memoria?** Ingenua 70.1 s y por bloques 0.56 s con N = 2048 (124×); V2 con 2 núcleos 0.28 s (249×), E = 1.00–1.06 con N ≥ 1024; f = 5.4 % (techo 18×, con inicialización paralela 34×); Karp-Flatt +0.004 con N = 1024; eficiencia débil 0.93; [GPU: GFLOP/s de cuBLAS y de `k_reg` con N = 4096, de Colab].
