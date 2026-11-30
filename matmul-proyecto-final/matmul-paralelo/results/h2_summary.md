# Resultados H2 — V2 OpenMP: speedup y eficiencia

Generado por `scripts/analyze.py`. Núcleos lógicos detectados: **2**. Filas marcadas con † usan más hilos que núcleos (sobresuscripción) y no se usan para Karp-Flatt.

T1 = tiempo de la V1 secuencial equivalente (misma versión sin OpenMP). S = T1/Tp, E = S/p, e = Karp-Flatt. S_prog = speedup del programa completo (incluye reserva e inicialización, que son seriales). S_Amdahl = predicción de Amdahl con f = T_serial/(T_serial+T1).


## Escalamiento fuerte

| Versión | N | p | Tp (s) | GFLOP/s | S | E | e (Karp-Flatt) | S_prog | S_Amdahl | f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ingenua i-j-k | 512 | 1 | 0.1047 ± 0.0003 | 2.56 | 0.98 ± 0.01 | 0.98 | — | 0.98 | 1.00 | 0.0215 |
| Ingenua i-j-k | 512 | 2 | 0.0548 ± 0.0005 | 4.89 | 1.86 ± 0.02 | 0.93 | +0.074 | 1.84 | 1.96 | 0.0215 |
| Ingenua i-j-k | 512 | 4 † | 0.0567 ± 0.0006 | 4.73 | 1.80 ± 0.02 | 0.45 | — | 1.77 | — | 0.0215 |
| Ingenua i-j-k | 1024 | 1 | 8.3464 ± 1.9507 | 0.27 | 0.84 ± 0.30 | 0.84 | — | 0.84 | 1.00 | 0.0014 |
| Ingenua i-j-k | 1024 | 2 | 3.1346 ± 0.8413 | 0.74 | 2.25 ± 0.85 | 1.12 | -0.110 | 2.24 | 2.00 | 0.0014 |
| Ingenua i-j-k | 1024 | 4 † | 3.7605 ± 0.6020 | 0.58 | 1.87 ± 0.58 | 0.47 | — | 1.87 | — | 0.0014 |
| Ingenua i-k-j | 512 | 1 | 0.0070 ± 0.0001 | 38.18 | 0.97 ± 0.02 | 0.97 | — | 1.02 | 1.00 | 0.2445 |
| Ingenua i-k-j | 512 | 2 | 0.0045 ± 0.0009 | 61.61 | 1.50 ± 0.32 | 0.75 | +0.329 | 1.36 | 1.61 | 0.2445 |
| Ingenua i-k-j | 512 | 4 † | 0.0052 ± 0.0003 | 52.15 | 1.32 ± 0.08 | 0.33 | — | 1.23 | — | 0.2445 |
| Ingenua i-k-j | 1024 | 1 | 0.1365 ± 0.0051 | 15.75 | 1.70 ± 0.09 | 1.70 | — | 1.66 | 1.00 | 0.0424 |
| Ingenua i-k-j | 1024 | 2 | 0.0766 ± 0.0016 | 28.05 | 3.02 ± 0.13 | 1.51 | -0.338 | 2.84 | 1.92 | 0.0424 |
| Ingenua i-k-j | 1024 | 4 † | 0.0760 ± 0.0022 | 28.27 | 3.04 ± 0.15 | 0.76 | — | 2.85 | — | 0.0424 |
| Ingenua i-k-j | 2048 | 1 | 1.2289 ± 0.1067 | 14.06 | 1.14 ± 0.13 | 1.14 | — | 1.13 | 1.00 | 0.0217 |
| Ingenua i-k-j | 2048 | 2 | 0.6180 ± 0.0506 | 27.94 | 2.27 ± 0.26 | 1.13 | -0.118 | 2.20 | 1.96 | 0.0217 |
| Ingenua i-k-j | 2048 | 4 † | 0.5657 ± 0.0354 | 30.46 | 2.48 ± 0.25 | 0.62 | — | 2.38 | — | 0.0217 |
| Por bloques | 512 | 1 | 0.0073 ± 0.0001 | 36.92 | 1.06 ± 0.11 | 1.06 | — | 1.08 | 1.00 | 0.2316 |
| Por bloques | 512 | 2 | 0.0047 ± 0.0006 | 58.45 | 1.64 ± 0.28 | 0.82 | +0.217 | 1.51 | 1.62 | 0.2316 |
| Por bloques | 512 | 4 † | 0.0053 ± 0.0005 | 50.99 | 1.45 ± 0.20 | 0.36 | — | 1.29 | — | 0.2316 |
| Por bloques | 1024 | 1 | 0.0615 ± 0.0007 | 34.90 | 1.00 ± 0.02 | 1.00 | — | 1.00 | 1.00 | 0.1177 |
| Por bloques | 1024 | 2 | 0.0308 ± 0.0003 | 69.68 | 1.99 ± 0.04 | 1.00 | +0.004 | 1.80 | 1.79 | 0.1177 |
| Por bloques | 1024 | 4 † | 0.0294 ± 0.0007 | 73.17 | 2.09 ± 0.06 | 0.52 | — | 1.85 | — | 0.1177 |
| Por bloques | 2048 | 1 | 0.5634 ± 0.0409 | 30.61 | 1.06 ± 0.08 | 1.06 | — | 1.06 | 1.00 | 0.0541 |
| Por bloques | 2048 | 2 | 0.2810 ± 0.0183 | 61.35 | 2.13 ± 0.15 | 1.06 | -0.060 | 2.00 | 1.90 | 0.0541 |
| Por bloques | 2048 | 4 † | 0.2626 ± 0.0031 | 65.43 | 2.28 ± 0.07 | 0.57 | — | 2.12 | — | 0.0541 |

## Escalamiento débil (Gustafson-Barsis), versión por bloques

N(p) ≈ N1·p^(1/3) (redondeado a múltiplo de bs) para que el trabajo por hilo sea casi constante. S_escalado = T_V1(N(p)) / T_V2(N(p), p). E_débil = [T_V2(N1,1) / T_V2(N(p),p)] × [N(p)³ / (p·N1³)] (corrige el redondeo de N). S_Gustafson = p − f_p(p − 1), con f_p la fracción serial medida en la corrida con p hilos.

| p | N(p) | T_V1 (s) | T_V2 (s) | S_escalado | E_débil | S_Gustafson | f_p |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 0.0633 ± 0.0007 | 0.0620 ± 0.0004 | 1.02 | 1.00 | 1.00 | 0.1093 |
| 2 | 1280 | 0.1247 ± 0.0054 | 0.0652 ± 0.0057 | 1.91 | 0.93 | 1.84 | 0.1575 |
| 4 † | 1664 | 0.2770 ± 0.0216 | 0.1324 ± 0.0002 | 2.09 | 0.50 | — | 0.1377 |

## Potencias de 2 con hilos (ingenua i-j-k)

| N | p | Tp (s) | S | E |
|---:|---:|---:|---:|---:|
| 1000 | 1 | 0.7894 ± 0.0599 | 0.94 | 0.94 |
| 1000 | 2 | 0.3483 ± 0.0387 | 2.12 | 1.06 |
| 1000 | 4 † | 0.3259 ± 0.0141 | 2.27 | 0.57 |
| 1024 | 1 | 8.2902 ± 1.7510 | 0.78 | 0.78 |
| 1024 | 2 | 2.9744 ± 0.4748 | 2.18 | 1.09 |
| 1024 | 4 † | 2.6980 ± 0.8543 | 2.40 | 0.60 |

## Inicialización serial vs paralela (`--init par`)

T1 = V1 por bloques con inicialización serial. f = T_setup/(T_setup + T1) usando el T_setup de cada modo. S_prog = (T_setup,V1 + T1)/(T_setup,modo + Tp).

| N | p | Inicialización | T_setup (s) | Tp (s) | f | Límite 1/f | S_prog medido | S_Amdahl |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | 2 | serial | 0.0018 | 0.0037 ± 0.0001 | 0.2008 | 5.0 | 1.65 | 1.67 |
| 512 | 2 | par | 0.0011 | 0.0037 ± 0.0001 | 0.1297 | 7.7 | 1.92 | 1.77 |
| 1024 | 2 | serial | 0.0087 | 0.0335 ± 0.0035 | 0.1213 | 8.2 | 1.70 | 1.78 |
| 1024 | 2 | par | 0.0044 | 0.0379 ± 0.0040 | 0.0651 | 15.4 | 1.70 | 1.88 |
| 2048 | 2 | serial | 0.0357 | 0.2980 ± 0.0069 | 0.0551 | 18.2 | 1.95 | 1.90 |
| 2048 | 2 | par | 0.0188 | 0.3070 ± 0.0423 | 0.0298 | 33.6 | 1.99 | 1.94 |

## Roofline de la CPU

Techos medidos (`results/cpu_peak.txt`): pico FP32 = **401 GFLOP/s** (213 con 1 núcleo), ancho de banda STREAM triad = **23.9 GB/s** (15.5 con 1 núcleo). Punto de quiebre (ridge) = 16.8 FLOP/byte.

Ancho de banda de la caché L3 (triad con 3 MiB por hilo): **42 GB/s** (32 con 1 núcleo).

| Versión | I (FLOP/B) | GFLOP/s medido | Techo DRAM en esa I | Techo L3 en esa I | % del techo DRAM | % del techo L3 | Limitado por |
|---|---:|---:|---:|---:|---:|---:|---|
| V1 Ingenua i-j-k (N=2048) | 0.5 | 0.2 | 8 | 16 | 3 % | 2 % | memoria |
| V1 Ingenua i-k-j (N=2048) | 0.5 | 12.7 | 8 | 16 | 163 % | 80 % | caché L3 |
| V1 Por bloques (N=2048) | 32 | 30.5 | 213 | 213 | 14 % | 14 % | cómputo |
| V2 Por bloques, 2 hilos (N=2048) | 32 | 61.3 | 401 | 401 | 15 % | 15 % | cómputo |
