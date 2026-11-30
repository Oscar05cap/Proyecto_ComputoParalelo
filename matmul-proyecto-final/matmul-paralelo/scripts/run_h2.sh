#!/usr/bin/env bash
# run_h2.sh — Avance H2: V2 (OpenMP), speedup y eficiencia frente a V1.
#   1) Escalamiento FUERTE: N fijo, se varía el número de hilos p.
#   2) Escalamiento DÉBIL (Gustafson): el trabajo por hilo se mantiene,
#      N(p) ≈ N1 * p^(1/3)  (el trabajo crece como N^3), redondeado a múltiplo de BS.
#   3) Potencias de 2 con hilos: N = 1000 vs 1024 para la ingenua.
#   4) Inicialización serial vs paralela (--init par): ¿cuánto baja f de Amdahl?
# La referencia T1 para el speedup es la versión V1 secuencial correspondiente
# (naive -> omp_naive, ikj -> omp_ikj, blocked -> omp_blocked).
# Uso:  ./scripts/run_h2.sh
#       THREADS="1 2 4 6 8 12" OVERSUB=1 ./scripts/run_h2.sh
source "$(dirname "$0")/common.sh"
save_hardware_info

THREADS="${THREADS:-$(default_threads)}"
SIZES="${SIZES:-512 1024 2048}"
NAIVE_MAX="${NAIVE_MAX:-1024}"
WEAK_N1="${WEAK_N1:-1024}"
echo "Hilos: $THREADS"

echo "== 1) Escalamiento fuerte =="
rm -f "$RAW/h2_strong.csv"
for n in $SIZES; do
    for pair in naive:omp_naive ikj:omp_ikj blocked:omp_blocked; do
        seq="${pair%%:*}"; par="${pair##*:}"
        if [ "$seq" = naive ] && [ "$n" -gt "$NAIVE_MAX" ]; then continue; fi
        # V1 secuencial (T1 de referencia)
        "$BIN" --algo "$seq" --n "$n" --bs "$BS" --reps "$REPS" --warmup "$WARMUP" \
               --check --csv "$RAW/h2_strong.csv"
        for p in $THREADS; do
            "$BIN" --algo "$par" --n "$n" --bs "$BS" --threads "$p" --reps "$REPS" \
                   --warmup "$WARMUP" --check --csv "$RAW/h2_strong.csv"
        done
    done
done

echo "== 2) Escalamiento débil (omp_blocked) =="
rm -f "$RAW/h2_weak.csv"
for p in $THREADS; do   # con p = 1, N(1) = N1
    # N(p) redondeado al múltiplo de BS más cercano: evita bloques de borde
    # angostos que bajan el rendimiento y ensuciarían la comparación.
    n=$(python3 -c "print(max($BS, int(round($WEAK_N1 * $p ** (1/3) / $BS)) * $BS))")
    "$BIN" --algo blocked --n "$n" --bs "$BS" --reps "$REPS" --warmup "$WARMUP" \
           --csv "$RAW/h2_weak.csv"
    "$BIN" --algo omp_blocked --n "$n" --bs "$BS" --threads "$p" --reps "$REPS" \
           --warmup "$WARMUP" --csv "$RAW/h2_weak.csv"
done

echo "== 3) Potencias de 2 con hilos (ingenua) =="
rm -f "$RAW/h2_alias.csv"
for n in 1000 1024; do
    "$BIN" --algo naive --n "$n" --reps "$REPS" --warmup "$WARMUP" --csv "$RAW/h2_alias.csv"
    for p in $THREADS; do
        "$BIN" --algo omp_naive --n "$n" --threads "$p" --reps "$REPS" --warmup "$WARMUP" \
               --csv "$RAW/h2_alias.csv"
    done
done
echo "== 4) Inicialización serial vs paralela (omp_blocked, p = $NPROC) =="
rm -f "$RAW/h2_init.csv"
for n in $SIZES; do
    "$BIN" --algo blocked --n "$n" --bs "$BS" --reps "$REPS" --warmup "$WARMUP" --csv "$RAW/h2_init.csv"
    for init in serial par; do
        "$BIN" --algo omp_blocked --n "$n" --bs "$BS" --threads "$NPROC" --init "$init" \
               --reps "$REPS" --warmup "$WARMUP" --check --csv "$RAW/h2_init.csv"
    done
done
echo "Listo. CSV en $RAW/h2_*.csv"
