#!/usr/bin/env bash
# run_h1.sh — Avance H1: línea base secuencial (V1).
#   1) Barrido del tamaño de bloque bs para la versión por bloques.
#   2) Tiempo de las tres versiones secuenciales para varios N.
#   3) Experimento de "potencias de 2": N = 1000 vs 1024 (conflictos de caché).
# Uso:  ./scripts/run_h1.sh            (≈ 10–15 min en una laptop)
#       SIZES="256 512 1024" ./scripts/run_h1.sh
source "$(dirname "$0")/common.sh"
save_hardware_info

echo "== 0) Techos del roofline de la CPU (pico FMA y ancho de banda STREAM triad) =="
"$ROOT/bin/cpu_peak" "$NPROC" | tee "$ROOT/results/cpu_peak.txt"

SIZES="${SIZES:-256 512 768 1024 1536 2048}"
NAIVE_MAX="${NAIVE_MAX:-2048}"       # la ingenua es muy lenta; limita su N máximo
BS_LIST="${BS_LIST:-16 32 48 64 96 128 192 256}"
BS_SIZES="${BS_SIZES:-1024 2048}"

echo "== 1) Barrido de tamaño de bloque =="
rm -f "$RAW/h1_bs.csv"
for n in $BS_SIZES; do
    for bs in $BS_LIST; do
        "$BIN" --algo blocked --n "$n" --bs "$bs" --reps "$REPS" --warmup "$WARMUP" \
               --csv "$RAW/h1_bs.csv"
    done
done

echo "== 2) Línea base secuencial =="
rm -f "$RAW/h1_seq.csv"
for n in $SIZES; do
    for algo in naive ikj blocked; do
        if [ "$algo" = naive ] && [ "$n" -gt "$NAIVE_MAX" ]; then continue; fi
        w="$WARMUP"; [ "$algo" = naive ] && [ "$n" -ge 1536 ] && w=0   # ahorra tiempo
        "$BIN" --algo "$algo" --n "$n" --bs "$BS" --reps "$REPS" --warmup "$w" \
               --check --csv "$RAW/h1_seq.csv"
    done
done

echo "== 3) Potencias de 2: N = 1000 vs 1024 =="
rm -f "$RAW/h1_alias.csv"
for n in 1000 1024 1048; do
    for algo in naive ikj blocked; do
        "$BIN" --algo "$algo" --n "$n" --bs "$BS" --reps "$REPS" --warmup "$WARMUP" \
               --csv "$RAW/h1_alias.csv"
    done
done
echo "Listo. CSV en $RAW/h1_*.csv"
