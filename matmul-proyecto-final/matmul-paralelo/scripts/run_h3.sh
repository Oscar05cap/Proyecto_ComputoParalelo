#!/usr/bin/env bash
# run_h3.sh — Entrega final: V3 (GPU) contra V1 y V2 EN LA MISMA MÁQUINA.
#   Pensado para Google Colab / Kaggle (GPU NVIDIA + nvcc). Todo se guarda en
#   results/h3/ para no mezclarlo con las mediciones de CPU de results/raw/.
#   1) Datos de la GPU y de la CPU (picos y anchos de banda para el roofline).
#   2) Las 5 variantes GPU para varios N, separando copias y kernel.
#   3) V1 y V2 por bloques (y la ingenua para N chicos) en la CPU de la misma máquina.
# Uso:  ./scripts/run_h3.sh                      (~5–10 min en una T4)
#       GPU_SIZES="1024 2048 4096" REPS=10 ./scripts/run_h3.sh
source "$(dirname "$0")/common.sh"

OUT="$ROOT/results/h3"
mkdir -p "$OUT"
GPU_SIZES="${GPU_SIZES:-256 512 1024 2048 4096 8192}"
CPU_SIZES="${CPU_SIZES:-256 512 1024 2048 4096}"
CPU_NAIVE_MAX="${CPU_NAIVE_MAX:-1024}"
GPU_ALGOS="${GPU_ALGOS:-gpu_naive gpu_tiled16 gpu_tiled32 gpu_reg cublas}"
GBIN="$ROOT/v3_gpu/bin/bench_cuda"

make -C "$ROOT/v3_gpu" >/dev/null
save_hardware_info "$OUT/hardware.txt"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm \
    --format=csv >> "$OUT/hardware.txt"
command -v nvcc >/dev/null && nvcc --version | tail -2 >> "$OUT/hardware.txt"

echo "== 1) Techos del roofline =="
"$GBIN" --info | tee "$OUT/gpu_info.txt"
"$ROOT/bin/cpu_peak" "$NPROC" | tee "$OUT/cpu_peak.txt"

echo "== 2) GPU =="
rm -f "$OUT/h3_gpu.csv"
for n in $GPU_SIZES; do
    for algo in $GPU_ALGOS; do
        "$GBIN" --algo "$algo" --n "$n" --reps "$REPS" --warmup 2 --check --csv "$OUT/h3_gpu.csv"
    done
done

echo "== 3) CPU de la misma máquina (V1 y V2, $NPROC hilos) =="
rm -f "$OUT/h3_cpu.csv"
for n in $CPU_SIZES; do
    "$BIN" --algo blocked --n "$n" --bs "$BS" --reps "$REPS" --warmup "$WARMUP" --csv "$OUT/h3_cpu.csv"
    "$BIN" --algo omp_blocked --n "$n" --bs "$BS" --threads "$NPROC" --reps "$REPS" \
           --warmup "$WARMUP" --csv "$OUT/h3_cpu.csv"
    if [ "$n" -le "$CPU_NAIVE_MAX" ]; then
        "$BIN" --algo naive --n "$n" --reps "$REPS" --warmup "$WARMUP" --csv "$OUT/h3_cpu.csv"
    fi
done
echo "Listo. Resultados en $OUT  →  python3 scripts/analyze.py"
