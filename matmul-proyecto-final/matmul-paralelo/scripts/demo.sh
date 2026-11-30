#!/usr/bin/env bash
# demo.sh — Demo en vivo para la defensa (~1–2 min). Muestra, en este orden:
#   1) que todas las versiones dan el mismo resultado (pruebas),
#   2) V1 ingenua → V1 por bloques → V2 OpenMP en la CPU,
#   3) si hay GPU: kernels CUDA → cuBLAS.
# Uso: ./scripts/demo.sh [N_CPU] [N_GPU]      (por omisión 1024 y 4096)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NC="${1:-1024}"; NG="${2:-4096}"
export OMP_PROC_BIND=close OMP_PLACES=cores
make -C "$ROOT" >/dev/null
B="$ROOT/bin/matmul_bench"

echo; echo "### 1. Corrección: V2 == V1 bit a bit, todas contra la referencia"
"$ROOT/bin/test_correctness" | tail -1

echo; echo "### 2. CPU, N = $NC   ($(nproc) núcleos)"
"$B" --algo naive       --n "$NC" --reps 3 --check
"$B" --algo blocked     --n "$NC" --reps 3 --check
"$B" --algo omp_blocked --n "$NC" --reps 3 --check --threads "$(nproc)"

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    make -C "$ROOT/v3_gpu" >/dev/null
    echo; echo "### 3. GPU, N = $NG"
    "$ROOT/v3_gpu/bin/test_cuda" | tail -1
    for a in gpu_naive gpu_tiled32 gpu_reg cublas; do
        "$ROOT/v3_gpu/bin/bench_cuda" --algo "$a" --n "$NG" --reps 3 --check
    done
else
    echo; echo "### 3. GPU: no hay GPU NVIDIA en esta máquina (correr en Colab)."
fi
