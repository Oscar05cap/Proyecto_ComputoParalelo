#!/usr/bin/env bash
# common.sh — configuración compartida por los scripts de medición.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/bin/matmul_bench"
RAW="$ROOT/results/raw"
REPS="${REPS:-5}"          # el proyecto exige >= 5 repeticiones
WARMUP="${WARMUP:-1}"
BS="${BS:-128}"            # tamaño de bloque por omisión: elegido con el barrido de run_h1.sh
NPROC="$(nproc)"

# Hilos anclados a núcleos para que las mediciones sean estables.
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

mkdir -p "$RAW"
make -C "$ROOT" >/dev/null   # compila (o recompila) si hace falta

# Lista de hilos: 1, 2, 4, 8, ... hasta nproc, más nproc si no es potencia de 2.
default_threads() {
    local t=1 list=""
    while [ "$t" -le "$NPROC" ]; do list="$list $t"; t=$((t * 2)); done
    case " $list " in *" $NPROC "*) ;; *) list="$list $NPROC" ;; esac
    # OVERSUB=1 agrega 2*nproc para mostrar qué pasa con más hilos que núcleos
    if [ "${OVERSUB:-0}" = "1" ]; then list="$list $((2 * NPROC))"; fi
    echo $list
}

save_hardware_info() {
    local out="${1:-$ROOT/results/hardware.txt}"
    {
        echo "# Generado por scripts el $(date -Iseconds)"
        echo "## uname";  uname -a
        echo "## CPU";    lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node\(s\)|L1d|L2|L3|MHz' || true
        echo "## nproc";  nproc
        echo "## Memoria"; free -h | head -2
        echo "## Compilador"; ${CC:-cc} --version | head -1
        echo "## OpenMP"; echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
    } > "$out"
    echo "Hardware guardado en $out"
}
