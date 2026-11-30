#!/usr/bin/env bash
# emu_mutation_test.sh — ¿El emulador de verdad detecta errores?
#
# Introduce a propósito errores típicos de CUDA en una COPIA de matmul_cuda.cu,
# la compila con el emulador y comprueba que test_cuda los detecta (FALLA).
# Si alguna mutación pasa las pruebas, el emulador (o las pruebas) no sirven
# para ese tipo de error.  Uso: ./emu_mutation_test.sh   (no necesita GPU)
set -uo pipefail
cd "$(dirname "$0")"
make build/utils.o >/dev/null
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
export OMP_DYNAMIC=false OMP_WAIT_POLICY=passive
status=0

mutate() {
    local name="$1" expr="$2"
    sed "$expr" matmul_cuda.cu > "$TMP/matmul_cuda.cu"
    if cmp -s matmul_cuda.cu "$TMP/matmul_cuda.cu"; then
        echo "?? $name: la mutación no cambió el código (revisa el patrón)"; status=1; return
    fi
    cp matmul_cuda.cuh cuda_emu.h test_cuda.cu "$TMP/"
    g++ -O2 -std=c++17 -fopenmp -DCUDA_EMU -x c++ -I../include -I"$TMP" -o "$TMP/t" \
        "$TMP/test_cuda.cu" "$TMP/matmul_cuda.cu" -x none build/utils.o -lm || { status=1; return; }
    local fails
    fails=$("$TMP/t" | grep -o FALLA | wc -l)
    if [ "$fails" -gt 0 ]; then
        echo "OK  $name -> detectado ($fails casos fallan)"
    else
        echo "XX  $name -> NO detectado"; status=1
    fi
}

mutate "k_tiled sin la 2a __syncthreads (condición de carrera)" \
    '/__syncthreads();                     \/\* nadie sobrescribe/d'
mutate "k_reg sin la 1a __syncthreads (se lee el mosaico a medio cargar)" \
    '/Bs\[bRow \* REG_BN + bCol\] = /{n;d}'
mutate "k_tiled sin rellenar con 0 fuera de la matriz (bordes)" \
    's/Bs\[ty\]\[tx\] = (t + ty < K \&\& col < N) ? B\[(size_t)(t + ty) \* N + col\] : 0.0f;/Bs[ty][tx] = B[(size_t)(t + ty) * N + col];/'
mutate "k_naive con filas y columnas intercambiadas (row <-> col)" \
    's/sum += A\[(size_t)row \* K + k\] \* B\[(size_t)k \* N + col\];/sum += A[(size_t)col * K + k] * B[(size_t)k * N + row];/'
mutate "k_reg con TM mal indexado (threadRow sin * REG_TM)" \
    's/const int row = blockRow + threadRow \* REG_TM + r;/const int row = blockRow + threadRow + r;/'
mutate "cuBLAS llamado como si fuera por filas (A y B sin intercambiar)" \
    's/&alpha, dB, N, dA, K, &beta, dC, N/\&alpha, dA, K, dB, N, \&beta, dC, N/'
exit $status
