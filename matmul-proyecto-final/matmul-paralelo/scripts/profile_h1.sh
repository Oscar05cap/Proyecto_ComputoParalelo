#!/usr/bin/env bash
# profile_h1.sh — Perfilado de la línea base (H1): ¿dónde se va el tiempo?
#   1) gprof: reparto del tiempo entre funciones del programa completo.
#   2) Valgrind/cachegrind: fallos de caché de datos de cada versión V1.
# Requiere: gprof (binutils) y valgrind.   Uso: ./scripts/profile_h1.sh
source "$(dirname "$0")/common.sh"
OUT="$ROOT/results/profile"
mkdir -p "$OUT"
make -C "$ROOT" profile >/dev/null

GPROF_N="${GPROF_N:-1024}"
CG_N="${CG_N:-512}"

echo "== 1) gprof (N=$GPROF_N, 1 repetición, sin verificación) =="
cd "$OUT"
for algo in naive ikj blocked; do
    "$ROOT/bin/matmul_bench_pg" --algo "$algo" --n "$GPROF_N" --reps 1 --warmup 0
    gprof -b -p "$ROOT/bin/matmul_bench_pg" gmon.out > "gprof_${algo}_N${GPROF_N}.txt"
    rm -f gmon.out
    head -15 "gprof_${algo}_N${GPROF_N}.txt"
done

echo "== 2) cachegrind (N=$CG_N) =="
for n in $CG_N 1000 1024; do
    for algo in naive ikj blocked; do
        # La ingenua con N grande tarda mucho bajo valgrind: solo N=CG_N para ikj/blocked
        if [ "$n" != "$CG_N" ] && [ "$algo" != naive ]; then continue; fi
        valgrind --tool=cachegrind --cache-sim=yes \
                 --cachegrind-out-file="cg_${algo}_N${n}.out" \
                 "$ROOT/bin/matmul_bench_cg" --algo "$algo" --n "$n" --reps 1 --warmup 0 \
                 2> "cg_${algo}_N${n}.log" >/dev/null || { echo "valgrind falló, ver cg_${algo}_N${n}.log"; continue; }
        echo "--- $algo N=$n"
        grep -E "D refs|D1  miss|D1  miss rate|LLd misses|LLd miss rate" "cg_${algo}_N${n}.log"
    done
done
echo "== 3) cachegrind simulando una L2 de 2 MiB, 16 vías, como último nivel =="
# Por omisión cachegrind solo modela L1 y el último nivel (L3). Para ver los
# fallos por conflicto de la L2 con N potencia de 2 se le pasa la geometría de L2.
# Ajusta L2_GEOM a tu CPU (tamaño,vías,línea), ver `lscpu` o /sys/devices/system/cpu/cpu0/cache/.
L2_GEOM="${L2_GEOM:-2097152,16,64}"
for n in 1000 1024; do
    valgrind --tool=cachegrind --cache-sim=yes --LL="$L2_GEOM" \
             --cachegrind-out-file="cgL2_naive_N${n}.out" \
             "$ROOT/bin/matmul_bench_cg" --algo naive --n "$n" --reps 1 --warmup 0 \
             2> "cgL2_naive_N${n}.log" >/dev/null || continue
    echo "--- naive N=$n (LL = L2 $L2_GEOM)"
    grep -E "D1  miss rate|LLd misses|LLd miss rate" "cgL2_naive_N${n}.log"
done
echo "Listo. Resultados en $OUT"
