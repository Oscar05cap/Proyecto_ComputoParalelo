# Makefile — Multiplicación de matrices: V1 (secuencial) y V2 (OpenMP)
#
#   make            compila bin/matmul_bench, bin/test_correctness y bin/cpu_peak (techos del roofline)
#   make test       corre las pruebas de corrección
#   make profile    compila bin/matmul_bench_pg con -pg para gprof
#   make clean
#
# Cambia ARCH si vas a correr el binario en otra máquina distinta a la que compila
# (p. ej. ARCH=-march=x86-64-v3 para AVX2 genérico).

CC      ?= gcc
ARCH    ?= -march=native
# -ffp-contract=fast: con -std=c11 gcc NO fusiona a*b+c en una instrucción FMA a menos que
# se le pida. Activarlo mejoró la versión por bloques un 16 % (results/fma_ab.txt).
CFLAGS  ?= -O3 $(ARCH) -std=c11 -ffp-contract=fast -Wall -Wextra -Wpedantic
CFLAGS  += -fopenmp -Iinclude
LDLIBS  += -lm

SRC_LIB := src/matmul_seq.c src/matmul_omp.c src/utils.c
HDR     := include/matmul.h

all: bin/matmul_bench bin/test_correctness bin/cpu_peak

bin:
	mkdir -p bin

bin/matmul_bench: src/bench.c $(SRC_LIB) $(HDR) | bin
	$(CC) $(CFLAGS) -o $@ src/bench.c $(SRC_LIB) $(LDLIBS)

bin/test_correctness: tests/test_correctness.c $(SRC_LIB) $(HDR) | bin
	$(CC) $(CFLAGS) -o $@ tests/test_correctness.c $(SRC_LIB) $(LDLIBS)

bin/cpu_peak: src/cpu_peak.c src/utils.c $(HDR) | bin
	$(CC) $(CFLAGS) -o $@ src/cpu_peak.c src/utils.c $(LDLIBS)

# Versión para perfilar con gprof (sin inlining para ver cada función por separado)
bin/matmul_bench_pg: src/bench.c $(SRC_LIB) $(HDR) | bin
	$(CC) $(CFLAGS) -pg -fno-inline -o $@ src/bench.c $(SRC_LIB) $(LDLIBS)

# Versión para Valgrind/cachegrind: Valgrind no emula AVX-512, se limita a AVX2
bin/matmul_bench_cg: src/bench.c $(SRC_LIB) $(HDR) | bin
	$(CC) $(filter-out -march=%,$(CFLAGS)) -march=x86-64-v3 -g -o $@ src/bench.c $(SRC_LIB) $(LDLIBS)

profile: bin/matmul_bench_pg bin/matmul_bench_cg

test: bin/test_correctness
	./bin/test_correctness

clean:
	rm -rf bin gmon.out

.PHONY: all test profile clean
