# Makefile — V3 GPU (CUDA + cuBLAS)
#
#   make            compila bin/bench_cuda y bin/test_cuda   (requiere nvcc, p. ej. Google Colab)
#   make test       corre las pruebas de corrección en la GPU
#   make info       datos de la GPU y ancho de banda medido (para el roofline)
#   make emu-test   SIN GPU: compila los mismos kernels con g++ y el emulador cuda_emu.h
#   make clean
#
# ARCH=-arch=native compila para la GPU presente (CUDA >= 11.6). Si tu nvcc es
# más viejo, usa p. ej. ARCH=-arch=sm_75 (T4) o ARCH=-arch=sm_60 (P100).

NVCC   ?= nvcc
ARCH   ?= -arch=native
NVFLAGS ?= -O3 $(ARCH) -std=c++17 -lineinfo
CC     ?= gcc
CXX    ?= g++
INC    := -I../include -I.

SRC_CU := matmul_cuda.cu
HDR    := matmul_cuda.cuh ../include/matmul.h

all: bin/bench_cuda bin/test_cuda

bin build:
	mkdir -p $@

# utils.c (C11) se compila con gcc y se enlaza con nvcc
build/utils.o: ../src/utils.c ../include/matmul.h | build
	$(CC) -O3 -march=native -std=c11 $(INC) -c $< -o $@

bin/bench_cuda: bench_cuda.cu $(SRC_CU) $(HDR) build/utils.o | bin
	$(NVCC) $(NVFLAGS) $(INC) -o $@ bench_cuda.cu $(SRC_CU) build/utils.o -lcublas -lm

bin/test_cuda: test_cuda.cu $(SRC_CU) $(HDR) build/utils.o | bin
	$(NVCC) $(NVFLAGS) $(INC) -o $@ test_cuda.cu $(SRC_CU) build/utils.o -lcublas -lm

test: bin/test_cuda
	./bin/test_cuda

info: bin/bench_cuda
	./bin/bench_cuda --info

# ---------- emulador de CPU (pruebas sin GPU) ----------
EMUFLAGS := -O2 -std=c++17 -fopenmp -DCUDA_EMU -Wall -Wextra -x c++

bin/test_cuda_emu: test_cuda.cu $(SRC_CU) $(HDR) cuda_emu.h build/utils.o | bin
	$(CXX) $(EMUFLAGS) $(INC) -o $@ test_cuda.cu $(SRC_CU) -x none build/utils.o -lm

bin/bench_cuda_emu: bench_cuda.cu $(SRC_CU) $(HDR) cuda_emu.h build/utils.o | bin
	$(CXX) $(EMUFLAGS) $(INC) -o $@ bench_cuda.cu $(SRC_CU) -x none build/utils.o -lm

emu-test: bin/test_cuda_emu
	OMP_DYNAMIC=false OMP_WAIT_POLICY=passive ./bin/test_cuda_emu

clean:
	rm -rf bin build

.PHONY: all test info emu-test clean
