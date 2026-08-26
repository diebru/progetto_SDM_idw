# Makefile — IDW: baseline CPU (make) + versione CUDA (make gpu).

CC        := gcc
CFLAGS    := -O2 -Wall -Wextra -std=gnu11
LDLIBS    := -lm

NVCC      := nvcc
# Architettura GPU target (override da riga di comando: make gpu NVCC_ARCH=sm_75)
#   A6000 (Ampere GA102) = sm_86  |  MX450 (Turing TU117) = sm_75
NVCC_ARCH ?= sm_86
NVCCFLAGS := -O2 -arch=$(NVCC_ARCH)

SRC := src/idw_cpu.c src/dataset.c
HDR := src/dataset.h src/timer.h

.PHONY: all gpu gpu-fast clean

all: idw_cpu

idw_cpu: $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDLIBS)

# Target CUDA (richiede nvcc; da compilare sul server con GPU).
# dataset.c e' compilato come C da gcc, poi linkato da nvcc.
gpu: idw_gpu
idw_gpu: src/idw_gpu.cu src/dataset.c $(HDR)
	$(CC) $(CFLAGS) -c src/dataset.c -o dataset.o
	$(NVCC) $(NVCCFLAGS) -o idw_gpu src/idw_gpu.cu dataset.o

# Variante con -use_fast_math: reciproco/divisione approssimati (lato compute).
# Stesso sorgente/flag, cambia solo l'ottimizzazione matematica -> confronto pulito.
gpu-fast: idw_gpu_fast
idw_gpu_fast: src/idw_gpu.cu src/dataset.c $(HDR)
	$(CC) $(CFLAGS) -c src/dataset.c -o dataset.o
	$(NVCC) $(NVCCFLAGS) -use_fast_math -o idw_gpu_fast src/idw_gpu.cu dataset.o

clean:
	rm -f idw_cpu idw_gpu idw_gpu_fast dataset.o
