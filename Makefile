# =============================================================================
# Cirno9bg — Native-S^2 Spinor Backgammon Engine (31,938 params <= 32,000)
# Default GPU target: NVIDIA RTX 5090 (Blackwell GB202, sm_120)
# For Apple Silicon Metal 3.1 GPU, build in mac/ (`make -C mac`).
# =============================================================================
CUDA_ARCH ?= sm_120
NVCC      ?= nvcc
CXX       ?= clang++

NVCC_FLAGS = -O3 -std=c++20 -arch=$(CUDA_ARCH) --use_fast_math -Xcompiler "-O3 -pthread" \
             --expt-relaxed-constexpr -lineinfo
CXX_FLAGS  = -O3 -std=c++20 -mcpu=native -ffast-math -fno-finite-math-only -Wall -Wextra -pthread

.PHONY: all cpu gpu mac test test-cpu bench clean

all: cpu gpu

gpu: cirno9bg cirno9bg_train

cpu: cirno9bg_cpu

mac:
	$(MAKE) -C mac

cirno9bg: src/cirno9bg.cu src/backgammon.h src/cirno9bg_bearoff.h src/cirno9bg_cpu_ref.h src/cirno9bg_search.h src/mp2s_optimizer.h
	$(NVCC) $(NVCC_FLAGS) src/cirno9bg.cu -o cirno9bg

cirno9bg_train: src/cirno9bg_train.cu src/backgammon.h src/cirno9bg_cpu_ref.h src/mp2s_optimizer.h
	$(NVCC) $(NVCC_FLAGS) -lcublas src/cirno9bg_train.cu -o cirno9bg_train

cirno9bg_cpu: src/cirno9bg_cpu.cpp src/backgammon.h src/cirno9bg_bearoff.h src/cirno9bg_cpu_ref.h src/cirno9bg_search.h src/mp2s_optimizer.h
	$(CXX) $(CXX_FLAGS) src/cirno9bg_cpu.cpp -o cirno9bg_cpu

test-cpu: cirno9bg_cpu
	./cirno9bg_cpu test

test: cirno9bg
	./cirno9bg test

bench: cirno9bg
	./cirno9bg bench

clean:
	rm -f cirno9bg cirno9bg_train cirno9bg_cpu
	$(MAKE) -C mac clean
