# =============================================================================
# Cirno9bg — Apple Silicon Metal 3.1 Build (Zero Xcode Metal Toolchain Required!)
# Uses xxd -i runtime MTLCompilerService compilation + unified memory.
# =============================================================================
CXX      ?= clang++
CXXFLAGS  = -O3 -std=c++20 -mcpu=native -ffast-math -fno-finite-math-only \
            -fobjc-arc -Wall -Wextra -I../src -I. -pthread
LDFLAGS   = -framework Metal -framework Foundation

.PHONY: all test bench clean

all: cirno9bg_metal

cirno9bg_metal_src.inc: cirno9bg_metal.metal
	xxd -i cirno9bg_metal.metal > cirno9bg_metal_src.inc

cirno9bg_metal_engine.o: cirno9bg_metal_engine.mm cirno9bg_metal_engine.h cirno9bg_metal_src.inc ../src/cirno9bg_cpu_ref.h ../src/backgammon.h ../src/cirno9bg_bearoff.h
	$(CXX) $(CXXFLAGS) -c cirno9bg_metal_engine.mm -o cirno9bg_metal_engine.o

cirno9bg_metal: cirno9bg_metal.mm cirno9bg_metal_engine.o ../src/cirno9bg_search.h
	$(CXX) $(CXXFLAGS) cirno9bg_metal.mm cirno9bg_metal_engine.o -o cirno9bg_metal $(LDFLAGS)

test: cirno9bg_metal
	./cirno9bg_metal test

bench: cirno9bg_metal
	./cirno9bg_metal bench

clean:
	rm -f cirno9bg_metal cirno9bg_metal_engine.o cirno9bg_metal_src.inc
