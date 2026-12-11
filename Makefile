CXX ?= g++
MPICXX ?= mpicxx
ARCH ?= sm_60
CPU_ARCH ?=
HOST_COMP ?= mpicc
NVCC ?= nvcc
OMPFLAG ?= -fopenmp
CXXFLAGS ?= -O3 $(CPU_ARCH) -std=c++11 -Wall -Wextra

all: seq omp mpi hybrid

cuda: src/mpi_cuda.cu src/common.h
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin=$(HOST_COMP) -DOMPI_SKIP_MPICXX -o $@ src/mpi_cuda.cu -lstdc++ -lm

seq: src/seq.cpp src/common.h
	$(CXX) $(CXXFLAGS) -o $@ src/seq.cpp

omp: src/omp.cpp src/common.h
	$(CXX) $(CXXFLAGS) $(OMPFLAG) -o $@ src/omp.cpp

mpi: src/mpi_omp.cpp src/common.h
	$(MPICXX) $(CXXFLAGS) -Wno-unknown-pragmas -DOMPI_SKIP_MPICXX -o $@ src/mpi_omp.cpp

hybrid: src/mpi_omp.cpp src/common.h
	$(MPICXX) $(CXXFLAGS) $(OMPFLAG) -DOMPI_SKIP_MPICXX -o $@ src/mpi_omp.cpp

clean:
	rm -f seq omp mpi hybrid cuda

.PHONY: all clean
