CXX ?= g++
MPICXX ?= mpicxx
ARCH ?= -march=native
OMPFLAG ?= -fopenmp
CXXFLAGS ?= -O3 $(ARCH) -std=c++11 -Wall -Wextra

all: seq omp mpi hybrid

seq: src/seq.cpp src/common.h
	$(CXX) $(CXXFLAGS) -o $@ src/seq.cpp

omp: src/omp.cpp src/common.h
	$(CXX) $(CXXFLAGS) $(OMPFLAG) -o $@ src/omp.cpp

mpi: src/mpi_omp.cpp src/common.h
	$(MPICXX) $(CXXFLAGS) -Wno-unknown-pragmas -DOMPI_SKIP_MPICXX -o $@ src/mpi_omp.cpp

hybrid: src/mpi_omp.cpp src/common.h
	$(MPICXX) $(CXXFLAGS) $(OMPFLAG) -DOMPI_SKIP_MPICXX -o $@ src/mpi_omp.cpp

clean:
	rm -f seq omp mpi hybrid

.PHONY: all clean
