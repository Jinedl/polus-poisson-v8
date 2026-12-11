CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra

seq: src/seq.cpp src/common.h
	$(CXX) $(CXXFLAGS) -o $@ src/seq.cpp

clean:
	rm -f seq

.PHONY: clean
