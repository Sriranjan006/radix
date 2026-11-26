CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
INC       = -Iinclude

all: bin/benchmark bin/case_study bin/parallel_model

bin:
	mkdir -p bin

# benchmark links the allocation counter (memory runs); the other two do not.
bin/benchmark: src/benchmark.cpp src/memtrack.cpp $(wildcard include/*.hpp) | bin
	$(CXX) $(CXXFLAGS) $(INC) src/benchmark.cpp src/memtrack.cpp -o $@

bin/case_study: src/case_study.cpp $(wildcard include/*.hpp) | bin
	$(CXX) $(CXXFLAGS) $(INC) $< -o $@

bin/parallel_model: src/parallel_model.cpp $(wildcard include/*.hpp) | bin
	$(CXX) $(CXXFLAGS) $(INC) $< -o $@

bin/rng_crosscheck: tests/rng_crosscheck.cpp $(wildcard include/*.hpp) | bin
	$(CXX) $(CXXFLAGS) $(INC) $< -o $@

# Proves the C++ port draws the SAME inputs / order / pivots as code.py
check: bin/rng_crosscheck
	./bin/rng_crosscheck > bin/cpp_fingerprint.txt
	python3 tests/rng_crosscheck.py > bin/py_fingerprint.txt
	diff bin/cpp_fingerprint.txt bin/py_fingerprint.txt && echo "RNG cross-check: IDENTICAL to code.py"

clean:
	rm -rf bin
.PHONY: all check clean
