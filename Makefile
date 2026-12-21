CUDA_ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS ?= -O3 --fmad=false -arch=$(CUDA_ARCH)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17

.PHONY: all clean
all: build/fdtd_step_kernel build/fdtd_case_generator

build/fdtd_step_kernel: src/cuda/fdtd_step_kernel.cu build/fdtd_case_io.o build/fdtd_coefficients.o build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) $< build/fdtd_case_io.o build/fdtd_coefficients.o -Iinclude -o $@

build/fdtd_case_io.o: src/host/case_io.cpp include/fdtdx_cuda/case_io.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude -c $< -o $@

build/fdtd_coefficients.o: src/host/coefficients.cpp include/fdtdx_cuda/coefficients.hpp include/fdtdx_cuda/case_io.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude -c $< -o $@

build/fdtd_case_generator: src/tools/fdtd_case_generator.cpp build/fdtd_case_io.o build/fdtd_coefficients.o
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude $< build/fdtd_case_io.o build/fdtd_coefficients.o -o $@

# Keep binaries from different GPU architectures from being silently reused.
# The pattern target removes the previous architecture marker, so changing
# CUDA_ARCH makes the binary prerequisite newer and forces a rebuild.
build/.cuda_arch_%:
	@mkdir -p build
	@rm -f build/.cuda_arch_*
	@touch $@

clean:
	rm -rf build
