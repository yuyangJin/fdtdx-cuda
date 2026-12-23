CUDA_ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS ?= -O3 --fmad=false -arch=$(CUDA_ARCH)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17

.PHONY: all clean
all: build/fdtd_step_kernel build/fdtd_multi_gpu build/fdtd_case_generator build/libfdtd_cuda_stepper.a build/bic_transmission

build/fdtd_step_kernel: src/cuda/fdtd_step_kernel.cu include/fdtdx_cuda/bic_transmission.hpp include/fdtdx_cuda/pillar_response.hpp src/cuda/bic_empty.cuh src/cuda/bic.cuh src/cuda/bic_detector.cuh src/cuda/fdtd_kernels.cuh src/cuda/gaussian_plane.cuh src/cuda/pillar.cuh include/fdtdx_cuda/pillar_geometry.hpp src/cuda/supercell.cuh src/cuda/time_block.cuh build/fdtd_case_io.o build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Xcompiler=-ffp-contract=off -Xcompiler=-pthread $< build/fdtd_case_io.o -Iinclude -o $@

build/cuda_stepper.o: src/cuda/cuda_stepper.cu src/cuda/field_probe.cuh src/cuda/fdtd_kernels.cuh include/fdtdx_cuda/cuda_stepper.hpp include/fdtdx_cuda/on_off_switch.hpp include/fdtdx_cuda/case_io.hpp build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Isrc/cuda -Iinclude -dc $< -o $@

build/libfdtd_cuda_stepper.a: build/cuda_stepper.o
	$(NVCC) -lib $^ -o $@

build/fdtd_cpp_stepper_smoke: tests/cuda_stepper_smoke.cpp build/libfdtd_cuda_stepper.a build/fdtd_case_io.o
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 $< build/libfdtd_cuda_stepper.a build/fdtd_case_io.o -Iinclude -o $@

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

build/plane_samples: tests/plane_samples.cu src/cuda/gaussian_plane.cuh build/.cuda_arch_$(CUDA_ARCH)
	$(NVCC) $(NVCCFLAGS) -Isrc/cuda $< -o $@

build/stepper_isolation: tests/stepper_isolation.cpp build/libfdtd_cuda_stepper.a build/fdtd_case_io.o
	$(NVCC) -O3 -std=c++17 $^ -Iinclude -o $@

build/pillar_material: tests/pillar_material.cu src/cuda/pillar.cuh include/fdtdx_cuda/pillar_geometry.hpp build/.cuda_arch_$(CUDA_ARCH)
	$(NVCC) $(NVCCFLAGS) -Isrc/cuda -Iinclude $< -o $@

build/bic_material: tests/bic_material.cu src/cuda/bic.cuh src/cuda/pillar.cuh src/cuda/fdtd_kernels.cuh include/fdtdx_cuda/pillar_geometry.hpp build/.cuda_arch_$(CUDA_ARCH)
	$(NVCC) $(NVCCFLAGS) -Isrc/cuda -Iinclude $< -o $@

build/bic_detector: src/cuda/time_block.cuh

build/bic_detector build/large_empty_detector: build/%: tests/%.cu src/cuda/bic_empty.cuh src/cuda/bic.cuh src/cuda/bic_detector.cuh src/cuda/fdtd_kernels.cuh src/cuda/pillar.cuh include/fdtdx_cuda/pillar_geometry.hpp build/.cuda_arch_$(CUDA_ARCH)
	$(NVCC) $(NVCCFLAGS) -Isrc/cuda -Iinclude $< -o $@

build/bic_transmission: src/tools/bic_transmission.cpp include/fdtdx_cuda/bic_transmission.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -ffp-contract=off -Iinclude $< -o $@

build/field_probe: tests/field_probe.cpp build/libfdtd_cuda_stepper.a build/fdtd_case_io.o
	$(NVCC) -O3 -std=c++17 $^ -Iinclude -o $@

build/benchmark_probe_history: tests/benchmark_probe_history.cpp build/libfdtd_cuda_stepper.a build/fdtd_case_io.o
	$(NVCC) -O3 -std=c++17 $^ -Iinclude -o $@

build/stepper_plane: tests/stepper_plane.cpp build/libfdtd_cuda_stepper.a build/fdtd_case_io.o
	$(NVCC) -O3 -std=c++17 $^ -Iinclude -o $@

build/benchmark_spectrum: tests/benchmark_spectrum.cpp build/libfdtd_cuda_stepper.a build/fdtd_case_io.o
	$(NVCC) -O3 -std=c++17 $^ -Iinclude -o $@

build/on_off_switch: tests/on_off_switch.cpp include/fdtdx_cuda/on_off_switch.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -ffp-contract=off -Iinclude $< -o $@

build/spatial_phasor: tests/spatial_phasor.cpp build/libfdtd_cuda_stepper.a build/fdtd_case_io.o
	$(NVCC) -O3 -std=c++17 $^ -Iinclude -o $@

build/dual_domain_precision: tests/dual_domain_precision.cu src/cuda/domain_decomp.cuh src/cuda/fdtd_kernels.cuh build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Isrc/cuda -Iinclude $< -o $@

build/dual_domain_plane_major_precision: tests/dual_domain_plane_major_precision.cu src/cuda/domain_decomp.cuh src/cuda/fdtd_kernels.cuh build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Isrc/cuda -Iinclude $< -o $@

build/dual_domain_case_benchmark: tests/dual_domain_case_benchmark.cu src/cuda/domain_decomp.cuh src/cuda/fdtd_kernels.cuh build/fdtd_case_io.o build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Isrc/cuda -Iinclude $< build/fdtd_case_io.o -o $@

build/dual_domain_case_source_precision: tests/dual_domain_case_source_precision.cu src/cuda/domain_decomp.cuh src/cuda/fdtd_kernels.cuh build/fdtd_case_io.o build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Isrc/cuda -Iinclude $< build/fdtd_case_io.o -o $@


build/dual_domain_case_source_interleaved_precision: tests/dual_domain_case_source_interleaved_precision.cu src/cuda/domain_decomp.cuh src/cuda/fdtd_kernels.cuh build/fdtd_case_io.o build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Isrc/cuda -Iinclude $< build/fdtd_case_io.o -o $@

build/fdtd_multi_gpu: src/tools/fdtd_multi_gpu.cu src/cuda/domain_decomp.cuh src/cuda/fdtd_kernels.cuh build/fdtd_case_io.o build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Isrc/cuda -Iinclude $< build/fdtd_case_io.o -o $@
