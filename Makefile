CUDA_ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS ?= -O3 --fmad=false -arch=$(CUDA_ARCH)

.PHONY: all clean
all: build/fdtd_step_kernel

build/fdtd_step_kernel: src/cuda/fdtd_step_kernel.cu build/.cuda_arch_$(CUDA_ARCH)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) $< -o $@

# Keep binaries from different GPU architectures from being silently reused.
# The pattern target removes the previous architecture marker, so changing
# CUDA_ARCH makes the binary prerequisite newer and forces a rebuild.
build/.cuda_arch_%:
	@mkdir -p build
	@rm -f build/.cuda_arch_*
	@touch $@

clean:
	rm -rf build
