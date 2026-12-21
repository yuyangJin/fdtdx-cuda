CUDA_ARCH ?= sm_80
NVCC ?= nvcc
NVCCFLAGS ?= -O3 --fmad=false -arch=$(CUDA_ARCH)

.PHONY: all clean
all: build/fdtd_step_kernel

build/fdtd_step_kernel: src/cuda/fdtd_step_kernel.cu
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf build
