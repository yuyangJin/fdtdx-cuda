cmake_minimum_required(VERSION 3.24)
project(fdtdx_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures to compile")

add_executable(fdtd_step_kernel src/cuda/fdtd_step_kernel.cu)
target_compile_options(fdtd_step_kernel PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --fmad=false>)
set_target_properties(fdtd_step_kernel PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON)

add_executable(fdtd_case_generator src/tools/fdtd_case_generator.cpp)
target_compile_options(fdtd_case_generator PRIVATE -O3)
