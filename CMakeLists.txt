cmake_minimum_required(VERSION 3.24)
project(fdtdx_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures to compile")

add_library(fdtd_case_io STATIC src/host/case_io.cpp)
target_include_directories(fdtd_case_io PUBLIC include)
target_compile_options(fdtd_case_io PRIVATE -O3)
add_library(fdtd_coefficients STATIC src/host/coefficients.cpp)
target_include_directories(fdtd_coefficients PUBLIC include)
target_link_libraries(fdtd_coefficients PUBLIC fdtd_case_io)
target_compile_options(fdtd_coefficients PRIVATE -O3)

add_executable(fdtd_step_kernel src/cuda/fdtd_step_kernel.cu)
target_include_directories(fdtd_step_kernel PRIVATE include)
find_package(Threads REQUIRED)
target_link_libraries(fdtd_step_kernel PRIVATE fdtd_case_io Threads::Threads)
target_compile_options(fdtd_step_kernel PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --fmad=false -Xcompiler=-ffp-contract=off>)
set_target_properties(fdtd_step_kernel PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON)

# Standalone two-GPU z-domain CLI.  It uses the same binary case/state format
# as fdtd_step_kernel and has no Python or JAX runtime dependency.
add_executable(fdtd_multi_gpu src/tools/fdtd_multi_gpu.cu)
target_include_directories(fdtd_multi_gpu PRIVATE include src/cuda)
target_link_libraries(fdtd_multi_gpu PRIVATE fdtd_case_io Threads::Threads)
target_compile_options(fdtd_multi_gpu PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --fmad=false -Xcompiler=-ffp-contract=off>)
set_target_properties(fdtd_multi_gpu PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON)

# Reusable pure C++/CUDA object API.  This target shares the exact kernel
# definitions with the CLI stepper but exposes them through CudaStepper rather
# than requiring a subprocess and binary files for every run.
add_library(fdtd_cuda_stepper STATIC src/cuda/cuda_stepper.cu)
target_include_directories(fdtd_cuda_stepper PUBLIC include PRIVATE src/cuda)
target_link_libraries(fdtd_cuda_stepper PUBLIC fdtd_case_io)
target_compile_options(fdtd_cuda_stepper PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --fmad=false>)
set_target_properties(fdtd_cuda_stepper PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON)

add_executable(fdtd_cpp_stepper_smoke tests/cuda_stepper_smoke.cpp)
target_include_directories(fdtd_cpp_stepper_smoke PRIVATE include)
target_link_libraries(fdtd_cpp_stepper_smoke PRIVATE fdtd_cuda_stepper fdtd_case_io)

add_executable(fdtd_case_generator src/tools/fdtd_case_generator.cpp)
target_include_directories(fdtd_case_generator PRIVATE include)
target_link_libraries(fdtd_case_generator PRIVATE fdtd_case_io fdtd_coefficients)
target_compile_options(fdtd_case_generator PRIVATE -O3)

add_executable(stepper_isolation tests/stepper_isolation.cpp)
target_link_libraries(stepper_isolation PRIVATE fdtd_cuda_stepper)

add_executable(bic_transmission src/tools/bic_transmission.cpp)
target_include_directories(bic_transmission PRIVATE include)
target_compile_options(bic_transmission PRIVATE -O3 -ffp-contract=off)

add_executable(field_probe tests/field_probe.cpp)
target_link_libraries(field_probe PRIVATE fdtd_cuda_stepper)

add_executable(on_off_switch tests/on_off_switch.cpp)
target_include_directories(on_off_switch PRIVATE include)
target_compile_options(on_off_switch PRIVATE -ffp-contract=off)

add_executable(stepper_plane tests/stepper_plane.cpp)
target_link_libraries(stepper_plane PRIVATE fdtd_cuda_stepper)

add_executable(benchmark_spectrum tests/benchmark_spectrum.cpp)
target_link_libraries(benchmark_spectrum PRIVATE fdtd_cuda_stepper)

add_executable(spatial_phasor tests/spatial_phasor.cpp)
target_link_libraries(spatial_phasor PRIVATE fdtd_cuda_stepper)
