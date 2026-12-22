#include "fdtdx_cuda/case_io.hpp"
#include "fdtdx_cuda/cuda_stepper.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 4 || argc > 7) {
    std::fprintf(stderr, "usage: %s case.bin output.bin steps [source.bin] [detector.bin] [--cuda-graph]\n", argv[0]);
    return 2;
  }
  fdtdx_cuda::CaseData input;
  std::string error;
  if (!fdtdx_cuda::read_case_file(argv[1], input, &error)) {
    std::fprintf(stderr, "read case failed: %s\n", error.c_str());
    return 1;
  }
  fdtdx_cuda::SourceData source;
  fdtdx_cuda::DetectorData detector;
  const fdtdx_cuda::SourceData* source_ptr = nullptr;
  const fdtdx_cuda::DetectorData* detector_ptr = nullptr;
  const bool use_graph = argc >= 5 && std::strcmp(argv[argc - 1], "--cuda-graph") == 0;
  const int data_argc = use_graph ? argc - 1 : argc;
  if (argc > 6 && !use_graph) {
    std::fprintf(stderr, "unknown optional argument: %s\n", argv[argc - 1]);
    return 2;
  }
  if (data_argc >= 5) {
    if (!fdtdx_cuda::read_source_file(argv[4], source, &error)) {
      std::fprintf(stderr, "read source failed: %s\n", error.c_str());
      return 1;
    }
    source_ptr = &source;
  }
  if (data_argc >= 6) {
    if (!fdtdx_cuda::read_detector_file(argv[5], detector, &error)) {
      std::fprintf(stderr, "read detector failed: %s\n", error.c_str());
      return 1;
    }
    detector_ptr = &detector;
  }
  int steps = std::atoi(argv[3]);
  if (steps < 0) {
    std::fprintf(stderr, "steps must be non-negative\n");
    return 2;
  }
  fdtdx_cuda::StepperOptions options;
  options.enable_cuda_graph = use_graph;
  options.enable_sparse_psi = std::getenv("FDTD_DENSE_PSI") == nullptr;
  fdtdx_cuda::CudaStepper stepper(std::move(input), options);
  if (!stepper.initialize(source_ptr, detector_ptr, &error) ||
      !stepper.run(0, steps, &error)) {
    std::fprintf(stderr, "stepper failed: %s\n", error.c_str());
    return 1;
  }
  std::printf("sparse_psi=%d\n",stepper.uses_sparse_psi());
  fdtdx_cuda::CaseData output;
  if (!stepper.copy_state(output, &error) ||
      !fdtdx_cuda::write_state_file(argv[2], output.shape, output, &error)) {
    std::fprintf(stderr, "write state failed: %s\n", error.c_str());
    return 1;
  }
  std::vector<float> phasor;
  if (detector_ptr && !stepper.copy_detector_phasor(phasor, &error)) {
    std::fprintf(stderr, "copy detector failed: %s\n", error.c_str());
    return 1;
  }
  if (detector_ptr) {
    std::ofstream phasor_file(std::string(argv[2]) + ".phasor", std::ios::binary);
    phasor_file.write(reinterpret_cast<const char*>(phasor.data()),
                      static_cast<std::streamsize>(phasor.size() * sizeof(float)));
    if (!phasor_file) {
      std::fprintf(stderr, "write detector phasor failed\n");
      return 1;
    }
  }
  std::fprintf(stderr, "cpp_stepper_steps=%d kernel_s=%.9f\n", stepper.current_step(),
               stepper.kernel_seconds(&error));
  if (!error.empty()) {
    std::fprintf(stderr, "timing failed: %s\n", error.c_str());
    return 1;
  }
  std::printf("cpp_stepper_smoke_passed=true steps=%d\n", steps);
  return 0;
}
