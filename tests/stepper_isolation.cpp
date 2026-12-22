#include "fdtdx_cuda/cuda_stepper.hpp"
#include <cstdio>
#include <utility>

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  using namespace fdtdx_cuda;
  CaseData a, b;
  std::string error;
  auto failed = [&] { std::fprintf(stderr, "%s\n", error.c_str()); return 1; };
  if (!read_case_file(argv[1], a, &error) || !read_case_file(argv[2], b, &error))
    return failed();
  StepperOptions options;
  options.enable_cuda_graph = std::string(argv[5]) == "graph";
  CudaStepper first(std::move(a), options), second(std::move(b), options);
  if (!first.initialize(nullptr, nullptr, &error) ||
      !second.initialize(nullptr, nullptr, &error) ||
      !first.run(0, 3, &error) || !second.run(0, 3, &error) ||
      !first.copy_state(a, &error) || !second.copy_state(b, &error) ||
      !write_state_file(argv[3], a.shape, a, &error) ||
      !write_state_file(argv[4], b.shape, b, &error)) return failed();
  return 0;
}
