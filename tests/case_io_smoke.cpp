#include "fdtdx_cuda/case_io.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  fdtdx_cuda::CaseData state;
  std::string error;
  if (!fdtdx_cuda::read_case_file(argv[1], state, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  if (!fdtdx_cuda::write_state_file(argv[2], state.shape, state, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  if (!fdtdx_cuda::write_case_file(argv[3], state, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  std::cout << "case_io_shape=" << state.shape.nx << 'x' << state.shape.ny << 'x'
            << state.shape.nz << " cells=" << fdtdx_cuda::cell_count(state.shape) << '\n';
  return 0;
}
