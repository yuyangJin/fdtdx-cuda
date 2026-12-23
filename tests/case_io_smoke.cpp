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
  fdtdx_cuda::CaseData domain_state;
  if (!fdtdx_cuda::read_case_file_domain(argv[1], domain_state, &error) ||
      domain_state.shape.nx != state.shape.nx ||
      domain_state.shape.ny != state.shape.ny ||
      domain_state.shape.nz != state.shape.nz ||
      domain_state.E != state.E || domain_state.H != state.H ||
      domain_state.psi_E != state.psi_E || domain_state.psi_H != state.psi_H ||
      domain_state.a != state.a || domain_state.b != state.b ||
      domain_state.inv_eps != state.inv_eps ||
      !domain_state.invk.empty() || !domain_state.inv_mu.empty() ||
      !domain_state.sigma_e.empty() || !domain_state.sigma_h.empty()) {
    std::cerr << (error.empty() ? "domain case projection mismatch" : error) << '\n';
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
