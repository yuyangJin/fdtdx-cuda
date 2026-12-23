#include "fdtdx_cuda/case_io.hpp"

#include <cstring>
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
  fdtdx_cuda::MappedDomainCaseData mapped_domain;
  if (!fdtdx_cuda::map_domain_case_file(argv[1], mapped_domain, &error) ||
      mapped_domain.shape.nx != state.shape.nx ||
      mapped_domain.shape.ny != state.shape.ny ||
      mapped_domain.shape.nz != state.shape.nz ||
      std::memcmp(mapped_domain.E, state.E.data(), state.E.size() * sizeof(float)) != 0 ||
      std::memcmp(mapped_domain.H, state.H.data(), state.H.size() * sizeof(float)) != 0 ||
      std::memcmp(mapped_domain.psi_E, state.psi_E.data(), state.psi_E.size() * sizeof(float)) != 0 ||
      std::memcmp(mapped_domain.psi_H, state.psi_H.data(), state.psi_H.size() * sizeof(float)) != 0 ||
      std::memcmp(mapped_domain.a, state.a.data(), state.a.size() * sizeof(float)) != 0 ||
      std::memcmp(mapped_domain.b, state.b.data(), state.b.size() * sizeof(float)) != 0 ||
      std::memcmp(mapped_domain.inv_eps, state.inv_eps.data(), state.inv_eps.size() * sizeof(float)) != 0) {
    std::cerr << (error.empty() ? "mapped domain case mismatch" : error) << '\n';
    fdtdx_cuda::release_mapped_domain_case(mapped_domain);
    return 1;
  }
  fdtdx_cuda::release_mapped_domain_case(mapped_domain);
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
