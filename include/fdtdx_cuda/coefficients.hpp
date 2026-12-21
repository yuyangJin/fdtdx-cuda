#pragma once

#include "fdtdx_cuda/case_io.hpp"

#include <random>
#include <string>
#include <vector>

namespace fdtdx_cuda {

// Generate the six CPML coefficient components in component-major,
// z-contiguous layout. The RNG is supplied by the caller so field, CPML, and
// material generation can preserve one explicitly controlled sequence.
bool generate_cpml_coefficients(const GridShape& shape, int pml_width,
                                std::mt19937& rng, std::vector<float>& a,
                                std::vector<float>& b, std::vector<float>& inv_kappa,
                                std::string* error = nullptr);

// Generate isotropic material coefficients for the three field components.
// lossless=true produces inv_mu=1 and zero conductivities, matching the
// existing C++ case generator contract.
bool generate_material_coefficients(const GridShape& shape, bool lossless,
                                   std::mt19937& rng, std::vector<float>& inv_eps,
                                   std::vector<float>& inv_mu,
                                   std::vector<float>& sigma_e,
                                   std::vector<float>& sigma_h,
                                   std::string* error = nullptr);

}  // namespace fdtdx_cuda
