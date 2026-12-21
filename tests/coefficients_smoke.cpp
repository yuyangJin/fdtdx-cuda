#include "fdtdx_cuda/coefficients.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <string>

int main() {
  const fdtdx_cuda::GridShape shape{5, 4, 8};
  std::mt19937 rng(20261222u);
  std::vector<float> a, b, inv_kappa, inv_eps, inv_mu, sigma_e, sigma_h;
  std::string error;
  if (!fdtdx_cuda::generate_cpml_coefficients(shape, 2, rng, a, b, inv_kappa, &error) ||
      !fdtdx_cuda::generate_material_coefficients(shape, true, rng, inv_eps, inv_mu,
                                                  sigma_e, sigma_h, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  const std::size_t cells = fdtdx_cuda::cell_count(shape);
  if (a.size() != 6 * cells || b.size() != 6 * cells || inv_kappa.size() != 6 * cells ||
      inv_eps.size() != 3 * cells || inv_mu.size() != 3 * cells) return 2;
  for (int i = 0; i < shape.nx; ++i) for (int j = 0; j < shape.ny; ++j)
    for (int k = 2; k < shape.nz - 2; ++k) {
      const std::size_t cell = (static_cast<std::size_t>(i) * shape.ny + j) * shape.nz + k;
      for (int component = 0; component < 6; ++component) {
        const std::size_t q = static_cast<std::size_t>(component) * cells + cell;
        if (a[q] != 0.0f || b[q] != 1.0f || inv_kappa[q] != 1.0f) return 3;
      }
    }
  for (std::size_t q = 0; q < inv_mu.size(); ++q) {
    if (inv_mu[q] != 1.0f || sigma_e[q] != 0.0f || sigma_h[q] != 0.0f ||
        !std::isfinite(inv_eps[q])) return 4;
  }
  std::cout << "coefficients_smoke_passed=true cells=" << cells << '\n';
}
