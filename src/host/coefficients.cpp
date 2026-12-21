#include "fdtdx_cuda/coefficients.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace fdtdx_cuda {
namespace {

bool fail(std::string* error, const char* message) {
  if (error != nullptr) *error = message;
  return false;
}

constexpr float c0 = 299792458.0f;
constexpr float eps0 = 8.8541878128e-12f;
constexpr float courant = 0.99f / 1.7320508075688772f;
constexpr float dt_over_eps0 = courant * 5.0e-9f / c0 / eps0;

}  // namespace

bool generate_cpml_coefficients(const GridShape& shape, int pml_width,
                                std::mt19937& rng, std::vector<float>& a,
                                std::vector<float>& b, std::vector<float>& inv_kappa,
                                std::string* error) {
  const std::size_t cells = cell_count(shape);
  if (cells == 0 || pml_width < 0 || pml_width > shape.nz / 2) {
    return fail(error, "invalid CPML specification");
  }
  const std::size_t count = 6 * cells;
  a.resize(count);
  b.resize(count);
  inv_kappa.resize(count);
  std::uniform_real_distribution<float> alpha_dist(0.01f, 0.03f);
  std::uniform_real_distribution<float> kappa_dist(1.0f, 1.3f);
  std::uniform_real_distribution<float> sigma_dist(0.001f, 0.011f);
  for (std::size_t q = 0; q < count; ++q) {
    const float alpha = alpha_dist(rng);
    const float kappa = kappa_dist(rng);
    const float sigma = sigma_dist(rng);
    const float exponent = -dt_over_eps0 * (sigma / kappa + alpha);
    b[q] = static_cast<float>(std::expm1(static_cast<double>(exponent)) + 1.0);
    const float denominator = sigma + alpha * kappa;
    a[q] = denominator == 0.0f ? 0.0f : (b[q] - 1.0f) * sigma / denominator / kappa;
    inv_kappa[q] = 1.0f / kappa;
  }
  if (pml_width > 0) {
    for (std::size_t cell = 0; cell < cells; ++cell) {
      const int k = static_cast<int>(cell % static_cast<std::size_t>(shape.nz));
      const int distance = std::min(k, shape.nz - 1 - k);
      const float normalized = distance < pml_width
          ? static_cast<float>(pml_width - distance) / static_cast<float>(pml_width)
          : 0.0f;
      const float profile = normalized * normalized * normalized;
      const float sigma = 0.02f * profile;
      const float kappa = 1.0f + 0.3f * profile;
      const float alpha = 0.01f * profile;
      const float exponent = -dt_over_eps0 * (sigma / kappa + alpha);
      const float b_value = static_cast<float>(std::expm1(static_cast<double>(exponent)) + 1.0);
      const float denominator = sigma + alpha * kappa;
      const float a_value = denominator == 0.0f ? 0.0f :
          (b_value - 1.0f) * sigma / denominator / kappa;
      for (int component = 0; component < 6; ++component) {
        const std::size_t q = static_cast<std::size_t>(component) * cells + cell;
        a[q] = a_value;
        b[q] = b_value;
        inv_kappa[q] = 1.0f / kappa;
      }
    }
  }
  return true;
}

bool generate_material_coefficients(const GridShape& shape, bool lossless,
                                   std::mt19937& rng, std::vector<float>& inv_eps,
                                   std::vector<float>& inv_mu,
                                   std::vector<float>& sigma_e,
                                   std::vector<float>& sigma_h,
                                   std::string* error) {
  const std::size_t cells = cell_count(shape);
  if (cells == 0) return fail(error, "invalid material specification");
  const std::size_t count = 3 * cells;
  inv_eps.resize(count);
  inv_mu.resize(count);
  sigma_e.resize(count);
  sigma_h.resize(count);
  std::uniform_real_distribution<float> inv_eps_dist(0.7f, 1.2f);
  std::uniform_real_distribution<float> inv_mu_dist(0.8f, 1.1f);
  std::uniform_real_distribution<float> conductivity_dist(0.0f, 0.02f);
  for (std::size_t q = 0; q < count; ++q) {
    inv_eps[q] = inv_eps_dist(rng);
    inv_mu[q] = lossless ? 1.0f : inv_mu_dist(rng);
    sigma_e[q] = lossless ? 0.0f : conductivity_dist(rng);
    sigma_h[q] = lossless ? 0.0f : conductivity_dist(rng);
  }
  return true;
}

}  // namespace fdtdx_cuda
