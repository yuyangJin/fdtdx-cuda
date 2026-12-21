#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct Header { std::int32_t nx, ny, nz; };
static_assert(sizeof(Header) == 12, "state header must be three int32 values");

static void usage(const char* program) {
  std::cerr << "usage: " << program
            << " output.bin nx ny nz [--pattern random|zero|constant|impulse]"
            << " [--seed integer] [--lossless]\n";
}

int main(int argc, char** argv) {
  if (argc < 5) { usage(argv[0]); return 1; }
  const std::string output = argv[1];
  const int nx = std::atoi(argv[2]);
  const int ny = std::atoi(argv[3]);
  const int nz = std::atoi(argv[4]);
  if (nx <= 0 || ny <= 0 || nz <= 0) {
    std::cerr << "grid dimensions must be positive\n";
    return 1;
  }
  std::string pattern = "random";
  std::uint32_t seed = 20261221u;
  bool lossless = false;
  for (int i = 5; i < argc; ++i) {
    if (std::strcmp(argv[i], "--lossless") == 0) {
      lossless = true;
    } else if (std::strcmp(argv[i], "--pattern") == 0 && i + 1 < argc) {
      pattern = argv[++i];
    } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      try { seed = static_cast<std::uint32_t>(std::stoul(argv[++i])); }
      catch (...) { std::cerr << "invalid seed\n"; return 1; }
    } else {
      usage(argv[0]); return 1;
    }
  }
  if (pattern != "random" && pattern != "zero" && pattern != "constant" && pattern != "impulse") {
    std::cerr << "unsupported pattern: " << pattern << "\n";
    return 1;
  }

  const std::size_t cells = static_cast<std::size_t>(nx) * ny * nz;
  const std::size_t field_count = 3 * cells;
  const std::size_t auxiliary_count = 6 * cells;
  std::vector<float> E(field_count), H(field_count), psi_E(auxiliary_count), psi_H(auxiliary_count);
  std::vector<float> a(auxiliary_count), b(auxiliary_count), inv_kappa(auxiliary_count);
  std::vector<float> inv_eps(field_count), inv_mu(field_count), sigma_E(field_count), sigma_H(field_count);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> field_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> psi_dist(-0.05f, 0.05f);
  std::uniform_real_distribution<float> alpha_dist(0.01f, 0.03f);
  std::uniform_real_distribution<float> kappa_dist(1.0f, 1.3f);
  std::uniform_real_distribution<float> sigma_dist(0.001f, 0.011f);
  std::uniform_real_distribution<float> inv_eps_dist(0.7f, 1.2f);
  std::uniform_real_distribution<float> inv_mu_dist(0.8f, 1.1f);
  std::uniform_real_distribution<float> conductivity_dist(0.0f, 0.02f);
  for (float& value : E) value = field_dist(rng);
  for (float& value : H) value = field_dist(rng);
  for (float& value : psi_E) value = psi_dist(rng);
  for (float& value : psi_H) value = psi_dist(rng);

  // These constants match SimulationConfig(resolution=5e-9, courant_factor=0.99)
  // used by the reference-case generator.  The resulting arrays are ordinary
  // runtime input, so the CUDA executable does not depend on this utility.
  constexpr float c0 = 299792458.0f;
  constexpr float eps0 = 8.8541878128e-12f;
  constexpr float courant = 0.99f / 1.7320508075688772f;
  constexpr float dt_over_eps0 = courant * 5.0e-9f / c0 / eps0;
  for (std::size_t q = 0; q < auxiliary_count; ++q) {
    const float alpha = alpha_dist(rng);
    const float kappa = kappa_dist(rng);
    const float sigma = sigma_dist(rng);
    const float exponent = -dt_over_eps0 * (sigma / kappa + alpha);
    b[q] = static_cast<float>(std::expm1(static_cast<double>(exponent)) + 1.0);
    const float denominator = sigma + alpha * kappa;
    a[q] = denominator == 0.0f ? 0.0f : (b[q] - 1.0f) * sigma / denominator / kappa;
    inv_kappa[q] = 1.0f / kappa;
  }
  for (std::size_t q = 0; q < field_count; ++q) {
    inv_eps[q] = inv_eps_dist(rng);
    inv_mu[q] = lossless ? 1.0f : inv_mu_dist(rng);
    sigma_E[q] = lossless ? 0.0f : conductivity_dist(rng);
    sigma_H[q] = lossless ? 0.0f : conductivity_dist(rng);
  }

  if (pattern == "zero") {
    std::fill(E.begin(), E.end(), 0.0f); std::fill(H.begin(), H.end(), 0.0f);
    std::fill(psi_E.begin(), psi_E.end(), 0.0f); std::fill(psi_H.begin(), psi_H.end(), 0.0f);
  } else if (pattern == "constant") {
    std::fill(E.begin(), E.end(), 0.25f); std::fill(H.begin(), H.end(), -0.375f);
    std::fill(psi_E.begin(), psi_E.end(), 0.0125f); std::fill(psi_H.begin(), psi_H.end(), -0.0175f);
  } else if (pattern == "impulse") {
    std::fill(E.begin(), E.end(), 0.0f); std::fill(H.begin(), H.end(), 0.0f);
    std::fill(psi_E.begin(), psi_E.end(), 0.0f); std::fill(psi_H.begin(), psi_H.end(), 0.0f);
    const std::size_t center = (static_cast<std::size_t>(nx / 2) * ny + ny / 2) * nz + nz / 2;
    E[center] = 1.0f;
    const std::size_t shifted = (static_cast<std::size_t>((nx / 2 + 1) % nx) * ny + (ny / 2 + 2) % ny) * nz + (nz / 2 + 1) % nz;
    H[2 * cells + shifted] = -0.75f;
  }

  std::ofstream file(output, std::ios::binary);
  if (!file) { std::cerr << "cannot open output: " << output << "\n"; return 1; }
  const Header header{nx, ny, nz};
  file.write(reinterpret_cast<const char*>(&header), sizeof(header));
  auto write = [&file](const std::vector<float>& values) {
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
  };
  write(E); write(H); write(psi_E); write(psi_H); write(a); write(b); write(inv_kappa);
  write(inv_eps); write(inv_mu); write(sigma_E); write(sigma_H);
  if (!file) { std::cerr << "failed while writing output\n"; return 1; }
  std::cout << "generated=" << output << " shape=" << nx << 'x' << ny << 'x' << nz
            << " pattern=" << pattern << " lossless=" << (lossless ? "true" : "false") << '\n';
  return 0;
}
