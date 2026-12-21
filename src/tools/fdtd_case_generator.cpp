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
            << " [--seed integer] [--lossless]"
            << " [--pml-width W]"
            << " [--source source.bin --source-steps N --source-z K]"
            << " [--source-waveform impulse|gaussian|sinusoid]"
            << " [--source-component Ex|Ey|Ez|Hx|Hy|Hz]"
            << " [--source-profile point|uniform]"
            << " [--source-amplitude A --source-center T --source-width W --source-period P]"
            << " [--detector detector.bin --detector-steps N --monitor-z K]\n";
}

static int source_component_index(const std::string& component) {
  if (component == "Ex") return 0;
  if (component == "Ey") return 1;
  if (component == "Ez") return 2;
  if (component == "Hx") return 3;
  if (component == "Hy") return 4;
  if (component == "Hz") return 5;
  return -1;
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
  int pml_width = 0;
  std::string source_output, detector_output;
  int source_steps = 0, source_z = -1, detector_steps = 0, monitor_z = -1;
  std::string source_waveform = "impulse";
  std::string source_component = "Ex";
  std::string source_profile = "point";
  float source_amplitude = 1.0f;
  float source_center = -1.0f;
  float source_width = -1.0f;
  float source_period = -1.0f;
  for (int i = 5; i < argc; ++i) {
    if (std::strcmp(argv[i], "--lossless") == 0) {
      lossless = true;
    } else if (std::strcmp(argv[i], "--pattern") == 0 && i + 1 < argc) {
      pattern = argv[++i];
    } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      try { seed = static_cast<std::uint32_t>(std::stoul(argv[++i])); }
      catch (...) { std::cerr << "invalid seed\n"; return 1; }
    } else if (std::strcmp(argv[i], "--pml-width") == 0 && i + 1 < argc) {
      pml_width = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--source") == 0 && i + 1 < argc) {
      source_output = argv[++i];
    } else if (std::strcmp(argv[i], "--source-steps") == 0 && i + 1 < argc) {
      source_steps = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--source-z") == 0 && i + 1 < argc) {
      source_z = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--source-waveform") == 0 && i + 1 < argc) {
      source_waveform = argv[++i];
    } else if (std::strcmp(argv[i], "--source-component") == 0 && i + 1 < argc) {
      source_component = argv[++i];
    } else if (std::strcmp(argv[i], "--source-profile") == 0 && i + 1 < argc) {
      source_profile = argv[++i];
    } else if (std::strcmp(argv[i], "--source-amplitude") == 0 && i + 1 < argc) {
      source_amplitude = std::strtof(argv[++i], nullptr);
    } else if (std::strcmp(argv[i], "--source-center") == 0 && i + 1 < argc) {
      source_center = std::strtof(argv[++i], nullptr);
    } else if (std::strcmp(argv[i], "--source-width") == 0 && i + 1 < argc) {
      source_width = std::strtof(argv[++i], nullptr);
    } else if (std::strcmp(argv[i], "--source-period") == 0 && i + 1 < argc) {
      source_period = std::strtof(argv[++i], nullptr);
    } else if (std::strcmp(argv[i], "--detector") == 0 && i + 1 < argc) {
      detector_output = argv[++i];
    } else if (std::strcmp(argv[i], "--detector-steps") == 0 && i + 1 < argc) {
      detector_steps = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--monitor-z") == 0 && i + 1 < argc) {
      monitor_z = std::atoi(argv[++i]);
    } else {
      usage(argv[0]); return 1;
    }
  }
  if (pattern != "random" && pattern != "zero" && pattern != "constant" && pattern != "impulse") {
    std::cerr << "unsupported pattern: " << pattern << "\n";
    return 1;
  }
  if (source_waveform != "impulse" && source_waveform != "gaussian" && source_waveform != "sinusoid") {
    std::cerr << "unsupported source waveform: " << source_waveform << "\n";
    return 1;
  }
  const int source_component_id = source_component_index(source_component);
  if (source_component_id < 0) {
    std::cerr << "source component must be Ex, Ey, Ez, Hx, Hy, or Hz\n";
    return 1;
  }
  if (source_profile != "point" && source_profile != "uniform") {
    std::cerr << "source profile must be point or uniform\n";
    return 1;
  }
  if (pml_width < 0 || pml_width > nz / 2) {
    std::cerr << "pml width must be between zero and floor(nz/2)\n";
    return 1;
  }
  if (!source_output.empty() && (source_steps <= 0 || source_z < 0 || source_z >= nz)) {
    std::cerr << "source requires positive steps and an in-range z plane\n";
    return 1;
  }
  if (source_amplitude == 0.0f || !std::isfinite(source_amplitude)) {
    std::cerr << "source amplitude must be finite and non-zero\n";
    return 1;
  }
  if (source_width == 0.0f || (source_width > 0.0f && !std::isfinite(source_width))) {
    std::cerr << "source width must be finite and non-zero when provided\n";
    return 1;
  }
  if (source_period == 0.0f || (source_period > 0.0f && !std::isfinite(source_period))) {
    std::cerr << "source period must be finite and non-zero when provided\n";
    return 1;
  }
  if (!detector_output.empty() &&
      (detector_steps <= 0 || monitor_z < 0 || monitor_z + 1 >= nz)) {
    std::cerr << "detector requires positive steps and an interior z plane\n";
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
  if (pml_width > 0) {
    // Build a simple z-directed CPML profile with zero coefficients in the
    // interior.  This is useful for exercising the same auxiliary-state
    // layout as fdtdx without requiring Python object placement at runtime.
    for (std::size_t cell = 0; cell < cells; ++cell) {
      const int k = static_cast<int>(cell % static_cast<std::size_t>(nz));
      const int distance = std::min(k, nz - 1 - k);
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

  const std::size_t plane = static_cast<std::size_t>(nx) * ny;
  if (!source_output.empty()) {
    std::vector<float> source_e(static_cast<std::size_t>(source_steps) * 3 * plane, 0.0f);
    std::vector<float> source_h(source_e.size(), 0.0f);
    const std::size_t center = static_cast<std::size_t>(nx / 2) * ny + ny / 2;
    const float center_time = source_center >= 0.0f
        ? source_center
        : (source_waveform == "gaussian" ? 0.5f * static_cast<float>(source_steps - 1) : 0.0f);
    const float width = source_width > 0.0f
        ? source_width
        : std::max(1.0f, static_cast<float>(source_steps) / 6.0f);
    const float period = source_period > 0.0f
        ? source_period
        : std::max(2.0f, static_cast<float>(source_steps));
    for (int step = 0; step < source_steps; ++step) {
      float value = 0.0f;
      if (source_waveform == "impulse") {
        value = step == 0 ? source_amplitude : 0.0f;
      } else if (source_waveform == "gaussian") {
        const double normalized = (static_cast<double>(step) - center_time) / width;
        value = static_cast<float>(static_cast<double>(source_amplitude) *
                                   std::exp(-0.5 * normalized * normalized));
      } else {
        const double phase = 2.0 * 3.14159265358979323846 *
                             static_cast<double>(step) / period;
        value = static_cast<float>(static_cast<double>(source_amplitude) * std::sin(phase));
      }
      const std::size_t step_offset = static_cast<std::size_t>(step) * 3 * plane;
      const std::size_t component_offset = static_cast<std::size_t>(source_component_id % 3) * plane;
      if (source_profile == "uniform") {
        for (std::size_t q = 0; q < plane; ++q) {
          if (source_component_id < 3) source_e[step_offset + component_offset + q] = value;
          else source_h[step_offset + component_offset + q] = value;
        }
      } else {
        const std::size_t q = step_offset + component_offset + center;
        if (source_component_id < 3) source_e[q] = value;
        else source_h[q] = value;
      }
    }
    std::ofstream source(source_output, std::ios::binary);
    if (!source) { std::cerr << "cannot open source output: " << source_output << '\n'; return 1; }
    source.write(reinterpret_cast<const char*>(&header), sizeof(header));
    source.write(reinterpret_cast<const char*>(&source_steps), sizeof(source_steps));
    source.write(reinterpret_cast<const char*>(&source_z), sizeof(source_z));
    source.write(reinterpret_cast<const char*>(source_e.data()),
                 static_cast<std::streamsize>(source_e.size() * sizeof(float)));
    source.write(reinterpret_cast<const char*>(source_h.data()),
                 static_cast<std::streamsize>(source_h.size() * sizeof(float)));
    if (!source) { std::cerr << "failed while writing source output\n"; return 1; }
  }
  if (!detector_output.empty()) {
    constexpr float pi = 3.14159265358979323846f;
    std::vector<float> phase(static_cast<std::size_t>(detector_steps) * 2);
    for (int step = 0; step < detector_steps; ++step) {
      const float angle = 2.0f * pi * static_cast<float>(step) /
                          static_cast<float>(std::max(detector_steps, 1));
      phase[2 * step] = std::cos(angle);
      phase[2 * step + 1] = std::sin(angle);
    }
    std::ofstream detector(detector_output, std::ios::binary);
    if (!detector) { std::cerr << "cannot open detector output: " << detector_output << '\n'; return 1; }
    detector.write(reinterpret_cast<const char*>(&header), sizeof(header));
    detector.write(reinterpret_cast<const char*>(&detector_steps), sizeof(detector_steps));
    detector.write(reinterpret_cast<const char*>(&monitor_z), sizeof(monitor_z));
    detector.write(reinterpret_cast<const char*>(phase.data()),
                   static_cast<std::streamsize>(phase.size() * sizeof(float)));
    if (!detector) { std::cerr << "failed while writing detector output\n"; return 1; }
  }
  std::cout << "generated=" << output << " shape=" << nx << 'x' << ny << 'x' << nz
            << " pattern=" << pattern << " lossless=" << (lossless ? "true" : "false")
            << " pml_width=" << pml_width;
  if (!source_output.empty()) std::cout << " source=" << source_output;
  if (!source_output.empty()) {
    std::cout << " source_waveform=" << source_waveform
              << " source_component=" << source_component
              << " source_profile=" << source_profile;
  }
  if (!detector_output.empty()) std::cout << " detector=" << detector_output;
  std::cout << '\n';
  return 0;
}
