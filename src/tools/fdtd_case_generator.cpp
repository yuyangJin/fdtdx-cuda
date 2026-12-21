#include "fdtdx_cuda/case_io.hpp"
#include "fdtdx_cuda/coefficients.hpp"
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

using Header = fdtdx_cuda::GridShape;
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

  const Header header{nx, ny, nz};
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> field_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> psi_dist(-0.05f, 0.05f);
  for (float& value : E) value = field_dist(rng);
  for (float& value : H) value = field_dist(rng);
  for (float& value : psi_E) value = psi_dist(rng);
  for (float& value : psi_H) value = psi_dist(rng);

  // The coefficient API preserves the reference generator's RNG order and
  // float32 equations while making material/CPML construction reusable.
  std::string coefficient_error;
  if (!fdtdx_cuda::generate_cpml_coefficients(header, pml_width, rng, a, b,
                                              inv_kappa, &coefficient_error) ||
      !fdtdx_cuda::generate_material_coefficients(header, lossless, rng, inv_eps,
                                                  inv_mu, sigma_E, sigma_H,
                                                  &coefficient_error)) {
    std::cerr << coefficient_error << '\n';
    return 1;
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
  file.write(reinterpret_cast<const char*>(&header), sizeof(header));
  auto write = [&file](const std::vector<float>& values) {
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
  };
  write(E); write(H); write(psi_E); write(psi_H); write(a); write(b); write(inv_kappa);
  write(inv_eps); write(inv_mu); write(sigma_E); write(sigma_H);
  if (!file) { std::cerr << "failed while writing output\n"; return 1; }

  if (!source_output.empty()) {
    const auto waveform = source_waveform == "impulse"
        ? fdtdx_cuda::SourceWaveform::Impulse
        : (source_waveform == "gaussian" ? fdtdx_cuda::SourceWaveform::Gaussian
                                          : fdtdx_cuda::SourceWaveform::Sinusoid);
    const auto profile = source_profile == "uniform"
        ? fdtdx_cuda::SourceProfile::Uniform
        : fdtdx_cuda::SourceProfile::Point;
    fdtdx_cuda::SourceSpec spec;
    spec.shape = header;
    spec.steps = source_steps;
    spec.source_z = source_z;
    spec.component = source_component_id;
    spec.waveform = waveform;
    spec.profile = profile;
    spec.amplitude = source_amplitude;
    spec.center = source_center;
    spec.width = source_width;
    spec.period = source_period;
    fdtdx_cuda::SourceData source_data;
    std::string source_error;
    if (!fdtdx_cuda::generate_source(spec, source_data, &source_error) ||
        !fdtdx_cuda::write_source_file(source_output, source_data.shape,
                                       source_data.steps, source_data.source_z,
                                       source_data.source_e, source_data.source_h,
                                       &source_error)) {
      std::cerr << source_error << '\n';
      return 1;
    }
  }
  if (!detector_output.empty()) {
    fdtdx_cuda::DetectorSpec spec;
    spec.shape = header;
    spec.steps = detector_steps;
    spec.monitor_z = monitor_z;
    fdtdx_cuda::DetectorData detector_data;
    std::string detector_error;
    if (!fdtdx_cuda::generate_detector(spec, detector_data, &detector_error) ||
        !fdtdx_cuda::write_detector_file(detector_output, detector_data.shape,
                                         detector_data.steps, detector_data.monitor_z,
                                         detector_data.phase, &detector_error)) {
      std::cerr << detector_error << '\n';
      return 1;
    }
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
