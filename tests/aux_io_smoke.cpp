#include "fdtdx_cuda/case_io.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <vector>

namespace {
bool write_aux_files(const char* source_path, const char* detector_path) {
  fdtdx_cuda::GridShape shape{4, 3, 5};
  const int steps = 4;
  const int detector_steps = 2;
  const int source_z = 1;
  const int plane = shape.nx * shape.ny;
  std::vector<float> source(static_cast<std::size_t>(steps) * 3 * plane, 1.25f);
  std::string error;
  if (!fdtdx_cuda::write_source_file(source_path, shape, steps, source_z,
                                     source, source, &error)) return false;

  fdtdx_cuda::DetectorSpec detector_spec;
  detector_spec.shape = shape;
  detector_spec.steps = detector_steps;
  detector_spec.monitor_z = 2;
  fdtdx_cuda::DetectorData detector;
  if (!fdtdx_cuda::generate_detector(detector_spec, detector, &error)) return false;
  return fdtdx_cuda::write_detector_file(detector_path, detector.shape,
                                         detector.steps, detector.monitor_z,
                                         detector.phase, &error);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!write_aux_files(argv[1], argv[2])) return 3;
  fdtdx_cuda::SourceData source;
  fdtdx_cuda::SourceData prefix;
  fdtdx_cuda::MappedSourceData mapped;
  fdtdx_cuda::DetectorData detector;
  std::string error;
  if (!fdtdx_cuda::read_source_file(argv[1], source, &error)) {
    std::cerr << error << '\n';
    return 4;
  }
  if (!fdtdx_cuda::read_source_file_prefix(argv[1], 2, prefix, &error)) {
    std::cerr << error << '\n';
    return 7;
  }
  if (!fdtdx_cuda::map_source_file_prefix(argv[1], 2, mapped, &error)) {
    std::cerr << error << '\n';
    return 8;
  }
  if (!fdtdx_cuda::read_detector_file(argv[2], detector, &error)) {
    std::cerr << error << '\n';
    return 5;
  }
  if (source.shape.nx != 4 || source.shape.ny != 3 || source.shape.nz != 5 ||
      source.steps != 4 || source.source_z != 1 || source.source_e.size() != 144 ||
      source.source_h.size() != 144 || prefix.steps != 2 ||
      prefix.source_e.size() != 72 || prefix.source_h.size() != 72 ||
      !std::equal(prefix.source_e.begin(), prefix.source_e.end(), source.source_e.begin()) ||
      !std::equal(prefix.source_h.begin(), prefix.source_h.end(), source.source_h.begin()) ||
      mapped.steps != 2 || mapped.source_z != 1 || mapped.source_e == nullptr ||
      mapped.source_h == nullptr ||
      std::memcmp(mapped.source_e, source.source_e.data(), prefix.source_e.size() * sizeof(float)) != 0 ||
      std::memcmp(mapped.source_h, source.source_h.data(), prefix.source_h.size() * sizeof(float)) != 0 ||
      detector.steps != 2 || detector.monitor_z != 2 ||
      detector.phase.size() != 4) {
    fdtdx_cuda::release_mapped_source(mapped);
    return 6;
  }
  fdtdx_cuda::release_mapped_source(mapped);
  std::cout << "aux_io_smoke_passed=true source_steps=" << source.steps
            << " detector_steps=" << detector.steps << '\n';
  return 0;
}
