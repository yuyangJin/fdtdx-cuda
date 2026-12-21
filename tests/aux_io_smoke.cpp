#include "fdtdx_cuda/case_io.hpp"

#include <fstream>
#include <iostream>
#include <vector>

namespace {
bool write_aux_files(const char* source_path, const char* detector_path) {
  fdtdx_cuda::GridShape shape{4, 3, 5};
  const int steps = 2;
  const int source_z = 1;
  const int plane = shape.nx * shape.ny;
  std::vector<float> source(static_cast<std::size_t>(steps) * 3 * plane, 1.25f);
  std::ofstream source_file(source_path, std::ios::binary);
  source_file.write(reinterpret_cast<const char*>(&shape), sizeof(shape));
  source_file.write(reinterpret_cast<const char*>(&steps), sizeof(steps));
  source_file.write(reinterpret_cast<const char*>(&source_z), sizeof(source_z));
  source_file.write(reinterpret_cast<const char*>(source.data()),
                    static_cast<std::streamsize>(source.size() * sizeof(float)));
  source_file.write(reinterpret_cast<const char*>(source.data()),
                    static_cast<std::streamsize>(source.size() * sizeof(float)));

  const int monitor_z = 2;
  std::vector<float> phase(static_cast<std::size_t>(steps) * 2, 0.5f);
  std::ofstream detector_file(detector_path, std::ios::binary);
  detector_file.write(reinterpret_cast<const char*>(&shape), sizeof(shape));
  detector_file.write(reinterpret_cast<const char*>(&steps), sizeof(steps));
  detector_file.write(reinterpret_cast<const char*>(&monitor_z), sizeof(monitor_z));
  detector_file.write(reinterpret_cast<const char*>(phase.data()),
                      static_cast<std::streamsize>(phase.size() * sizeof(float)));
  return static_cast<bool>(source_file) && static_cast<bool>(detector_file);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!write_aux_files(argv[1], argv[2])) return 3;
  fdtdx_cuda::SourceData source;
  fdtdx_cuda::DetectorData detector;
  std::string error;
  if (!fdtdx_cuda::read_source_file(argv[1], source, &error)) {
    std::cerr << error << '\n';
    return 4;
  }
  if (!fdtdx_cuda::read_detector_file(argv[2], detector, &error)) {
    std::cerr << error << '\n';
    return 5;
  }
  if (source.shape.nx != 4 || source.shape.ny != 3 || source.shape.nz != 5 ||
      source.steps != 2 || source.source_z != 1 || source.source_e.size() != 72 ||
      source.source_h.size() != 72 || detector.steps != 2 || detector.monitor_z != 2 ||
      detector.phase.size() != 4) {
    return 6;
  }
  std::cout << "aux_io_smoke_passed=true source_steps=" << source.steps
            << " detector_steps=" << detector.steps << '\n';
  return 0;
}
