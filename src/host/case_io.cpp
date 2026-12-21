#include "fdtdx_cuda/case_io.hpp"

#include <fstream>
#include <limits>
#include <ostream>
#include <utility>

namespace fdtdx_cuda {
namespace {

constexpr std::size_t kFloatBytes = sizeof(float);

template <typename T>
bool read_exact(std::istream& input, std::vector<float>& values, T count) {
  if (count > static_cast<T>(std::numeric_limits<std::size_t>::max() / kFloatBytes)) return false;
  values.resize(static_cast<std::size_t>(count));
  input.read(reinterpret_cast<char*>(values.data()),
             static_cast<std::streamsize>(values.size() * kFloatBytes));
  return static_cast<bool>(input);
}

bool valid_shape(const GridShape& shape, std::size_t* cells) {
  if (shape.nx <= 0 || shape.ny <= 0 || shape.nz <= 0) return false;
  const auto nx = static_cast<std::uint64_t>(shape.nx);
  const auto ny = static_cast<std::uint64_t>(shape.ny);
  const auto nz = static_cast<std::uint64_t>(shape.nz);
  const auto product = nx * ny * nz;
  if (product > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) return false;
  if (product > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) return false;
  *cells = static_cast<std::size_t>(product);
  return true;
}

bool fail(std::string* error, const char* message) {
  if (error != nullptr) *error = message;
  return false;
}

}  // namespace

std::size_t cell_count(const GridShape& shape) {
  std::size_t cells = 0;
  return valid_shape(shape, &cells) ? cells : 0;
}

bool read_case(std::istream& input, CaseData& output, std::string* error) {
  CaseData candidate;
  input.read(reinterpret_cast<char*>(&candidate.shape), sizeof(candidate.shape));
  if (!input) return fail(error, "short input header");

  std::size_t cells = 0;
  if (!valid_shape(candidate.shape, &cells)) return fail(error, "invalid grid dimensions");
  const std::size_t three = 3 * cells;
  const std::size_t six = 6 * cells;
  if (!read_exact(input, candidate.E, three) ||
      !read_exact(input, candidate.H, three) ||
      !read_exact(input, candidate.psi_E, six) ||
      !read_exact(input, candidate.psi_H, six) ||
      !read_exact(input, candidate.a, six) ||
      !read_exact(input, candidate.b, six) ||
      !read_exact(input, candidate.invk, six) ||
      !read_exact(input, candidate.inv_eps, three) ||
      !read_exact(input, candidate.inv_mu, three) ||
      !read_exact(input, candidate.sigma_e, three) ||
      !read_exact(input, candidate.sigma_h, three)) {
    return fail(error, "short input");
  }
  output = std::move(candidate);
  return true;
}

bool read_case_file(const std::string& path, CaseData& output, std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) return fail(error, "failed to open input");
  return read_case(input, output, error);
}

bool write_state(std::ostream& output, const GridShape& shape,
                 const CaseData& state, std::string* error) {
  const std::size_t cells = cell_count(shape);
  if (cells == 0 || state.E.size() != 3 * cells || state.H.size() != 3 * cells ||
      state.psi_E.size() != 6 * cells || state.psi_H.size() != 6 * cells) {
    return fail(error, "invalid state array sizes");
  }
  output.write(reinterpret_cast<const char*>(&shape), sizeof(shape));
  for (const auto* values : {&state.E, &state.H, &state.psi_E, &state.psi_H}) {
    output.write(reinterpret_cast<const char*>(values->data()),
                 static_cast<std::streamsize>(values->size() * kFloatBytes));
  }
  if (!output) return fail(error, "failed to write state");
  return true;
}

bool write_state_file(const std::string& path, const GridShape& shape,
                      const CaseData& state, std::string* error) {
  std::ofstream output(path, std::ios::binary);
  if (!output) return fail(error, "failed to open output");
  return write_state(output, shape, state, error);
}

bool read_source_file(const std::string& path, SourceData& output,
                      std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) return fail(error, "failed to open source");
  SourceData candidate;
  input.read(reinterpret_cast<char*>(&candidate.shape), sizeof(candidate.shape));
  if (!input) return fail(error, "short source header");
  const std::size_t cells = cell_count(candidate.shape);
  if (cells == 0) return fail(error, "invalid source dimensions");
  input.read(reinterpret_cast<char*>(&candidate.steps), sizeof(candidate.steps));
  input.read(reinterpret_cast<char*>(&candidate.source_z), sizeof(candidate.source_z));
  if (!input || candidate.steps < 0 || candidate.source_z < 0 ||
      candidate.source_z >= candidate.shape.nz) {
    return fail(error, "invalid source metadata");
  }
  const std::uint64_t plane = static_cast<std::uint64_t>(candidate.shape.nx) *
                              static_cast<std::uint64_t>(candidate.shape.ny);
  const std::uint64_t count = static_cast<std::uint64_t>(candidate.steps) * 3u * plane;
  if (count > std::numeric_limits<std::size_t>::max()) return fail(error, "source is too large");
  if (!read_exact(input, candidate.source_e, static_cast<std::size_t>(count)) ||
      !read_exact(input, candidate.source_h, static_cast<std::size_t>(count))) {
    return fail(error, "short source");
  }
  output = std::move(candidate);
  return true;
}

bool read_detector_file(const std::string& path, DetectorData& output,
                        std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) return fail(error, "failed to open detector");
  DetectorData candidate;
  input.read(reinterpret_cast<char*>(&candidate.shape), sizeof(candidate.shape));
  if (!input) return fail(error, "short detector header");
  const std::size_t cells = cell_count(candidate.shape);
  if (cells == 0) return fail(error, "invalid detector dimensions");
  input.read(reinterpret_cast<char*>(&candidate.steps), sizeof(candidate.steps));
  input.read(reinterpret_cast<char*>(&candidate.monitor_z), sizeof(candidate.monitor_z));
  if (!input || candidate.steps < 0 || candidate.monitor_z < 0 ||
      candidate.monitor_z + 1 >= candidate.shape.nz) {
    return fail(error, "invalid detector metadata");
  }
  const std::uint64_t count = static_cast<std::uint64_t>(candidate.steps) * 2u;
  if (count > std::numeric_limits<std::size_t>::max()) return fail(error, "detector is too large");
  if (!read_exact(input, candidate.phase, static_cast<std::size_t>(count))) {
    return fail(error, "short detector");
  }
  output = std::move(candidate);
  return true;
}

bool write_source_file(const std::string& path, const GridShape& shape,
                       std::int32_t steps, std::int32_t source_z,
                       const std::vector<float>& source_e,
                       const std::vector<float>& source_h,
                       std::string* error) {
  const std::size_t cells = cell_count(shape);
  if (cells == 0 || steps <= 0 || source_z < 0 || source_z >= shape.nz) {
    return fail(error, "invalid source metadata");
  }
  const std::size_t plane = static_cast<std::size_t>(shape.nx) * shape.ny;
  const std::size_t count = static_cast<std::size_t>(steps) * 3 * plane;
  if (source_e.size() != count || source_h.size() != count) {
    return fail(error, "invalid source array sizes");
  }
  std::ofstream output(path, std::ios::binary);
  if (!output) return fail(error, "failed to open source output");
  output.write(reinterpret_cast<const char*>(&shape), sizeof(shape));
  output.write(reinterpret_cast<const char*>(&steps), sizeof(steps));
  output.write(reinterpret_cast<const char*>(&source_z), sizeof(source_z));
  output.write(reinterpret_cast<const char*>(source_e.data()),
               static_cast<std::streamsize>(source_e.size() * kFloatBytes));
  output.write(reinterpret_cast<const char*>(source_h.data()),
               static_cast<std::streamsize>(source_h.size() * kFloatBytes));
  if (!output) return fail(error, "failed to write source");
  return true;
}

bool write_detector_file(const std::string& path, const GridShape& shape,
                         std::int32_t steps, std::int32_t monitor_z,
                         const std::vector<float>& phase,
                         std::string* error) {
  if (cell_count(shape) == 0 || steps <= 0 || monitor_z < 0 ||
      monitor_z + 1 >= shape.nz || phase.size() != static_cast<std::size_t>(steps) * 2) {
    return fail(error, "invalid detector metadata or phase array sizes");
  }
  std::ofstream output(path, std::ios::binary);
  if (!output) return fail(error, "failed to open detector output");
  output.write(reinterpret_cast<const char*>(&shape), sizeof(shape));
  output.write(reinterpret_cast<const char*>(&steps), sizeof(steps));
  output.write(reinterpret_cast<const char*>(&monitor_z), sizeof(monitor_z));
  output.write(reinterpret_cast<const char*>(phase.data()),
               static_cast<std::streamsize>(phase.size() * kFloatBytes));
  if (!output) return fail(error, "failed to write detector");
  return true;
}

}  // namespace fdtdx_cuda
