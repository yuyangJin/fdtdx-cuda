#include "fdtdx_cuda/case_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cerrno>
#include <fstream>
#include <limits>
#include <ostream>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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

bool file_range_is_hole(int fd, std::uint64_t offset, std::uint64_t length,
                        bool* supported) {
  *supported = true;
  const off_t start = static_cast<off_t>(offset);
  const off_t end = static_cast<off_t>(offset + length);
  errno = 0;
  const off_t data = ::lseek(fd, start, SEEK_DATA);
  if (data >= 0) return data >= end;
  if (errno == ENXIO) return true;
  if (errno == EINVAL || errno == ENOTSUP) *supported = false;
  return false;
}

}  // namespace

std::size_t cell_count(const GridShape& shape) {
  std::size_t cells = 0;
  return valid_shape(shape, &cells) ? cells : 0;
}

bool generate_source(const SourceSpec& spec, SourceData& output,
                     std::string* error) {
  const std::size_t cells = cell_count(spec.shape);
  if (cells == 0 || spec.steps <= 0 || spec.source_z < 0 ||
      spec.source_z >= spec.shape.nz || spec.component < 0 || spec.component >= 6) {
    return fail(error, "invalid source specification");
  }
  if (spec.amplitude == 0.0f || !std::isfinite(spec.amplitude) ||
      spec.width == 0.0f || (spec.width > 0.0f && !std::isfinite(spec.width)) ||
      spec.period == 0.0f || (spec.period > 0.0f && !std::isfinite(spec.period))) {
    return fail(error, "invalid source waveform parameters");
  }
  const std::size_t plane = static_cast<std::size_t>(spec.shape.nx) * spec.shape.ny;
  const std::size_t count = static_cast<std::size_t>(spec.steps) * 3 * plane;
  SourceData candidate;
  candidate.shape = spec.shape;
  candidate.steps = spec.steps;
  candidate.source_z = spec.source_z;
  candidate.source_e.assign(count, 0.0f);
  candidate.source_h.assign(count, 0.0f);
  const std::size_t center = static_cast<std::size_t>(spec.shape.nx / 2) * spec.shape.ny + spec.shape.ny / 2;
  const float center_time = spec.center >= 0.0f
      ? spec.center
      : (spec.waveform == SourceWaveform::Gaussian ? 0.5f * static_cast<float>(spec.steps - 1) : 0.0f);
  const float width = spec.width > 0.0f
      ? spec.width
      : std::max(1.0f, static_cast<float>(spec.steps) / 6.0f);
  const float period = spec.period > 0.0f
      ? spec.period
      : std::max(2.0f, static_cast<float>(spec.steps));
  for (int step = 0; step < spec.steps; ++step) {
    float value = 0.0f;
    if (spec.waveform == SourceWaveform::Impulse) {
      value = step == 0 ? spec.amplitude : 0.0f;
    } else if (spec.waveform == SourceWaveform::Gaussian) {
      const double normalized = (static_cast<double>(step) - center_time) / width;
      value = static_cast<float>(static_cast<double>(spec.amplitude) *
                                 std::exp(-0.5 * normalized * normalized));
    } else if (spec.waveform == SourceWaveform::Sinusoid) {
      const double phase = 2.0 * 3.14159265358979323846 *
                           static_cast<double>(step) / period;
      value = static_cast<float>(static_cast<double>(spec.amplitude) * std::sin(phase));
    } else {
      return fail(error, "unsupported source waveform");
    }
    const std::size_t step_offset = static_cast<std::size_t>(step) * 3 * plane;
    const std::size_t component_offset = static_cast<std::size_t>(spec.component % 3) * plane;
    if (spec.profile == SourceProfile::Uniform) {
      for (std::size_t q = 0; q < plane; ++q) {
        if (spec.component < 3) candidate.source_e[step_offset + component_offset + q] = value;
        else candidate.source_h[step_offset + component_offset + q] = value;
      }
    } else if (spec.profile == SourceProfile::Point) {
      const std::size_t q = step_offset + component_offset + center;
      if (spec.component < 3) candidate.source_e[q] = value;
      else candidate.source_h[q] = value;
    } else {
      return fail(error, "unsupported source profile");
    }
  }
  output = std::move(candidate);
  return true;
}

bool generate_detector(const DetectorSpec& spec, DetectorData& output,
                       std::string* error) {
  if (cell_count(spec.shape) == 0 || spec.steps <= 0 || spec.monitor_z < 0 ||
      spec.monitor_z >= spec.shape.nz) {
    return fail(error, "invalid detector specification");
  }
  DetectorData candidate;
  candidate.shape = spec.shape;
  candidate.steps = spec.steps;
  candidate.monitor_z = spec.monitor_z;
  candidate.phase.resize(static_cast<std::size_t>(spec.steps) * 2);
  constexpr float pi = 3.14159265358979323846f;
  for (int step = 0; step < spec.steps; ++step) {
    const float angle = 2.0f * pi * static_cast<float>(step) /
                        static_cast<float>(spec.steps);
    candidate.phase[2 * step] = std::cos(angle);
    candidate.phase[2 * step + 1] = std::sin(angle);
  }
  output = std::move(candidate);
  return true;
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

bool read_case_file_domain(const std::string& path, CaseData& output,
                           std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) return fail(error, "failed to open input");

  CaseData candidate;
  input.read(reinterpret_cast<char*>(&candidate.shape), sizeof(candidate.shape));
  if (!input) return fail(error, "short input header");
  std::size_t cells = 0;
  if (!valid_shape(candidate.shape, &cells)) return fail(error, "invalid grid dimensions");

  // Validate the complete fixed-layout file before seeking over arrays that
  // this runtime does not consume. This preserves the same truncated-file
  // behavior as read_case while avoiding host allocations for skipped data.
  constexpr std::size_t floats_per_cell = 3 + 3 + 6 + 6 + 6 + 6 + 6 + 3 + 3 + 3 + 3;
  const std::uint64_t expected = static_cast<std::uint64_t>(sizeof(candidate.shape)) +
      static_cast<std::uint64_t>(cells) * floats_per_cell * kFloatBytes;
  input.seekg(0, std::ios::end);
  const auto file_size = input.tellg();
  if (file_size < 0 || static_cast<std::uint64_t>(file_size) < expected) {
    return fail(error, "short input");
  }
  input.seekg(sizeof(candidate.shape), std::ios::beg);
  if (!input) return fail(error, "invalid input offset");

  const auto skip_floats = [&](std::size_t count) {
    if (count > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max() /
                                         static_cast<std::streamoff>(kFloatBytes))) {
      return false;
    }
    input.seekg(static_cast<std::streamoff>(count * kFloatBytes), std::ios::cur);
    return static_cast<bool>(input);
  };
  const std::size_t three = 3 * cells;
  const std::size_t six = 6 * cells;
  if (!read_exact(input, candidate.E, three) ||
      !read_exact(input, candidate.H, three) ||
      !read_exact(input, candidate.psi_E, six) ||
      !read_exact(input, candidate.psi_H, six) ||
      !read_exact(input, candidate.a, six) ||
      !read_exact(input, candidate.b, six) ||
      !skip_floats(six) ||                         // invk
      !read_exact(input, candidate.inv_eps, three) ||
      !skip_floats(three) ||                       // inv_mu
      !skip_floats(three) ||                       // sigma_e
      !skip_floats(three)) {                       // sigma_h
    return fail(error, "short input");
  }
  output = std::move(candidate);
  return true;
}

bool map_domain_case_file(const std::string& path, MappedDomainCaseData& output,
                         std::string* error) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail(error, "failed to open input");
  struct stat file_stat {};
  if (::fstat(fd, &file_stat) != 0 || file_stat.st_size < 0) {
    ::close(fd);
    return fail(error, "failed to stat input");
  }
  GridShape shape;
  const ssize_t header_read = ::pread(fd, &shape, sizeof(shape), 0);
  if (header_read != static_cast<ssize_t>(sizeof(shape))) {
    ::close(fd);
    return fail(error, "short input header");
  }
  std::size_t cells = 0;
  if (!valid_shape(shape, &cells)) {
    ::close(fd);
    return fail(error, "invalid grid dimensions");
  }
  constexpr std::size_t floats_per_cell = 3 + 3 + 6 + 6 + 6 + 6 + 6 + 3 + 3 + 3 + 3;
  const std::uint64_t expected = static_cast<std::uint64_t>(sizeof(shape)) +
      static_cast<std::uint64_t>(cells) * floats_per_cell * kFloatBytes;
  if (expected > static_cast<std::uint64_t>(file_stat.st_size)) {
    ::close(fd);
    return fail(error, "short input");
  }
  void* mapping = ::mmap(nullptr, static_cast<std::size_t>(expected), PROT_READ,
                         MAP_PRIVATE, fd, 0);
  if (mapping == MAP_FAILED) {
    ::close(fd);
    return fail(error, "failed to map input");
  }
  const auto* bytes = static_cast<const unsigned char*>(mapping);
  MappedDomainCaseData candidate;
  candidate.shape = shape;
  candidate.mapping = mapping;
  candidate.mapping_bytes = static_cast<std::size_t>(expected);
  std::size_t offset = sizeof(shape);
  const auto take = [&](std::size_t count) {
    const float* values = reinterpret_cast<const float*>(bytes + offset);
    offset += count * kFloatBytes;
    return values;
  };
  candidate.E = take(3 * cells);
  candidate.H = take(3 * cells);
  candidate.psi_E = take(6 * cells);
  candidate.psi_H = take(6 * cells);
  candidate.a = take(6 * cells);
  candidate.b = take(6 * cells);
  (void)take(6 * cells);  // invk
  candidate.inv_eps = take(3 * cells);
  bool extent_supported = true;
  std::size_t array_offset = sizeof(shape);
  const std::uint64_t e_bytes = static_cast<std::uint64_t>(3 * cells) * kFloatBytes;
  const std::uint64_t psi_bytes = static_cast<std::uint64_t>(6 * cells) * kFloatBytes;
  bool supported = true;
  candidate.E_file_hole = file_range_is_hole(fd, array_offset, e_bytes, &supported);
  extent_supported = extent_supported && supported;
  array_offset += e_bytes;
  candidate.H_file_hole = file_range_is_hole(fd, array_offset, e_bytes, &supported);
  extent_supported = extent_supported && supported;
  array_offset += e_bytes;
  candidate.psi_E_file_hole = file_range_is_hole(fd, array_offset, psi_bytes, &supported);
  extent_supported = extent_supported && supported;
  array_offset += psi_bytes;
  candidate.psi_H_file_hole = file_range_is_hole(fd, array_offset, psi_bytes, &supported);
  extent_supported = extent_supported && supported;
  if (!extent_supported) {
    candidate.E_file_hole = false;
    candidate.H_file_hole = false;
    candidate.psi_E_file_hole = false;
    candidate.psi_H_file_hole = false;
  }
  ::close(fd);
  output = candidate;
  return true;
}

void release_mapped_domain_case(MappedDomainCaseData& state) {
  if (state.mapping != nullptr && state.mapping_bytes != 0)
    ::munmap(state.mapping, state.mapping_bytes);
  state = MappedDomainCaseData{};
}

bool write_case_file(const std::string& path, const CaseData& state,
                     std::string* error) {
  const std::size_t cells = cell_count(state.shape);
  if (cells == 0 || state.E.size() != 3 * cells || state.H.size() != 3 * cells ||
      state.psi_E.size() != 6 * cells || state.psi_H.size() != 6 * cells ||
      state.a.size() != 6 * cells || state.b.size() != 6 * cells ||
      state.invk.size() != 6 * cells || state.inv_eps.size() != 3 * cells ||
      state.inv_mu.size() != 3 * cells || state.sigma_e.size() != 3 * cells ||
      state.sigma_h.size() != 3 * cells) {
    return fail(error, "invalid case array sizes");
  }
  std::ofstream output(path, std::ios::binary);
  if (!output) return fail(error, "failed to open case output");
  output.write(reinterpret_cast<const char*>(&state.shape), sizeof(state.shape));
  for (const auto* values : {&state.E, &state.H, &state.psi_E, &state.psi_H,
                             &state.a, &state.b, &state.invk, &state.inv_eps,
                             &state.inv_mu, &state.sigma_e, &state.sigma_h}) {
    output.write(reinterpret_cast<const char*>(values->data()),
                 static_cast<std::streamsize>(values->size() * kFloatBytes));
  }
  if (!output) return fail(error, "failed to write case");
  return true;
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

bool read_source_file_impl(const std::string& path, std::int32_t requested_steps,
                           SourceData& output, std::string* error) {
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
  if (requested_steps > 0 && requested_steps > candidate.steps) {
    return fail(error, "requested source prefix exceeds source length");
  }
  const std::int32_t file_steps = candidate.steps;
  if (requested_steps > 0) candidate.steps = requested_steps;
  const std::uint64_t plane = static_cast<std::uint64_t>(candidate.shape.nx) *
                              static_cast<std::uint64_t>(candidate.shape.ny);
  const std::uint64_t count = static_cast<std::uint64_t>(candidate.steps) * 3u * plane;
  if (count > std::numeric_limits<std::size_t>::max()) return fail(error, "source is too large");
  if (!read_exact(input, candidate.source_e, static_cast<std::size_t>(count))) {
    return fail(error, "short source");
  }
  if (requested_steps > 0) {
    const std::uint64_t skipped = static_cast<std::uint64_t>(file_steps - candidate.steps) * 3u * plane;
    if (skipped > std::numeric_limits<std::streamoff>::max()) return fail(error, "source offset is too large");
    input.seekg(static_cast<std::streamoff>(skipped * kFloatBytes), std::ios::cur);
    if (!input) return fail(error, "short source");
  }
  if (!read_exact(input, candidate.source_h, static_cast<std::size_t>(count))) {
    return fail(error, "short source");
  }
  output = std::move(candidate);
  return true;
}

bool read_source_file(const std::string& path, SourceData& output,
                      std::string* error) {
  return read_source_file_impl(path, 0, output, error);
}

bool read_source_file_prefix(const std::string& path, std::int32_t requested_steps,
                             SourceData& output, std::string* error) {
  if (requested_steps <= 0) return fail(error, "invalid requested source prefix");
  return read_source_file_impl(path, requested_steps, output, error);
}

bool map_source_file_prefix(const std::string& path, std::int32_t requested_steps,
                            MappedSourceData& output, std::string* error) {
  if (requested_steps <= 0) return fail(error, "invalid requested source prefix");
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail(error, "failed to open source");
  struct stat file_stat {};
  if (::fstat(fd, &file_stat) != 0 || file_stat.st_size < 0) {
    ::close(fd);
    return fail(error, "failed to stat source");
  }
  constexpr std::size_t header_bytes = sizeof(GridShape) + 2 * sizeof(std::int32_t);
  char header[header_bytes];
  const ssize_t header_read = ::pread(fd, header, sizeof(header), 0);
  if (header_read != static_cast<ssize_t>(sizeof(header))) {
    ::close(fd);
    return fail(error, "short source header");
  }
  MappedSourceData candidate;
  std::memcpy(&candidate.shape, header, sizeof(candidate.shape));
  std::memcpy(&candidate.steps, header + sizeof(candidate.shape), sizeof(candidate.steps));
  std::memcpy(&candidate.source_z, header + sizeof(candidate.shape) + sizeof(candidate.steps),
              sizeof(candidate.source_z));
  const std::size_t cells = cell_count(candidate.shape);
  if (cells == 0 || candidate.steps <= 0 || candidate.source_z < 0 ||
      candidate.source_z >= candidate.shape.nz || requested_steps > candidate.steps) {
    ::close(fd);
    return fail(error, "invalid source metadata");
  }
  const std::uint64_t plane = static_cast<std::uint64_t>(candidate.shape.nx) *
                              static_cast<std::uint64_t>(candidate.shape.ny);
  const std::uint64_t frame_bytes = 3u * plane * kFloatBytes;
  const std::uint64_t expected = header_bytes + 2u * static_cast<std::uint64_t>(candidate.steps) * frame_bytes;
  if (expected > static_cast<std::uint64_t>(file_stat.st_size)) {
    ::close(fd);
    return fail(error, "short source");
  }
  void* mapping = ::mmap(nullptr, static_cast<std::size_t>(expected), PROT_READ,
                         MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapping == MAP_FAILED) return fail(error, "failed to map source");
  const auto* bytes = static_cast<const unsigned char*>(mapping);
  const std::int32_t file_steps = candidate.steps;
  candidate.mapping = mapping;
  candidate.mapping_bytes = static_cast<std::size_t>(expected);
  candidate.steps = requested_steps;
  candidate.source_e = reinterpret_cast<const float*>(bytes + header_bytes);
  // The H array starts after the complete file E array, not after the prefix.
  candidate.source_h = reinterpret_cast<const float*>(
      bytes + header_bytes + static_cast<std::size_t>(file_steps) * static_cast<std::size_t>(frame_bytes));
  output = candidate;
  return true;
}

void release_mapped_source(MappedSourceData& source) {
  if (source.mapping != nullptr && source.mapping_bytes != 0)
    ::munmap(source.mapping, source.mapping_bytes);
  source = MappedSourceData{};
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
      candidate.monitor_z >= candidate.shape.nz) {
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
      monitor_z >= shape.nz || phase.size() != static_cast<std::size_t>(steps) * 2) {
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
