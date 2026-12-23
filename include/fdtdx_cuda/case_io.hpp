#pragma once

#include <cstdint>
#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

namespace fdtdx_cuda {

struct GridShape {
  std::int32_t nx = 0;
  std::int32_t ny = 0;
  std::int32_t nz = 0;
};

// The binary case format stores all arrays in float32, component-major order,
// with z as the contiguous coordinate.  This structure is the C++ boundary
// used by the CUDA runtime and contains no Python or JAX objects.
struct CaseData {
  GridShape shape;
  std::vector<float> E;
  std::vector<float> H;
  std::vector<float> psi_E;
  std::vector<float> psi_H;
  std::vector<float> a;
  std::vector<float> b;
  std::vector<float> invk;
  std::vector<float> inv_eps;
  std::vector<float> inv_mu;
  std::vector<float> sigma_e;
  std::vector<float> sigma_h;
};

// Read-only view of the arrays consumed by the two-GPU domain runtime. The
// view follows the fixed case-file layout without allocating host vectors.
struct MappedDomainCaseData {
  GridShape shape;
  const float* E = nullptr;
  const float* H = nullptr;
  const float* psi_E = nullptr;
  const float* psi_H = nullptr;
  const float* a = nullptr;
  const float* b = nullptr;
  const float* inv_eps = nullptr;
  bool E_file_hole = false;
  bool H_file_hole = false;
  bool psi_E_file_hole = false;
  bool psi_H_file_hole = false;
  void* mapping = nullptr;
  std::size_t mapping_bytes = 0;
};

struct SourceData {
  GridShape shape;
  std::int32_t steps = 0;
  std::int32_t source_z = -1;
  std::vector<float> source_e;
  std::vector<float> source_h;
};

// Read-only view of a source file backed directly by an mmap mapping. The
// mapped view avoids allocating and zero-initializing the complete logical
// source arrays before the CUDA H2D copy. `steps` is the requested prefix
// length, while the pointers retain the file's E/H array layout.
struct MappedSourceData {
  GridShape shape;
  std::int32_t steps = 0;
  std::int32_t source_z = -1;
  const float* source_e = nullptr;
  const float* source_h = nullptr;
  void* mapping = nullptr;
  std::size_t mapping_bytes = 0;
};

struct DetectorData {
  GridShape shape;
  std::int32_t steps = 0;
  std::int32_t monitor_z = -1;
  std::vector<float> phase;
};

struct DetectorSpec {
  GridShape shape;
  std::int32_t steps = 0;
  std::int32_t monitor_z = -1;
};

enum class SourceWaveform { Impulse, Gaussian, Sinusoid };
enum class SourceProfile { Point, Uniform };

struct SourceSpec {
  GridShape shape;
  std::int32_t steps = 0;
  std::int32_t source_z = -1;
  std::int32_t component = 0;
  SourceWaveform waveform = SourceWaveform::Impulse;
  SourceProfile profile = SourceProfile::Point;
  float amplitude = 1.0f;
  float center = -1.0f;
  float width = -1.0f;
  float period = -1.0f;
};

std::size_t cell_count(const GridShape& shape);
bool generate_source(const SourceSpec& spec, SourceData& output,
                     std::string* error = nullptr);
bool generate_detector(const DetectorSpec& spec, DetectorData& output,
                       std::string* error = nullptr);

// Read the complete input case from an already-open binary stream.  On
// failure, return false and write a short diagnostic when error is non-null.
bool read_case(std::istream& input, CaseData& output, std::string* error = nullptr);
bool read_case_file(const std::string& path, CaseData& output, std::string* error = nullptr);
// Read only the arrays consumed by the two-GPU domain runtime. The binary
// format remains unchanged, but unused material/conductivity arrays are
// skipped instead of being allocated and copied into host memory.
bool read_case_file_domain(const std::string& path, CaseData& output,
                           std::string* error = nullptr);
bool map_domain_case_file(const std::string& path, MappedDomainCaseData& output,
                          std::string* error = nullptr);
void release_mapped_domain_case(MappedDomainCaseData& state);
bool write_case_file(const std::string& path, const CaseData& state,
                     std::string* error = nullptr);

// Write the four propagated state arrays in the established state-file
// format.  Material and CPML coefficient arrays are intentionally omitted from
// a state checkpoint, matching the existing fdtd_step_kernel output.
bool write_state(std::ostream& output, const GridShape& shape,
                 const CaseData& state, std::string* error = nullptr);
bool write_state_file(const std::string& path, const GridShape& shape,
                      const CaseData& state, std::string* error = nullptr);

bool read_source_file(const std::string& path, SourceData& output,
                      std::string* error = nullptr);
// Read only the first requested_steps source frames. The file header still
// determines the valid source length and source plane. This avoids loading
// unused future frames for short CLI runs while preserving the file format.
bool read_source_file_prefix(const std::string& path, std::int32_t requested_steps,
                             SourceData& output, std::string* error = nullptr);
// Map a source file and expose only the requested prefix through read-only
// pointers. The caller must release it with release_mapped_source.
bool map_source_file_prefix(const std::string& path, std::int32_t requested_steps,
                            MappedSourceData& output, std::string* error = nullptr);
void release_mapped_source(MappedSourceData& source);
bool read_detector_file(const std::string& path, DetectorData& output,
                        std::string* error = nullptr);
bool write_source_file(const std::string& path, const GridShape& shape,
                       std::int32_t steps, std::int32_t source_z,
                       const std::vector<float>& source_e,
                       const std::vector<float>& source_h,
                       std::string* error = nullptr);
bool write_detector_file(const std::string& path, const GridShape& shape,
                         std::int32_t steps, std::int32_t monitor_z,
                         const std::vector<float>& phase,
                         std::string* error = nullptr);

}  // namespace fdtdx_cuda
