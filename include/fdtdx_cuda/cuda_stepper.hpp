#pragma once

#include "fdtdx_cuda/case_io.hpp"
#include "fdtdx_cuda/on_off_switch.hpp"

#include <memory>
#include <string>
#include <vector>

namespace fdtdx_cuda {

// Runtime options for the reusable CUDA FDTD object.  The default path keeps
// the same reference-order kernels and verified z-profile selection used by
// fdtd_step_kernel.
struct StepperOptions {
  bool enable_z_profile = true;
  // Capture two E/H updates per graph launch when run() has no source or
  // detector side effects.  Source/detector runs automatically use the
  // reference-order stream path because their time-indexed inputs cannot be
  // fixed during graph capture.
  bool enable_cuda_graph = false;
  int threads_per_block = 128;
  // Interpolate the detector plane once per step for dense spectra.
  bool share_spectrum_samples = true;
  // Skip inactive CPML updates only for verified z profiles with zero history.
  bool enable_sparse_psi = true;
};

enum class PhasorScaling { Continuous, Pulse };

struct PhasorOptions {
  PhasorScaling scaling = PhasorScaling::Continuous;
  // Subtract each spatial mean from the detector state. This does not
  // reverse the direction of the FDTD time integrator.
  bool inverse = false;
  std::optional<OnOffSwitch> recording;
};

// Field detector. Coordinates and extents are in grid cells.
struct FieldProbe {
  int x = 0, y = 0, z = 0;
  GridShape extent{};
  unsigned components = 0x3f;  // bits 0..5 select Ex, Ey, Ez, Hx, Hy, Hz
  bool exact_interpolation = true;
  bool reverse_flux = false;  // "-" direction in the flux detector
  // Return one float per component: field means, energy and flux sums.
  bool reduce_volume = false;
  static constexpr unsigned energy = 1u<<6;
  static constexpr unsigned flux_x = 1u<<7;
  static constexpr unsigned flux_y = 1u<<8;
  static constexpr unsigned flux_z = 1u<<9;
};

// A pure C++/CUDA time-stepper.  Python and JAX are not part of this API or
// its runtime dependencies.  CaseData owns the host-side initial state and
// coefficient arrays.  Device allocations live in the opaque implementation
// object and are released by the destructor.
class CudaStepper {
 public:
  explicit CudaStepper(CaseData initial,
                       StepperOptions options = StepperOptions{});
  ~CudaStepper();

  CudaStepper(const CudaStepper&) = delete;
  CudaStepper& operator=(const CudaStepper&) = delete;
  CudaStepper(CudaStepper&&) noexcept;
  CudaStepper& operator=(CudaStepper&&) noexcept;

  // Upload the case and optional source/detector data to the selected CUDA
  // device.  A failed setup leaves the object uninitialized and writes a
  // diagnostic to error when supplied.
  bool initialize(const SourceData* source = nullptr,
                  const DetectorData* detector = nullptr,
                  std::string* error = nullptr);

  // Single-frequency pulse detector for 40, 80 or 160 square XY planes.
  // Match fdtdx's complex spatial mean on A100. dt in seconds, omega in rad/s.
  bool initialize_plane_detector(const SourceData* source, const DetectorSpec& detector,
                                 float dt, float omega, std::string* error = nullptr);

  // Record multiple pulse frequencies in the supplied order, in one run.
  bool initialize_spectrum(const SourceData* source, const DetectorSpec& detector,
                           float dt, const std::vector<float>& omega,
                           std::string* error = nullptr);

  // Explicit fdtdx phasor settings. Continuous mode normalizes each
  // complex sample by 2 / number of active steps before spatial averaging.
  // Pass the unrounded step duration for the double-precision time window.
  bool initialize_phasor(const SourceData* source, const DetectorSpec& detector,
                         double dt, const std::vector<float>& omega,
                         const PhasorOptions& settings, std::string* error = nullptr);

  // Store complex amplitudes at each cell of an arbitrary subvolume.
  // Only the six E/H bits are valid. reduce_volume averages complex
  // contributions over space before accumulating them in time.
  bool initialize_field_phasor(const SourceData* source, const FieldProbe& region,
                               int steps, double dt, const std::vector<float>& omega,
                               const PhasorOptions& settings, std::string* error = nullptr);

  // Advance exactly one E/H pair.  time_step is the zero-based source and
  // detector sample index and must be monotonic for a given run.
  bool step(int time_step, std::string* error = nullptr);

  // Advance steps consecutive pairs beginning at time_step.
  bool run(int time_step, int steps, std::string* error = nullptr);

  // Copy the current device state back to host memory.  Coefficients are
  // retained in the returned CaseData for convenient round trips.
  bool copy_state(CaseData& output, std::string* error = nullptr) const;

  // Sample the last completed step, in [selected component,x,y,z] order.
  // Exact mode aligns H in time and interpolates all components to Ez.
  bool sample_fields(const FieldProbe& probe, std::vector<float>& output,
                     std::string* error = nullptr) const;

  // Advance to each absolute completed-step count and sample there. Counts
  // must be strictly increasing and greater than current_step(). The result
  // concatenates sample_fields frames in time order, with one host transfer.
  bool run_sampled(const FieldProbe& probe, const std::vector<int>& completed_steps,
                   std::vector<float>& output, std::string* error = nullptr);

  // Return four floats per frequency in the order Re(Ex), Im(Ex),
  // Re(Ey), Im(Ey) for the XY plane API. For initialize_field_phasor the
  // layout is [frequency, selected component, x, y, z, real/imaginary].
  // With reduce_volume=true the three spatial dimensions are omitted.
  bool copy_detector_phasor(std::vector<float>& output,
                            std::string* error = nullptr) const;

  // CUDA event time for all calls since the most recent initialize, in
  // seconds.  Synchronizes the internal stream before reading the event.
  double kernel_seconds(std::string* error = nullptr) const;

  bool initialized() const noexcept;
  int current_step() const noexcept;
  bool uses_sparse_psi() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fdtdx_cuda
