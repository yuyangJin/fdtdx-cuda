#include "fdtdx_cuda/cuda_stepper.hpp"
#include "fdtd_kernels.cuh"
#include "field_probe.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <limits>
#include <utility>

namespace fdtdx_cuda {
namespace {

// All frequencies observe the same time-aligned electric field. Pack the
// strided XY samples into contiguous Ex and Ey planes before spectral sums.
__global__ void sample_spectrum(const float* e, float* samples, int z, int side, int nz) {
  const int p = blockIdx.x*blockDim.x+threadIdx.x;
  const int area = side*side;
  if (p >= area) return;
  const int xm = p >= side ? p-side : p+area-side;
  const int ym = p%side ? p-1 : p+side-1;
  const int q = p*nz+z;
  samples[p] = detector_sample(e,q,xm*nz+z,z,nz);
  samples[area+p] = detector_sample(e+area*nz,q,ym*nz+z,z,nz);
}

__global__ void spectrum_times(float* times, int steps, float dt) {
  const int t = blockIdx.x*blockDim.x+threadIdx.x;
  if (t < steps) times[t] = float(t)*dt;
}

constexpr float kC = 0.99f / 1.7320508075688772f;
constexpr float kEta0 = 376.730313668f;

bool fail(std::string* error, const char* message) {
  if (error != nullptr) *error = message;
  return false;
}

bool cuda_fail(cudaError_t status, const char* operation, std::string* error) {
  if (status == cudaSuccess) return true;
  if (error != nullptr) {
    *error = std::string(operation) + ": " + cudaGetErrorString(status);
  }
  return false;
}

bool check_vector_size(const std::vector<float>& values, std::size_t expected,
                       const char* name, std::string* error) {
  if (values.size() == expected) return true;
  if (error != nullptr) {
    *error = std::string(name) + " has " + std::to_string(values.size()) +
             " values, expected " + std::to_string(expected);
  }
  return false;
}

}  // namespace

struct CudaStepper::Impl {
  explicit Impl(CaseData initial_case, StepperOptions stepper_options)
      : host(std::move(initial_case)), options(stepper_options) {}

  ~Impl() { release(); }

  CaseData host;
  SourceData source;
  DetectorData detector;
  StepperOptions options;
  GridShape shape{};
  int n = 0;
  int plane = 0;
  int blocks = 0;
  int threads = 128;
  int pml = 0;
  bool zero_interior_psi = false;
  bool use_z_profile = false;
  bool has_source = false;
  bool has_detector = false;
  bool plane_detector = false;
  std::optional<FieldProbe> phasor_region;
  size_t phasor_values = 4;
  struct ReductionPass {
    unsigned count, width, groups;
  };
  std::vector<ReductionPass> phasor_passes;
  float2* partial_phasor = nullptr;
  bool inverse = false;
  float weight = 1.f;
  std::vector<bool> detector_active;
  bool is_initialized = false;
  int step_index = 0;
  std::vector<float> a_profile;
  std::vector<float> b_profile;
  std::vector<unsigned char> material_ids;
  std::vector<float> material_values;

  float* dE = nullptr;
  float* dH = nullptr;
  float* dpE = nullptr;
  float* dpH = nullptr;
  float* da = nullptr;
  float* db = nullptr;
  float* dik = nullptr;
  float* die = nullptr;
  float* dim = nullptr;
  float* dse = nullptr;
  float* dsh = nullptr;
  float* dEo = nullptr;
  float* dHo = nullptr;
  float* dpEo = nullptr;
  float* dpHo = nullptr;
  unsigned char* d_material_id = nullptr;
  float* dsrc_e = nullptr;
  float* dsrc_h = nullptr;
  float* dphase = nullptr;
  float* domega = nullptr;
  float* spectrum_samples = nullptr;
  unsigned frequencies = 1;
  float* dphasor = nullptr;
  float* probe_buffer = nullptr;
  size_t probe_capacity = 0;
  cudaStream_t stream = nullptr;
  cudaEvent_t event_start = nullptr;
  cudaEvent_t event_end = nullptr;
  cudaGraphExec_t graph_pair_exec = nullptr;
  cudaGraphExec_t graph_tail_exec = nullptr;
  bool timing_started = false;
  bool graph_valid = false;

  void release() noexcept {
    if (stream != nullptr) cudaStreamSynchronize(stream);
    cudaFree(dE); cudaFree(dH); cudaFree(dpE); cudaFree(dpH);
    cudaFree(da); cudaFree(db); cudaFree(dik); cudaFree(die);
    cudaFree(dim); cudaFree(dse); cudaFree(dsh);
    cudaFree(dEo); cudaFree(dHo); cudaFree(dpEo); cudaFree(dpHo);
    cudaFree(d_material_id); cudaFree(dsrc_e); cudaFree(dsrc_h);
    phasor_passes.clear();
    cudaFree(partial_phasor);
    partial_phasor = nullptr;
    cudaFree(spectrum_samples);
    spectrum_samples = nullptr;
    cudaFree(domega);
    domega = nullptr;
    frequencies = 1;
    cudaFree(dphase); cudaFree(dphasor);
    cudaFree(probe_buffer);
    probe_buffer = nullptr;
    probe_capacity = 0;
    if (graph_pair_exec != nullptr) cudaGraphExecDestroy(graph_pair_exec);
    if (graph_tail_exec != nullptr) cudaGraphExecDestroy(graph_tail_exec);
    if (event_start != nullptr) cudaEventDestroy(event_start);
    if (event_end != nullptr) cudaEventDestroy(event_end);
    if (stream != nullptr) cudaStreamDestroy(stream);
    dE = dH = dpE = dpH = da = db = dik = die = dim = dse = dsh = nullptr;
    dEo = dHo = dpEo = dpHo = dsrc_e = dsrc_h = dphase = dphasor = nullptr;
    d_material_id = nullptr;
    event_start = event_end = nullptr;
    graph_pair_exec = graph_tail_exec = nullptr;
    stream = nullptr;
    is_initialized = false;
    timing_started = false;
    graph_valid = false;
  }

  bool validate_case(std::string* error) {
    shape = host.shape;
    if (shape.nx <= 0 || shape.ny <= 0 || shape.nz <= 0) {
      return fail(error, "case has invalid grid dimensions");
    }
    const std::uint64_t cells = static_cast<std::uint64_t>(shape.nx) *
                                static_cast<std::uint64_t>(shape.ny) *
                                static_cast<std::uint64_t>(shape.nz);
    if (cells > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      return fail(error, "case has too many cells for the CUDA stepper");
    }
    n = static_cast<int>(cells);
    plane = shape.nx * shape.ny;
    const std::size_t cells_size = static_cast<std::size_t>(n);
    if (!check_vector_size(host.E, 3 * cells_size, "E", error) ||
        !check_vector_size(host.H, 3 * cells_size, "H", error) ||
        !check_vector_size(host.psi_E, 6 * cells_size, "psi_E", error) ||
        !check_vector_size(host.psi_H, 6 * cells_size, "psi_H", error) ||
        !check_vector_size(host.a, 6 * cells_size, "a", error) ||
        !check_vector_size(host.b, 6 * cells_size, "b", error) ||
        !check_vector_size(host.invk, 6 * cells_size, "invk", error) ||
        !check_vector_size(host.inv_eps, 3 * cells_size, "inv_eps", error) ||
        !check_vector_size(host.inv_mu, 3 * cells_size, "inv_mu", error) ||
        !check_vector_size(host.sigma_e, 3 * cells_size, "sigma_e", error) ||
        !check_vector_size(host.sigma_h, 3 * cells_size, "sigma_h", error)) {
      return false;
    }
    threads = options.threads_per_block;
    if (threads <= 0 || threads > 1024 || (threads & (threads - 1)) != 0) {
      return fail(error, "threads_per_block must be a power of two in [1, 1024]");
    }
    blocks = (n + threads - 1) / threads;
    use_z_profile = options.enable_z_profile;
    return true;
  }

  bool configure_profile() {
    if (!use_z_profile) return true;
    a_profile.assign(6 * shape.nz, 0.0f);
    b_profile.assign(6 * shape.nz, 0.0f);
    for (int component = 0; component < 6; ++component) {
      for (int k = 0; k < shape.nz; ++k) {
        const float a_value = host.a[static_cast<std::size_t>(component) * n + k];
        const float b_value = host.b[static_cast<std::size_t>(component) * n + k];
        a_profile[static_cast<std::size_t>(component) * shape.nz + k] = a_value;
        b_profile[static_cast<std::size_t>(component) * shape.nz + k] = b_value;
        for (int i = 0; i < shape.nx; ++i) {
          for (int j = 0; j < shape.ny; ++j) {
            const std::size_t q =
                (static_cast<std::size_t>(i) * shape.ny + j) * shape.nz + k;
            if (host.a[static_cast<std::size_t>(component) * n + q] != a_value ||
                host.b[static_cast<std::size_t>(component) * n + q] != b_value) {
              use_z_profile = false;
              return true;
            }
          }
        }
      }
    }
    bool simple = true;
    for (int k = 0; k < shape.nz; ++k) {
      if (a_profile[k] != 0.0f || a_profile[shape.nz + k] != 0.0f ||
          a_profile[3 * shape.nz + k] != 0.0f || a_profile[4 * shape.nz + k] != 0.0f ||
          b_profile[k] != 1.0f || b_profile[shape.nz + k] != 1.0f ||
          b_profile[3 * shape.nz + k] != 1.0f || b_profile[4 * shape.nz + k] != 1.0f) {
        simple = false;
      }
    }
    for (float value : host.invk) if (value != 1.0f) simple = false;
    for (float value : host.inv_mu) if (value != 1.0f) simple = false;
    for (float value : host.sigma_e) if (value != 0.0f) simple = false;
    for (float value : host.sigma_h) if (value != 0.0f) simple = false;
    material_ids.resize(n);
    material_values.clear();
    int material_count = 0;
    for (int q = 0; q < n; ++q) {
      const float value = host.inv_eps[q];
      int id = -1;
      for (int candidate = 0; candidate < material_count; ++candidate) {
        if (material_values[candidate] == value) { id = candidate; break; }
      }
      if (id < 0) {
        if (material_count >= 256) { simple = false; break; }
        id = material_count;
        material_values.push_back(value);
        ++material_count;
      }
      material_ids[q] = static_cast<unsigned char>(id);
      if (host.inv_eps[n + q] != value || host.inv_eps[2 * n + q] != value) simple = false;
    }
    if (!simple) {
      use_z_profile = false;
      material_ids.clear();
      return true;
    }
    return true;
  }

  void configure_pml() {
    bool any_active = false;
    int first_inactive = -1;
    bool active_after_gap = false;
    for (int k = 0; k < shape.nz / 2; ++k) {
      bool active = false;
      for (int component = 0; component < 6; ++component) {
        if (host.b[static_cast<std::size_t>(component) * n + k] != 1.0f) active = true;
      }
      if (active) {
        if (first_inactive >= 0) active_after_gap = true;
        any_active = true;
      } else if (first_inactive < 0) {
        first_inactive = k;
      }
    }
    if (any_active && first_inactive > 0 && !active_after_gap) pml = first_inactive;
    else if (any_active) pml = -1;
    else pml = 0;
    zero_interior_psi = pml >= 0;
    if (!zero_interior_psi) return;
    for (int component = 0; component < 6 && zero_interior_psi; ++component) {
      for (int i = 0; i < shape.nx && zero_interior_psi; ++i) {
        for (int j = 0; j < shape.ny && zero_interior_psi; ++j) {
          for (int k = pml; k < shape.nz - pml; ++k) {
            const std::size_t q =
                (static_cast<std::size_t>(i) * shape.ny + j) * shape.nz + k;
            if (host.psi_E[static_cast<std::size_t>(component) * n + q] != 0.0f ||
                host.psi_H[static_cast<std::size_t>(component) * n + q] != 0.0f) {
              zero_interior_psi = false;
              break;
            }
          }
        }
      }
    }
  }

  bool allocate_copy(float** device, const std::vector<float>& values,
                     const char* name, std::string* error) {
    if (!cuda_fail(cudaMalloc(reinterpret_cast<void**>(device),
                              values.size() * sizeof(float)), name, error)) return false;
    if (!cuda_fail(cudaMemcpy(*device, values.data(), values.size() * sizeof(float),
                              cudaMemcpyHostToDevice), "copy case array", error)) return false;
    return true;
  }

  bool setup_auxiliary(float dt, const std::vector<float>* omega, std::string* error) {
    if (has_source) {
      if (source.shape.nx != shape.nx || source.shape.ny != shape.ny ||
          source.shape.nz != shape.nz || source.steps < 0 || source.source_z < 0 ||
          source.source_z >= shape.nz) return fail(error, "source shape or source_z is invalid");
      const std::size_t source_size = static_cast<std::size_t>(source.steps) * plane * 3;
      if (!check_vector_size(source.source_e, source_size, "source_e", error) ||
          !check_vector_size(source.source_h, source_size, "source_h", error)) return false;
      if (!cuda_fail(cudaMalloc(reinterpret_cast<void**>(&dsrc_e), source_size * sizeof(float)),
                     "allocate source_e", error) ||
          !cuda_fail(cudaMalloc(reinterpret_cast<void**>(&dsrc_h), source_size * sizeof(float)),
                     "allocate source_h", error) ||
          !cuda_fail(cudaMemcpy(dsrc_e, source.source_e.data(), source_size * sizeof(float),
                                cudaMemcpyHostToDevice), "copy source_e", error) ||
          !cuda_fail(cudaMemcpy(dsrc_h, source.source_h.data(), source_size * sizeof(float),
                                cudaMemcpyHostToDevice), "copy source_h", error)) return false;
    }
    if (has_detector) {
      if (detector.shape.nx != shape.nx || detector.shape.ny != shape.ny ||
          detector.shape.nz != shape.nz || detector.steps < 0 || detector.monitor_z < 0 ||
          detector.monitor_z >= shape.nz) return fail(error, "detector shape or monitor_z is invalid");
      const bool spectrum = omega && omega->size() > 1;
      const size_t phase_size = size_t(detector.steps) * (spectrum ? 1 : 2);
      if (plane_detector) {
        if (!phasor_region && (shape.nx != shape.ny || (shape.nx != 40 && shape.nx != 80 && shape.nx != 160)))
          return fail(error, "plane detector requires a 40, 80 or 160 square XY plane");
        if (detector.steps <= 0 || detector.steps > std::numeric_limits<int>::max()/2 ||
            !(dt > 0) || omega->empty() || omega->size() > 65535)
          return fail(error, "expected positive step duration and 1..65535 frequencies");
        for (float w : *omega)
          if (!(w > 0) || !std::isfinite(dt*float(detector.steps)*w))
            return fail(error, "invalid pulse detector frequency");
        frequencies = unsigned(omega->size());
        // The extra launch only pays off on larger planes with enough
        // frequencies to amortize one XY gather (A100 sweep in #86).
        const bool share = (shape.nx == 80 && frequencies >= 64) ||
                           (shape.nx == 160 && frequencies >= 32);
        size_t samples = options.share_spectrum_samples && share ? 2*plane : 0;
        if (phasor_region) {
          const size_t channels = __builtin_popcount(phasor_region->components);
          const unsigned cells = cell_count(phasor_region->extent);
          samples = cells*channels;
          phasor_values = 2*samples;
          if (phasor_region->reduce_volume && cells > 1) {
            phasor_values = 2*channels;
            size_t scratch = 0;
            for (unsigned count=cells; count>1;) {
              const unsigned width = probe::row_width(count);
              const unsigned groups = (count+width-1)/width;
              if (groups > 1) scratch += groups*channels*frequencies;
              phasor_passes.push_back({count,width,groups});
              count = groups;
            }
            if (scratch && !cuda_fail(cudaMalloc(&partial_phasor,scratch*sizeof(float2)),
                                      "allocate complex partials",error)) return false;
          }
        }
        phasor_values *= frequencies;
        if (samples && !cuda_fail(cudaMalloc(&spectrum_samples,samples*sizeof(float)),
                       "allocate spectrum samples",error)) return false;
        if (spectrum && !allocate_copy(&domega,*omega,"allocate detector frequencies",error))
          return false;
      } else if (!check_vector_size(detector.phase, phase_size, "detector phase", error)) {
        return false;
      }
      if (!cuda_fail(cudaMalloc(reinterpret_cast<void**>(&dphase), phase_size * sizeof(float)),
                     "allocate detector phase", error) ||
          !cuda_fail(cudaMalloc(reinterpret_cast<void**>(&dphasor), phasor_values * sizeof(float)),
                     "allocate detector phasor", error) ||
          !cuda_fail(cudaMemsetAsync(dphasor, 0, phasor_values * sizeof(float), stream), "clear detector phasor", error))
        return false;
      if (plane_detector) {
        const int blocks = 1+(detector.steps-1)/256;
        if (spectrum)
          spectrum_times<<<blocks,256,0,stream>>>(dphase,detector.steps,dt);
        else
          detector_clock<<<blocks,256,0,stream>>>(dphase,detector.steps,dt,omega->front());
        if (!cuda_fail(cudaGetLastError(), "launch detector clock", error)) return false;
      } else if (!cuda_fail(cudaMemcpy(dphase, detector.phase.data(), phase_size * sizeof(float),
                                       cudaMemcpyHostToDevice), "copy detector phase", error)) {
        return false;
      }
    }
    return true;
  }

  cudaError_t enqueue_e(float* h_in, float* pe_in, float* e_in,
                        float* e_out, float* pe_out, int time_step) {
    const int src_z = has_source ? source.source_z : -1;
    const float* src = has_source ? dsrc_e : nullptr;
    if (use_z_profile) {
      update_e_kernel<true, false, false, ProfileStorage::PerInstance><<<blocks, threads, 3 * threads * sizeof(float), stream>>>(
          h_in, pe_in, db, da, dik, e_in, die, d_material_id, dse, e_out, pe_out,
          src, src_z, plane, time_step, shape.nx, shape.ny, shape.nz, kC, kEta0);
    } else {
      update_e_kernel<false><<<blocks, threads, 3 * threads * sizeof(float), stream>>>(
          h_in, pe_in, db, da, dik, e_in, die, nullptr, dse, e_out, pe_out,
          src, src_z, plane, time_step, shape.nx, shape.ny, shape.nz, kC, kEta0);
    }
    return cudaGetLastError();
  }

  cudaError_t enqueue_h(float* e_in, float* ph_in, float* h_in,
                        float* h_out, float* ph_out, int time_step) {
    const int src_z = has_source ? source.source_z : -1;
    const float* src = has_source ? dsrc_h : nullptr;
    if (use_z_profile) {
      update_h_kernel<true, false, false, ProfileStorage::PerInstance><<<blocks, threads, 3 * threads * sizeof(float), stream>>>(
          e_in, ph_in, db, da, dik, h_in, dim, dsh, h_out, ph_out,
          src, src_z, plane, time_step, shape.nx, shape.ny, shape.nz, kC, kEta0);
    } else {
      update_h_kernel<false><<<blocks, threads, 3 * threads * sizeof(float), stream>>>(
          e_in, ph_in, db, da, dik, h_in, dim, dsh, h_out, ph_out,
          src, src_z, plane, time_step, shape.nx, shape.ny, shape.nz, kC, kEta0);
    }
    return cudaGetLastError();
  }

  bool capture_graph(int graph_steps, cudaGraphExec_t* executable,
                     std::string* error) {
    cudaGraph_t graph = nullptr;
    if (!cuda_fail(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                   "begin CUDA Graph capture", error)) return false;
    cudaError_t status = cudaSuccess;
    float* ge = dE;
    float* geo = dEo;
    float* gpe = dpE;
    float* gpeo = dpEo;
    float* gh = dH;
    float* gho = dHo;
    float* gph = dpH;
    float* gpho = dpHo;
    for (int s = 0; s < graph_steps && status == cudaSuccess; ++s) {
      status = enqueue_e(gh, gpe, ge, geo, gpeo, 0);
      std::swap(ge, geo); std::swap(gpe, gpeo);
      if (status != cudaSuccess) break;
      status = enqueue_h(ge, gph, gh, gho, gpho, 0);
      std::swap(gh, gho); std::swap(gph, gpho);
    }
    cudaError_t end_status = cudaStreamEndCapture(stream, &graph);
    if (status != cudaSuccess) {
      if (graph != nullptr) cudaGraphDestroy(graph);
      return cuda_fail(status, "capture CUDA Graph kernel", error);
    }
    if (!cuda_fail(end_status, "end CUDA Graph capture", error)) return false;
    if (!cuda_fail(cudaGraphInstantiate(executable, graph, nullptr, nullptr, 0),
                   "instantiate CUDA Graph", error)) {
      cudaGraphDestroy(graph);
      return false;
    }
    cudaGraphDestroy(graph);
    return true;
  }

  bool setup(std::string* error, const SourceData* source_data,
             const DetectorData* detector_data, double dt = 0,
             const std::vector<float>* omega = nullptr,
             const PhasorOptions* settings = nullptr, const FieldProbe* region = nullptr) {
    release();
    plane_detector = omega != nullptr;
    phasor_values = 4;
    phasor_region.reset();
    if (region) phasor_region = *region;
    inverse = settings && settings->inverse;
    weight = 1.f;
    detector_active.clear();
    if (settings) {
      int recorded = detector_data->steps;
      if (recorded <= 0 || recorded > std::numeric_limits<int>::max()/2)
        return fail(error, "invalid phasor step count");
      if (settings->recording) {
        if (!settings->recording->calculate_on_list(recorded,dt,detector_active,error)) return false;
        recorded = int(std::count(detector_active.begin(),detector_active.end(),true));
      }
      // A disabled detector retains its initial all-zero output.
      if (settings->scaling == PhasorScaling::Continuous && recorded)
        weight = float(2.0 / recorded);
    }
    has_source = source_data != nullptr;
    has_detector = detector_data != nullptr;
    if (has_source) source = *source_data;
    if (has_detector) detector = *detector_data;
    if (!validate_case(error)) return false;
    if (region && (!valid_region(*region) || region->components > 63))
      return fail(error, "invalid spatial phasor region or component mask");
    if (!configure_profile()) return false;
    configure_pml();
    if (!cuda_fail(cudaStreamCreate(&stream), "create CUDA stream", error) ||
        !cuda_fail(cudaEventCreate(&event_start), "create start event", error) ||
        !cuda_fail(cudaEventCreate(&event_end), "create end event", error)) return false;
    if (!allocate_copy(&dE, host.E, "allocate E", error) ||
        !allocate_copy(&dH, host.H, "allocate H", error) ||
        !allocate_copy(&dpE, host.psi_E, "allocate psi_E", error) ||
        !allocate_copy(&dpH, host.psi_H, "allocate psi_H", error) ||
        !allocate_copy(&da, use_z_profile ? a_profile : host.a, "allocate a", error) ||
        !allocate_copy(&db, use_z_profile ? b_profile : host.b, "allocate b", error) ||
        (!use_z_profile && !allocate_copy(&dik, host.invk, "allocate invk", error)) ||
        !allocate_copy(&die, use_z_profile ? material_values : host.inv_eps, "allocate inv_eps", error) ||
        (!use_z_profile && !allocate_copy(&dim, host.inv_mu, "allocate inv_mu", error)) ||
        (!use_z_profile && !allocate_copy(&dse, host.sigma_e, "allocate sigma_e", error)) ||
        (!use_z_profile && !allocate_copy(&dsh, host.sigma_h, "allocate sigma_h", error)) ||
        !allocate_copy(&dEo, host.E, "allocate E output", error) ||
        !allocate_copy(&dHo, host.H, "allocate H output", error) ||
        !allocate_copy(&dpEo, host.psi_E, "allocate psi_E output", error) ||
        !allocate_copy(&dpHo, host.psi_H, "allocate psi_H output", error)) return false;
    if (use_z_profile) {
      if (!cuda_fail(cudaMalloc(reinterpret_cast<void**>(&d_material_id),
                                material_ids.size() * sizeof(unsigned char)),
                     "allocate material ids", error) ||
          !cuda_fail(cudaMemcpy(d_material_id, material_ids.data(),
                                material_ids.size() * sizeof(unsigned char),
                                cudaMemcpyHostToDevice), "copy material ids", error)) return false;
    }
    if (!setup_auxiliary(dt,omega,error)) return false;
    if (options.enable_cuda_graph && !has_source && !has_detector) {
      if (!capture_graph(2, &graph_pair_exec, error) ||
          !capture_graph(1, &graph_tail_exec, error)) return false;
      graph_valid = true;
    }
    step_index = 0;
    timing_started = false;
    is_initialized = true;
    return true;
  }

  template<bool Continuous, bool Spectrum, bool Sampled>
  void launch_plane(int z, int t) {
    const dim3 grid(2,frequencies);
    const float* field = Sampled ? spectrum_samples : dE;
    if (shape.nx == 160)
      large_plane_phasor<false,Spectrum,Sampled,Continuous><<<grid,1024,0,stream>>>(
          field,dphasor,dphase,z,shape.nz,t,domega,weight,inverse);
    else
      plane_phasor_kernel<false,Spectrum,Sampled,Continuous>
          <<<grid,shape.nx == 40 ? 128 : 416,0,stream>>>(
              field,dphasor,dphase,z,shape.nx,shape.ny,shape.nz,t,domega,weight,inverse);
  }

  template<bool Continuous>
  void launch_phasor(int z, int t) {
    if (spectrum_samples) launch_plane<Continuous,true,true>(z,t);
    else if (domega) launch_plane<Continuous,true,false>(z,t);
    else launch_plane<Continuous,false,false>(z,t);
  }

  bool measure_region(int step, std::string* error) {
    FieldProbe region = *phasor_region;
    region.reduce_volume = false;  // always multiply by phase before averaging
    const size_t cells = cell_count(region.extent);
    const unsigned channels = __builtin_popcount(region.components);
    if (!enqueue_sample(region,cells,spectrum_samples,error)) return false;
    auto* state = reinterpret_cast<float2*>(dphasor);
    if (phasor_passes.empty()) {
      const size_t values = cells*channels;
      probe::accumulate_phasor<<<dim3((values+255)/256,frequencies),256,0,stream>>>(
          spectrum_samples,values,state,dphase,domega,step,weight,inverse);
      return cuda_fail(cudaGetLastError(), "record spatial phasors",error);
    }
    float2* next = partial_phasor;
    const float2* previous = nullptr;
    for (const auto& pass : phasor_passes) {
      const dim3 grid(pass.groups,frequencies,channels);
      const unsigned threads = 32*((pass.width+511)/512);
      float2* output = pass.groups == 1 ? state : next;
      if (previous)
        probe::phasor_rows<false><<<grid,threads,0,stream>>>(nullptr,previous,output,
            pass.count,pass.width,1.f/float(cells),nullptr,nullptr,step,weight,inverse);
      else
        probe::phasor_rows<true><<<grid,threads,0,stream>>>(spectrum_samples,nullptr,output,
            pass.count,pass.width,1.f/float(cells),dphase,domega,step,weight,inverse);
      if (!cuda_fail(cudaGetLastError(), "reduce spatial phasors",error)) return false;
      previous = output;
      if (pass.groups > 1) next += size_t(pass.groups)*frequencies*channels;
    }
    return true;
  }

  bool launch_step(int time_step, std::string* error) {
    if (!is_initialized) return fail(error, "CUDA stepper is not initialized");
    if (time_step != step_index) return fail(error, "time_step must equal the next step index");
    if (has_source && time_step >= source.steps) return fail(error, "time_step exceeds source length");
    if (has_detector && time_step >= detector.steps) return fail(error, "time_step exceeds detector length");
    graph_valid = false;
    if (!timing_started && !cuda_fail(cudaEventRecord(event_start, stream), "record start event", error)) return false;
    timing_started = true;
    cudaError_t status = enqueue_e(dH, dpE, dE, dEo, dpEo, time_step);
    if (!cuda_fail(status, "launch E kernel", error)) return false;
    std::swap(dE, dEo); std::swap(dpE, dpEo);
    status = enqueue_h(dE, dpH, dH, dHo, dpHo, time_step);
    if (!cuda_fail(status, "launch H kernel", error)) return false;
    std::swap(dH, dHo); std::swap(dpH, dpHo);
    if (has_detector && (detector_active.empty() || detector_active[time_step])) {
      const int z = detector.monitor_z;
      if (phasor_region) {
        if (!measure_region(time_step,error)) return false;
      } else if (plane_detector) {
        if (spectrum_samples) {
          sample_spectrum<<<(plane+255)/256,256,0,stream>>>(dE,spectrum_samples,z,shape.nx,shape.nz);
          if (!cuda_fail(cudaGetLastError(), "sample detector plane",error)) return false;
        }
        if (weight == 1.f) launch_phasor<false>(z,time_step);
        else launch_phasor<true>(z,time_step);
      } else {
        phasor_kernel<<<1,1,0,stream>>>(dE,dphasor,dphase,z,shape.nx,shape.ny,shape.nz,time_step);
      }
      if (!cuda_fail(cudaGetLastError(), "launch detector kernel", error)) return false;
    }
    ++step_index;
    if (!cuda_fail(cudaEventRecord(event_end, stream), "record end event", error)) return false;
    return true;
  }

  struct Samples {
    size_t cells, stride;
    float* frames;
  };

  bool valid_region(const FieldProbe& region) const {
    const auto size = region.extent;
    return region.x >= 0 && region.y >= 0 && region.z >= 0 &&
           size.nx > 0 && size.ny > 0 && size.nz > 0 &&
           region.x <= shape.nx-size.nx && region.y <= shape.ny-size.ny &&
           region.z <= shape.nz-size.nz && region.components && region.components <= 1023;
  }

  bool prepare_samples(const FieldProbe& region, size_t frames, Samples& layout,
                       std::vector<float>& output, std::string* error) {
    if (!valid_region(region)) return fail(error, "invalid detector bounds or component mask");
    const auto size = region.extent;
    const size_t count = cell_count(size);
    const unsigned channels = __builtin_popcount(region.components);
    const size_t stride = region.reduce_volume ? channels : count*channels;
    size_t scratch = 0;
    if (region.reduce_volume && count > 1) {
      scratch = channels*count;
      const unsigned width = probe::row_width(count);
      if (count > width) scratch += channels*((count+width-1)/width);
    }
    if (scratch > output.max_size() || frames > (output.max_size()-scratch)/stride)
      return fail(error, "sample history too large");
    const size_t values = scratch + stride*frames;
    if (values > probe_capacity) {
      if (!cuda_fail(cudaFree(probe_buffer), "release sample buffer", error)) return false;
      probe_buffer = nullptr;
      probe_capacity = 0;
      if (!cuda_fail(cudaMalloc(&probe_buffer,values*sizeof(float)), "allocate samples", error))
        return false;
      probe_capacity = values;
    }
    output.resize(stride*frames);
    layout = {count,stride,probe_buffer+scratch};
    return true;
  }

  bool enqueue_sample(const FieldProbe& region, size_t count, float* frame, std::string* error) {
    const bool reduce = region.reduce_volume && count > 1;
    float* result = reduce ? probe_buffer : frame;
    const unsigned grid = (count+255)/256;
    // After each swap dHo holds H from the preceding half-step, including
    // the second update of a two-step graph replay.
    const probe::Materials materials{die,dim,d_material_id};
    if (region.exact_interpolation)
      probe::gather<true><<<grid,256,0,stream>>>(dE,dH,dHo,shape,n,region,result,count,materials);
    else
      probe::gather<false><<<grid,256,0,stream>>>(dE,dH,dHo,shape,n,region,result,count,materials);
    if (!cuda_fail(cudaGetLastError(), "launch field sampling", error)) return false;
    if (reduce) {
      const unsigned channels = __builtin_popcount(region.components);
      float* next = result + channels*count;
      const unsigned means = __builtin_popcount(region.components & 0x3fu);
      for (size_t remaining=count; remaining>1;) {
        const unsigned width = probe::row_width(remaining);
        const unsigned rows = (remaining+width-1)/width;
        const unsigned threads = 32*((width+511)/512);
        // Intermediate sums alternate between the two scratch regions.
        // The last block writes its result directly into this frame.
        if (rows == 1) next = frame;
        probe::reduce_rows<<<dim3(rows,channels),threads,0,stream>>>(
            result,next,remaining,width,rows == 1 ? means : 0,1.f/float(count));
        if (!cuda_fail(cudaGetLastError(), "reduce field samples", error)) return false;
        std::swap(result,next);
        remaining = rows;
      }
    }
    return true;
  }

  bool download(const Samples& layout, std::vector<float>& output, std::string* error) {
    return cuda_fail(cudaMemcpyAsync(output.data(),layout.frames,output.size()*sizeof(float),
                                     cudaMemcpyDeviceToHost,stream), "copy samples", error) &&
           cuda_fail(cudaStreamSynchronize(stream), "finish sampling", error);
  }

  bool copy_state(CaseData& output, std::string* error) const {
    if (!is_initialized) return fail(error, "CUDA stepper is not initialized");
    if (!cuda_fail(cudaStreamSynchronize(stream), "synchronize state copy", error)) return false;
    output = host;
    if (!cuda_fail(cudaMemcpy(output.E.data(), dE, output.E.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy E", error) ||
        !cuda_fail(cudaMemcpy(output.H.data(), dH, output.H.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy H", error) ||
        !cuda_fail(cudaMemcpy(output.psi_E.data(), dpE, output.psi_E.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy psi_E", error) ||
        !cuda_fail(cudaMemcpy(output.psi_H.data(), dpH, output.psi_H.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy psi_H", error)) return false;
    return true;
  }

  bool run_graph(int steps, std::string* error) {
    if (steps <= 0) return true;
    if (graph_pair_exec == nullptr || graph_tail_exec == nullptr) {
      return fail(error, "CUDA Graph path was not captured");
    }
    if (!timing_started && !cuda_fail(cudaEventRecord(event_start, stream),
                                      "record start event", error)) return false;
    timing_started = true;
    for (int pair = 0; pair < steps / 2; ++pair) {
      if (!cuda_fail(cudaGraphLaunch(graph_pair_exec, stream),
                     "launch pair CUDA Graph", error)) return false;
    }
    if (steps % 2 != 0) {
      if (!cuda_fail(cudaGraphLaunch(graph_tail_exec, stream),
                     "launch tail CUDA Graph", error)) return false;
      std::swap(dE, dEo); std::swap(dpE, dpEo);
      std::swap(dH, dHo); std::swap(dpH, dpHo);
      graph_valid = false;
    }
    step_index += steps;
    return cuda_fail(cudaEventRecord(event_end, stream), "record end event", error);
  }
};

CudaStepper::CudaStepper(CaseData initial, StepperOptions options)
    : impl_(std::make_unique<Impl>(std::move(initial), options)) {}
CudaStepper::~CudaStepper() = default;
CudaStepper::CudaStepper(CudaStepper&&) noexcept = default;
CudaStepper& CudaStepper::operator=(CudaStepper&&) noexcept = default;

bool CudaStepper::initialize(const SourceData* source, const DetectorData* detector,
                            std::string* error) {
  return impl_->setup(error, source, detector);
}
bool CudaStepper::initialize_plane_detector(const SourceData* source, const DetectorSpec& spec,
                                            float dt, float omega, std::string* error) {
  return initialize_spectrum(source,spec,dt,{omega},error);
}
bool CudaStepper::initialize_spectrum(const SourceData* source, const DetectorSpec& spec,
                                      float dt, const std::vector<float>& omega,
                                      std::string* error) {
  return initialize_phasor(source,spec,dt,omega,{PhasorScaling::Pulse,false,std::nullopt},error);
}
bool CudaStepper::initialize_phasor(const SourceData* source, const DetectorSpec& spec,
                                    double dt, const std::vector<float>& omega,
                                    const PhasorOptions& settings, std::string* error) {
  const DetectorData detector{spec.shape,spec.steps,spec.monitor_z,{}};
  return impl_->setup(error,source,&detector,dt,&omega,&settings);
}
bool CudaStepper::initialize_field_phasor(const SourceData* source, const FieldProbe& region,
                                          int steps, double dt, const std::vector<float>& omega,
                                          const PhasorOptions& settings, std::string* error) {
  const DetectorData detector{impl_->host.shape,steps,region.z,{}};
  return impl_->setup(error,source,&detector,dt,&omega,&settings,&region);
}
bool CudaStepper::step(int time_step, std::string* error) {
  return impl_->launch_step(time_step, error);
}
bool CudaStepper::run(int time_step, int steps, std::string* error) {
  if (steps < 0) return fail(error, "steps must be non-negative");
  if (time_step != impl_->step_index) return fail(error, "run start does not equal next step index");
  if (impl_->options.enable_cuda_graph && impl_->graph_valid &&
      !impl_->has_source && !impl_->has_detector && steps > 0) {
    return impl_->run_graph(steps, error);
  }
  for (int i = 0; i < steps; ++i) {
    if (!impl_->launch_step(time_step + i, error)) return false;
  }
  return true;
}
bool CudaStepper::copy_state(CaseData& output, std::string* error) const {
  return impl_->copy_state(output, error);
}
bool CudaStepper::sample_fields(const FieldProbe& region, std::vector<float>& output,
                                std::string* error) const {
  if (!impl_->is_initialized || impl_->step_index == 0)
    return fail(error, "sampling requires a completed step");
  Impl::Samples samples;
  return impl_->prepare_samples(region,1,samples,output,error) &&
         impl_->enqueue_sample(region,samples.cells,samples.frames,error) &&
         impl_->download(samples,output,error);
}

bool CudaStepper::run_sampled(const FieldProbe& region, const std::vector<int>& completed_steps,
                              std::vector<float>& output, std::string* error) {
  if (!impl_->is_initialized) return fail(error, "CUDA stepper is not initialized");
  if (completed_steps.empty()) return fail(error, "sample schedule is empty");
  int previous = current_step();
  for (int end : completed_steps) {
    if (end <= previous) return fail(error, "sample steps must increase from current_step");
    if ((impl_->has_source && end > impl_->source.steps) ||
        (impl_->has_detector && end > impl_->detector.steps))
      return fail(error, "sample schedule exceeds source or detector length");
    previous = end;
  }
  Impl::Samples samples;
  if (!impl_->prepare_samples(region,completed_steps.size(),samples,output,error)) return false;
  float* frame = samples.frames;
  for (int end : completed_steps) {
    if (!run(current_step(),end-current_step(),error) ||
        !impl_->enqueue_sample(region,samples.cells,frame,error)) return false;
    frame += samples.stride;
  }
  return impl_->download(samples,output,error);
}
bool CudaStepper::copy_detector_phasor(std::vector<float>& output,
                                       std::string* error) const {
  if (!impl_->is_initialized) return fail(error, "CUDA stepper is not initialized");
  if (!impl_->has_detector) return fail(error, "no detector was supplied");
  if (!cuda_fail(cudaStreamSynchronize(impl_->stream), "synchronize detector", error)) return false;
  output.resize(impl_->phasor_values);
  return cuda_fail(cudaMemcpy(output.data(), impl_->dphasor, output.size() * sizeof(float),
                              cudaMemcpyDeviceToHost), "copy detector phasor", error);
}
double CudaStepper::kernel_seconds(std::string* error) const {
  if (!impl_->is_initialized) { fail(error, "CUDA stepper is not initialized"); return -1.0; }
  if (!impl_->timing_started) return 0.0;
  if (!cuda_fail(cudaEventSynchronize(impl_->event_end), "synchronize timing", error)) return -1.0;
  float milliseconds = 0.0f;
  if (!cuda_fail(cudaEventElapsedTime(&milliseconds, impl_->event_start, impl_->event_end),
                 "read timing", error)) return -1.0;
  return static_cast<double>(milliseconds) / 1000.0;
}
bool CudaStepper::initialized() const noexcept { return impl_->is_initialized; }
int CudaStepper::current_step() const noexcept { return impl_->step_index; }

}  // namespace fdtdx_cuda
