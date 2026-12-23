#include <cmath>
#include <future>
#include <cerrno>
#include <type_traits>
#include <algorithm>
#include "fdtd_kernels.cuh"
#include "gaussian_plane.cuh"
#include "pillar.cuh"
#include "bic.cuh"
#include "bic_detector.cuh"
#include "bic_empty.cuh"
#include "supercell.cuh"
#include "time_block.cuh"
#include "fdtdx_cuda/bic_transmission.hpp"
#include "fdtdx_cuda/pillar_response.hpp"

static int simulate(int argc, const char* const* argv, fdtdx_cuda::Spectrum* spectrum_out = nullptr,
                    fdtdx_cuda::PillarPhasor* pillar_out = nullptr, bool save_fields = true) {
  bool gaussian = false;
  int src_z = -1;
  double dx = 0, wavelength = 0, bandwidth = 0;
  float h_offset = 0;
  bool plane_detector = false;
  float dt = 0, omega = 0;
  bool lossless = false, fast_detector = false, record_detector = false, cuda_graph = false;
  bool adaptive_record_detector = false;
  bool sparse_psi = true, material_first = false;
  bool z_profile = true, z_profile_explicit = false;
  // Warp shuffles are the default for the z-contiguous layout.  The explicit
  // opt-out keeps the pre-optimization shared-memory path available for A/B
  // measurements and rollback.
  bool warp_z_neighbors = true;
  int generic_time_block_width = 0, generic_time_block_depth = 0;
  bool generic_time_block_auto = false;
  const auto generic_time_block_requested = [&]() {
    return generic_time_block_width || generic_time_block_auto;
  };
  std::string checkpoint_prefix;
  std::string trace_output;
  int trace_i = -1, trace_j = -1, trace_k = -1;
  std::vector<const char*> positional;
  const bool xl = argc > 1 && std::strcmp(argv[1], "--pillar-xl") == 0;
  const bool bic_s = argc > 1 && !std::strcmp(argv[1],"--bic-s");
  const bool spectrum = bic_s || (argc > 1 && !std::strcmp(argv[1],"--bic-m"));
  bool empty = false, tilt_set = false, uniform = false, full_grid = false;
  bool scalar_spectrum = false;
  double tilt = 12.;
  const bool small = xl || bic_s || (argc > 1 && std::strcmp(argv[1], "--pillar-s") == 0);
  const bool large = argc > 1 && std::strcmp(argv[1], "--pillar-l") == 0;
  const bool native = spectrum || small || large || (argc > 1 && std::strcmp(argv[1], "--pillar-m") == 0);
  const auto grid = spectrum ? (bic_s ? bic::small : bic::medium) :
                    small ? pillar::small : large ? pillar::large : pillar::medium;
  const bool pillar_m = native && !small && !large && !spectrum;
  pillar::Rectangle rectangle;
  int plane_threads = 0;
  int native_steps = grid.steps, width = 0, depth = 0;
  bool planes = false, layout_set = false;
  bool in_place = small, block_graph = false, graph_set = false;
  if (native) {
    bool valid = argc >= 4 && (!std::strcmp(argv[3], "x") || !std::strcmp(argv[3], "y"));
    bool buffer_set = false, steps_set = false, rectangle_set = false;
    auto positive = [&](int index, int limit) {
      char* end = nullptr;
      long value = std::strtol(argv[index], &end, 10);
      valid = valid && !*end && value >= 1 && value <= limit;
      return valid ? static_cast<int>(value) : 0;
    };
    for (int i = 4; valid && i < argc; ++i) {
      const std::string option(argv[i]);
      if ((option == "--in-place" || option == "--double-buffer") && !buffer_set) {
        in_place = option == "--in-place";
        buffer_set = true;
      } else if ((option == "--block-graph" || option == "--no-block-graph") && !graph_set) {
        block_graph = option == "--block-graph";
        graph_set = true;
      } else if ((option == "--plane-layout" || option == "--depth-layout") && !layout_set) {
        layout_set = true;
        planes = option == "--plane-layout";
      } else if (spectrum && option == "--scalar-spectrum" && !scalar_spectrum) {
        scalar_spectrum = true;
      } else if (option == "--full-grid" && !full_grid) {
        full_grid = true;
      } else if (option == "--empty" && !empty && !tilt_set && !rectangle_set) {
        if (!spectrum) rectangle = {0.,0.};
        empty = true;
      } else if (spectrum && option == "--tilt-deg" && !empty && !tilt_set && i+1 < argc) {
        tilt_set = true;
        const char* token = argv[++i];
        char* end = nullptr;
        errno = 0;
        tilt = std::strtod(token, &end);
        valid = !errno && token != end && !*end && std::isfinite(tilt);
      } else if (!spectrum && !empty && option == "--width-nm" && !rectangle_set && i+2 < argc) {
        rectangle_set = true;
        for (double* side : {&rectangle.width_x_nm, &rectangle.width_y_nm}) {
          const char* token = argv[++i];
          char* end = nullptr;
          errno = 0;
          *side = std::strtod(token, &end);
          valid = valid && !errno && token != end && !*end;
        }
        valid = valid && rectangle.valid();
      } else if (option == "--steps" && !steps_set && i+1 < argc) {
        native_steps = positive(++i, grid.steps);
        steps_set = true;
      } else if (option == "--plane-threads" && !plane_threads && i+1 < argc) {
        plane_threads = positive(++i,1024);
        valid = valid && plane_threads%32 == 0 && grid.nx*grid.ny%plane_threads == 0;
      } else if (option == "--time-block" && !width && i+2 < argc) {
        width = positive(++i, 128);
        depth = positive(++i, width/2-1);
        valid = valid && (width == 32 || width == 64 || width == 128 ||
                          (pillar_m && width == 80) ||
                          (large && (width == 16 || width == 24 || width == 40 || width == 48)));
      } else valid = false;
    }
    if (!valid || (full_grid && !empty) || (width && buffer_set && !in_place)) {
      std::fprintf(stderr, "usage: %s --pillar-s|--pillar-m|--pillar-l|--pillar-xl|--bic-s|--bic-m output.bin x|y [--width-nm X Y | --empty [--full-grid] | --tilt-deg D] [--scalar-spectrum] [--plane-layout|--depth-layout] [--double-buffer|--in-place] [--steps N] [--plane-threads N] [--time-block width depth] [--block-graph|--no-block-graph] [--warp-z-neighbors|--no-warp-z-neighbors]\n", argv[0]);
      return 1;
    }
    uniform = empty && !full_grid && !width && !buffer_set && !layout_set && !graph_set;
    if (uniform) in_place = true;
    // The entire S field fits in L2. Keep one slab and replay a batch
    // without cutting the detector or shifting the slab boundary.
    if (small && !xl && !uniform && !width && !buffer_set && !full_grid &&
        (!layout_set || planes)) {
      planes = true;
      width = grid.nz;
      depth = 32;
      if (!graph_set) block_graph = true;
    }
    // An L plane holds four times as many samples as an M plane.
    // Use a thinner slab to leave room for the CPML history in L2.
    // M has 80x80 samples per layer. Its transverse layout can use 80 layers
    // per slab, while the depth layout requires a power-of-two width.
    const bool wide = pillar_m && (!layout_set || planes);
    const int default_width = large ? 24 : wide ? 80 : 64;
    const int default_depth = large ? 11 : wide ? 32 : 24;
    if (!uniform && !width && !buffer_set && !small) {
      width = default_width;
      depth = default_depth;
    }
    if (!graph_set && !small && ((width == default_width && depth == default_depth) ||
                                  (pillar_m && width == 64 && depth == 24)))
      block_graph = true;
    if (!layout_set && !small) planes = width;
    if (layout_set && (!width || xl)) {
      std::fprintf(stderr, "layout selection requires time-blocked S, M or L\n");
      return 1;
    }
    if (width && !planes && width != 32 && width != 64 && width != 128) {
      std::fprintf(stderr, "this slab width requires --plane-layout\n");
      return 1;
    }
    if (plane_threads && !planes) {
      std::fprintf(stderr,"--plane-threads requires plane layout\n");
      return 1;
    }
    if (block_graph && !width) {
      std::fprintf(stderr, "--block-graph requires time blocking\n");
      return 1;
    }
    if (width) {
      in_place = true;
      std::fprintf(stderr, "time_block_width=%d depth=%d\n", width, depth);
    }
    positional = {argv[1], argv[2]};
    gaussian = material_first = plane_detector = true;
    src_z = grid.source_z;
    dx = grid.dx;
    wavelength = spectrum ? bic::wavelength : pillar::wavelength;
    bandwidth = .2;
    h_offset = .874773204f; // Yee half-cell delay in units of dt for all grids
    dt = float(.99 / std::sqrt(3.) * dx / pillar::speed);
    omega = float(2 * pillar::pi) * float(pillar::speed / wavelength);
  }
  for (int ai = native ? argc : 1; ai < argc; ++ai) {
    if (std::strcmp(argv[ai], "--lossless") == 0) lossless = true;
    else if (std::strcmp(argv[ai], "--gaussian-plane") == 0) {
      if (ai + 5 >= argc) return 1;
      gaussian = true;
      src_z = std::atoi(argv[++ai]);
      dx = std::strtod(argv[++ai], nullptr);
      wavelength = std::strtod(argv[++ai], nullptr);
      bandwidth = std::strtod(argv[++ai], nullptr);
      h_offset = std::strtof(argv[++ai], nullptr);
      if (!(dx > 0 && wavelength > 0 && bandwidth > 0 && std::isfinite(dx+wavelength+bandwidth+h_offset))) return 1;
    }
    else if (std::strcmp(argv[ai], "--plane-detector") == 0) plane_detector = true;
    else if (std::strcmp(argv[ai], "--detector-clock") == 0) {
      if (ai + 2 >= argc) return 1;
      dt = std::strtof(argv[++ai], nullptr);
      omega = std::strtof(argv[++ai], nullptr);
      if (!(dt > 0 && omega > 0 && std::isfinite(dt*omega))) return 1;
    }
    else if (std::strcmp(argv[ai], "--fast-detector") == 0) fast_detector = true;
    else if (std::strcmp(argv[ai], "--record-detector") == 0) record_detector = true;
    else if (std::strcmp(argv[ai], "--cuda-graph") == 0) cuda_graph = true;
    else if (std::strcmp(argv[ai], "--material-first") == 0) material_first = true;
    else if (std::strcmp(argv[ai], "--warp-z-neighbors") == 0) warp_z_neighbors = true;
    else if (std::strcmp(argv[ai], "--no-warp-z-neighbors") == 0) warp_z_neighbors = false;
    else if (std::strcmp(argv[ai], "--generic-time-block") == 0 && ai + 1 < argc &&
             !generic_time_block_width && !generic_time_block_auto) {
      const char* mode = argv[++ai];
      if (std::strcmp(mode, "auto") == 0) {
        generic_time_block_auto = true;
      } else {
        if (ai + 1 >= argc) return 1;
        generic_time_block_width = std::atoi(mode);
        generic_time_block_depth = std::atoi(argv[++ai]);
        if ((generic_time_block_width != 32 && generic_time_block_width != 64 && generic_time_block_width != 128) ||
            generic_time_block_depth < 1 || generic_time_block_depth > 128) return 1;
      }
    }
    else if (std::strcmp(argv[ai], "--dense-psi") == 0) sparse_psi = false;
    else if (std::strcmp(argv[ai], "--z-profile") == 0) { z_profile = true; z_profile_explicit = true; }
    else if (std::strcmp(argv[ai], "--no-z-profile") == 0) z_profile = false;
    else if (std::strcmp(argv[ai], "--checkpoint-prefix") == 0) {
      if (ai + 1 >= argc) {
        std::fprintf(stderr, "--checkpoint-prefix requires a path prefix\n");
        return 1;
      }
      checkpoint_prefix = argv[++ai];
    } else if (std::strcmp(argv[ai], "--trace-cell") == 0) {
      if (ai + 3 >= argc) {
        std::fprintf(stderr, "--trace-cell requires i j k\n");
        return 1;
      }
      trace_i = std::atoi(argv[++ai]);
      trace_j = std::atoi(argv[++ai]);
      trace_k = std::atoi(argv[++ai]);
    } else if (std::strcmp(argv[ai], "--trace-output") == 0) {
      if (ai + 1 >= argc) {
        std::fprintf(stderr, "--trace-output requires a path\n");
        return 1;
      }
      trace_output = argv[++ai];
    } else positional.push_back(argv[ai]);
  }
  bool trace_enabled = trace_i >= 0 || trace_j >= 0 || trace_k >= 0 || !trace_output.empty();
  if (trace_enabled && (trace_i < 0 || trace_j < 0 || trace_k < 0 || trace_output.empty())) {
    std::fprintf(stderr, "--trace-cell and --trace-output must be provided together\n");
    return 1;
  }
  if (positional.size() < 2 || positional.size() > 5 || (fast_detector + record_detector + plane_detector > 1) ||
      (!native && (plane_detector || dt > 0) && positional.size() != 5) || (dt > 0 && record_detector)) {
    std::fprintf(stderr, "usage: %s input.bin output.bin [steps] [source.bin|x|y] [--gaussian-plane z dx_m wavelength_m relative_bandwidth h_offset] [detector.bin] [--lossless] [--fast-detector|--record-detector|--plane-detector] [--detector-clock dt omega] [--cuda-graph] [--z-profile|--no-z-profile] [--dense-psi] [--material-first] [--warp-z-neighbors|--no-warp-z-neighbors] [--generic-time-block auto|width depth] [--checkpoint-prefix prefix] [--trace-cell i j k --trace-output path]\n", argv[0]);
    return 1;
  }
  int steps = native ? native_steps : positional.size() >= 3 ? std::atoi(positional[2]) : 1;
  if (steps < 0) { std::fprintf(stderr, "steps must be non-negative\n"); return 1; }
  fdtdx_cuda::CaseData input_case;
  std::string input_error;
  const auto case_read_start = std::chrono::steady_clock::now();
  if (native) {
    input_case.shape = {grid.nx, grid.ny, grid.nz};
  } else if (!fdtdx_cuda::read_case_file(positional[0], input_case, &input_error)) {
    std::fprintf(stderr, "%s\n", input_error.c_str());
    return 1;
  }
  const double case_read_s = native ? 0.0 : std::chrono::duration<double>(
      std::chrono::steady_clock::now() - case_read_start).count();
  if (!native) std::fprintf(stderr, "case_read_s %.9f\n", case_read_s);
  Header h = input_case.shape;
  int nx=h.nx, ny=h.ny, nz=h.nz;
  const long long cell_count = static_cast<long long>(nx) * ny * nz;
  if (cell_count > static_cast<long long>(INT32_MAX)) {
    std::fprintf(stderr, "invalid grid dimensions %d x %d x %d\n", nx, ny, nz);
    return 1;
  }
  if (trace_enabled && (trace_i >= nx || trace_j >= ny || trace_k >= nz)) {
    std::fprintf(stderr, "trace cell (%d,%d,%d) is outside %d x %d x %d\n",
                 trace_i, trace_j, trace_k, nx, ny, nz);
    return 1;
  }
  int n=static_cast<int>(cell_count); size_t nf=sizeof(float);
  auto E = std::move(input_case.E), H = std::move(input_case.H);
  auto pE = std::move(input_case.psi_E), pH = std::move(input_case.psi_H);
  auto a = std::move(input_case.a), b = std::move(input_case.b);
  auto ik = std::move(input_case.invk), ie = std::move(input_case.inv_eps);
  auto im = std::move(input_case.inv_mu), se = std::move(input_case.sigma_e);
  auto sh = std::move(input_case.sigma_h);
  std::vector<float> a_profile, b_profile;
  std::vector<unsigned char> material_ids;
  float material_values[256] = {};
  int material_count = 0;
  float *profiles = nullptr, *generic_profiles = nullptr;
  if (native) {
    const auto values = pillar::Rectangle::inverse_permittivities();
    CUDA_OK(cudaMemcpyToSymbol(c_inv_eps_values, values.data(), values.size()*nf));
    CUDA_OK(cudaMalloc(&profiles, 12*nz*nf));
    CUDA_OK(cudaMemset(profiles, 0, 12*nz*nf));
    pillar::cpml<<<(nz+127)/128,128>>>(profiles, profiles+6*nz, grid);
    CUDA_OK(cudaGetLastError());
  } else if (z_profile) {
    if (nz > MAX_PROFILE_Z) {
      if (z_profile_explicit) {
        std::fprintf(stderr, "--z-profile supports nz <= %d\n", MAX_PROFILE_Z);
        return 1;
      }
      z_profile = false;
      std::fprintf(stderr, "z_profile=fallback reason=nz_limit\n");
    }
    if (z_profile) {
      a_profile.resize(6 * nz); b_profile.resize(6 * nz);
    auto extract_profile = [&](const std::vector<float>& full, std::vector<float>& profile) {
      for (int comp = 0; comp < 6; ++comp) for (int k = 0; k < nz; ++k) {
        float value = full[(size_t)comp * n + k];
        profile[(size_t)comp * nz + k] = value;
        for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j) {
          size_t q0 = (size_t)(i * ny + j) * nz + k;
          if (full[(size_t)comp * n + q0] != value) return false;
        }
      }
      return true;
    };
    if (!extract_profile(a, a_profile) || !extract_profile(b, b_profile)) {
      if (z_profile_explicit) {
        std::fprintf(stderr, "--z-profile requested but a/b are not x/y separable\n");
        return 1;
      }
      z_profile = false;
      std::fprintf(stderr, "z_profile=fallback reason=nonseparable_a_or_b\n");
    }
    if (z_profile) {
      bool simple_profile = true;
      for (int k = 0; k < nz; ++k) {
        if (a_profile[k] != 0.0f || a_profile[nz + k] != 0.0f ||
            a_profile[3 * nz + k] != 0.0f || a_profile[4 * nz + k] != 0.0f ||
            b_profile[k] != 1.0f || b_profile[nz + k] != 1.0f ||
            b_profile[3 * nz + k] != 1.0f || b_profile[4 * nz + k] != 1.0f) simple_profile = false;
      }
      for (size_t q0 = 0; q0 < ik.size(); ++q0) if (ik[q0] != 1.0f) simple_profile = false;
      for (size_t q0 = 0; q0 < im.size(); ++q0) if (im[q0] != 1.0f) simple_profile = false;
      for (size_t q0 = 0; q0 < se.size(); ++q0) if (se[q0] != 0.0f) simple_profile = false;
      for (size_t q0 = 0; q0 < sh.size(); ++q0) if (sh[q0] != 0.0f) simple_profile = false;
      material_ids.resize(n);
      for (int q0 = 0; q0 < n; ++q0) {
        float value = ie[q0];
        int id = -1;
        for (int candidate = 0; candidate < material_count; ++candidate)
          if (material_values[candidate] == value) { id = candidate; break; }
        if (id < 0) {
          if (material_count >= 256) { simple_profile = false; break; }
          id = material_count;
          material_values[material_count++] = value;
        }
        material_ids[q0] = static_cast<unsigned char>(id);
        if (ie[n + q0] != value || ie[2 * n + q0] != value) simple_profile = false;
      }
      if (!simple_profile) {
        if (z_profile_explicit) {
          std::fprintf(stderr, "--z-profile requires zero/one transverse CPML coefficients, invk=1, and uniform lossless magnetic material\n");
          return 1;
        }
        z_profile = false;
        std::fprintf(stderr, "z_profile=fallback reason=nontrivial_transverse_coefficients\n");
      }
    }
    if (z_profile) {
      CUDA_OK(cudaMemcpyToSymbol(c_a_profile, a_profile.data(), a_profile.size() * nf));
      CUDA_OK(cudaMemcpyToSymbol(c_b_profile, b_profile.data(), b_profile.size() * nf));
      CUDA_OK(cudaMemcpyToSymbol(c_inv_eps_values, material_values, material_count * nf));
      std::fprintf(stderr, "z_profile=verified nz=%d\n", nz);
    }
    }
  }
  if (generic_time_block_width) {
    if (native || !z_profile || generic_time_block_depth < 1 ||
        generic_time_block_depth > 128 || (128 % generic_time_block_width) != 0 ||
        (ny % (128 / generic_time_block_width)) != 0) {
      std::fprintf(stderr, "--generic-time-block requires a non-native z-profile grid with compatible ny\n");
      return 1;
    }
    if (generic_time_block_width > nz) generic_time_block_width = nz;
  }
  int pml = 0; bool any_active = false; int first_inactive = -1; bool active_after_gap = false;
  for (int k=0; !native && k<nz/2; ++k) {
    bool active=false;
    for (int comp=0; comp<6; ++comp) if (b[comp*n+k] != 1.0f) active=true;
    if (active) { if (first_inactive >= 0) active_after_gap = true; any_active = true; }
    else if (first_inactive < 0) first_inactive = k;
  }
  if (any_active && first_inactive > 0 && !active_after_gap) pml = first_inactive;
  else if (any_active) pml = -1;
  else pml = 0;
  bool zero_interior_psi = pml >= 0;
  if (!native && zero_interior_psi) {
    for (int comp = 0; comp < 6 && zero_interior_psi; ++comp)
      for (int i = 0; i < nx && zero_interior_psi; ++i)
        for (int j = 0; j < ny && zero_interior_psi; ++j) {
          for (int k = pml; k < nz - pml; ++k) {
            size_t q0 = (size_t)(i * ny + j) * nz + k;
            if (pE[(size_t)comp * n + q0] != 0.0f ||
                pH[(size_t)comp * n + q0] != 0.0f) {
              zero_interior_psi = false;
              break;
            }
          }
        }
  }
  int plane=nx*ny; std::vector<float> src_e, src_h; float *dsrc_e=nullptr,*dsrc_h=nullptr;
  // Large planes are faster when interpolation records are reduced once after
  // propagation. Keep the explicit fast path for small cases, and cap the
  // extra history at 1 GiB to avoid surprising memory use.
  if (fast_detector && !native && dt == 0 && plane >= 6400) {
    const std::uint64_t history_bytes = static_cast<std::uint64_t>(steps) *
                                        static_cast<std::uint64_t>(plane) * 2u * sizeof(float);
    if (history_bytes <= (1ull << 30)) {
      fast_detector = false;
      record_detector = true;
      adaptive_record_detector = true;
    }
  }
  if (adaptive_record_detector) std::fprintf(stderr, "detector_mode=adaptive_record\n");

  const int source_stride = gaussian ? 1 : plane;

  if (!native && gaussian) {
    if (positional.size() < 4 || (std::strcmp(positional[3], "x") && std::strcmp(positional[3], "y")) ||
        src_z < 0 || src_z >= nz || steps <= 0 || steps > INT32_MAX/3) {
      std::fprintf(stderr, "Gaussian plane requires x or y, valid z and positive steps\n");
      return 1;
    }
    for (size_t q = src_z; q < ie.size(); q += nz) {
      if (ie[q] != 1 || im[q] != 1 || se[q] != 0 || sh[q] != 0) {
        std::fprintf(stderr, "Gaussian plane requires vacuum at source z\n");
        return 1;
      }
    }
  } else if (positional.size() >= 4) {
    fdtdx_cuda::SourceData source;
    std::string source_error;
    if (!fdtdx_cuda::read_source_file(positional[3], source, &source_error) ||
        source.shape.nx != nx || source.shape.ny != ny || source.shape.nz != nz) {
      std::fprintf(stderr, "invalid source file: %s\n", source_error.c_str());
      return 1;
    }
    if (source.steps < steps) {
      std::fprintf(stderr, "invalid source step count\n");
      return 1;
    }
    src_z = source.source_z;
    src_e = std::move(source.source_e);
    src_h = std::move(source.source_h);
  }
  int monitor_z=-1; std::vector<float> phase; float *dphase=nullptr, *dphasor=nullptr; bool have_detector=false;
  if (native) {
    monitor_z = grid.monitor_z;
    have_detector = true;
    phase.resize((spectrum ? 1 : 2)*steps);
  } else if (positional.size() >= 5) {
    fdtdx_cuda::DetectorData detector;
    std::string detector_error;
    if (!fdtdx_cuda::read_detector_file(positional[4], detector, &detector_error) ||
        detector.shape.nx != nx || detector.shape.ny != ny || detector.shape.nz != nz) {
      std::fprintf(stderr, "invalid detector file: %s\n", detector_error.c_str());
      return 1;
    }
    if (detector.steps < steps) {
      std::fprintf(stderr, "invalid detector step count\n");
      return 1;
    }
    monitor_z = detector.monitor_z;
    phase = std::move(detector.phase);
    have_detector=true;
  }
  std::vector<float> generic_source_e, generic_source_h;
  bool generic_uniform_source = false;
  if (generic_time_block_width && gaussian) {
    std::fprintf(stderr, "--generic-time-block does not yet support --gaussian-plane\n");
    return 1;
  }
  if (generic_time_block_requested() && positional.size() >= 4) {
    if (src_e.size() < static_cast<size_t>(steps) * 3 * plane ||
        src_h.size() < static_cast<size_t>(steps) * 3 * plane) {
      std::fprintf(stderr, "--generic-time-block source size is invalid\n");
      return 1;
    }
    generic_source_e.resize(static_cast<size_t>(steps) * 3);
    generic_source_h.resize(static_cast<size_t>(steps) * 3);
    generic_uniform_source = true;
    for (int step = 0; step < steps && generic_uniform_source; ++step) {
      for (int component = 0; component < 3 && generic_uniform_source; ++component) {
        const size_t base = (static_cast<size_t>(step) * 3 + component) * plane;
        generic_source_e[static_cast<size_t>(step) * 3 + component] = src_e[base];
        generic_source_h[static_cast<size_t>(step) * 3 + component] = src_h[base];
        for (int q = 1; q < plane; ++q) {
          if (src_e[base + q] != src_e[base] || src_h[base + q] != src_h[base]) {
            generic_uniform_source = false;
            break;
          }
        }
      }
    }
    if (!generic_uniform_source) {
      if (generic_time_block_auto) {
        generic_time_block_auto = false;
        generic_time_block_width = 0;
        generic_time_block_depth = 0;
        std::fprintf(stderr, "generic_time_block=auto fallback reason=nonuniform_source\n");
      } else {
        std::fprintf(stderr, "--generic-time-block requires a uniform plane source\n");
        return 1;
      }
    }
  }
  if (generic_time_block_requested() &&
      (!checkpoint_prefix.empty() || trace_enabled)) {
    std::fprintf(stderr, "--generic-time-block currently supports no checkpoint or trace output\n");
    return 1;
  }
  const auto device_setup_start = std::chrono::steady_clock::now();
  float *dE,*dH,*dpE,*dpH;
  float *da=nullptr,*db=nullptr,*dik=nullptr,*die=nullptr,*dim=nullptr,*dse=nullptr,*dsh=nullptr;
  float *dpartial=nullptr, *drecord=nullptr, *dtrace=nullptr;
  float *generic_source_e_d = nullptr, *generic_source_h_d = nullptr;
  int *generic_step_base_d = nullptr;
  int *generic_step_base_h = nullptr;
  unsigned char* d_material_id = nullptr;
  float *dEo,*dHo,*dpEo,*dpHo;
  auto alloc = [&](float** p, size_t bytes){ return cudaMalloc((void**)p, bytes); };
  const size_t field_bytes = 3*nf*n;
  CUDA_OK(alloc(&dE, field_bytes)); CUDA_OK(alloc(&dH,field_bytes)); CUDA_OK(alloc(&dpE,2*field_bytes)); CUDA_OK(alloc(&dpH,2*field_bytes));
  if (native) {
    // Consecutive threads access distinct z coefficients. Global reads can
    // coalesce these addresses, while constant loads serialize each address.
    da=profiles;
    db=profiles+6*nz;
    dik=die=dim=dse=dsh=nullptr;
  } else if (z_profile) {
    // The z-profile kernels read CPML coefficients and isotropic material
    // values from constant memory plus the compact material-id table.  The
    // full per-cell coefficient arrays are compile-time dead arguments on
    // this path, so leave their device pointers null and avoid allocating or
    // copying them.  Non-z-profile inputs retain the general path below.
  } else {
    CUDA_OK(alloc(&da,a.size()*nf)); CUDA_OK(alloc(&db,b.size()*nf)); CUDA_OK(alloc(&dik,ik.size()*nf)); CUDA_OK(alloc(&die,ie.size()*nf)); CUDA_OK(alloc(&dim,im.size()*nf)); CUDA_OK(alloc(&dse,se.size()*nf)); CUDA_OK(alloc(&dsh,sh.size()*nf));
  }
  if (in_place) {
    dEo=dE; dHo=dH; dpEo=dpE; dpHo=dpH;
  } else {
    CUDA_OK(alloc(&dEo,field_bytes)); CUDA_OK(alloc(&dHo,field_bytes)); CUDA_OK(alloc(&dpEo,2*field_bytes)); CUDA_OK(alloc(&dpHo,2*field_bytes));
  }
  std::fprintf(stderr, "state_buffers=%d state_bytes=%zu\n", in_place ? 1 : 2,
               6*field_bytes*(in_place ? 1 : 2));
  auto positive_zero = [](float x) { return x == 0.0f && !std::signbit(x); };
  sparse_psi = native || (sparse_psi && z_profile &&
      std::all_of(pE.begin(), pE.end(), positive_zero) &&
      std::all_of(pH.begin(), pH.end(), positive_zero) &&
      std::all_of(b_profile.begin(), b_profile.end(), [](float x) { return std::isfinite(x) && x >= 0; }));
  if (sparse_psi && !in_place) {
    CUDA_OK(cudaMemset(dpEo, 0, 2*field_bytes));
    CUDA_OK(cudaMemset(dpHo, 0, 2*field_bytes));
  }
  std::fprintf(stderr, "psi_storage=%s\n", sparse_psi ? "sparse_updates" : "dense_updates");
  if (generic_time_block_width && !sparse_psi) {
    std::fprintf(stderr, "--generic-time-block requires zero initial CPML history\n");
    return 1;
  }
  if (generic_time_block_auto) {
    // The generic time-block kernel trades extra slab launches for temporal
    // reuse.  Profiling shows that it wins only when a slab spans enough z
    // planes and the transverse launch shape is compatible.  These are
    // runtime-verifiable properties, so small grids, non-separable profiles,
    // nonzero CPML history, and observable side effects keep the reference
    // kernel without requiring an input-specific special case.
    const bool source_supported = src_e.empty() || generic_uniform_source;
    const bool auto_supported = !native && z_profile && sparse_psi &&
                                !gaussian && source_supported && !have_detector &&
                                checkpoint_prefix.empty() && !trace_enabled &&
                                // Four temporal batches amortize graph setup and
                                // the serial slab traversal on short runs.
                                steps >= 128 && nz >= 256 && ny % 2 == 0 &&
                                static_cast<long long>(nx) * ny >= 4096;
    if (auto_supported) {
      generic_time_block_width = 64;
      generic_time_block_depth = 40;
      std::fprintf(stderr, "generic_time_block=auto selected width=64 depth=40\n");
    } else {
      generic_time_block_auto = false;
      std::fprintf(stderr, "generic_time_block=auto fallback reason=runtime_conditions\n");
    }
  }
  // Explicit mode allocates the compact profile together with the other
  // device inputs above.  Auto mode is decided after the initial-state checks,
  // so allocate it here when the runtime selects the path.
  if (generic_time_block_width && !generic_profiles) {
    CUDA_OK(cudaMalloc(&generic_profiles, 12ull*nz*nf));
    CUDA_OK(cudaMemcpy(generic_profiles, a_profile.data(), 6ull*nz*nf, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(generic_profiles + 6ull*nz, b_profile.data(), 6ull*nz*nf, cudaMemcpyHostToDevice));
  }
  auto copy = [&](float* d, const std::vector<float>& x){ return cudaMemcpy(d,x.data(),x.size()*nf,cudaMemcpyHostToDevice); };
  if (native) {
    // The incident pulse is injected during stepping. All fields start at +0.
    CUDA_OK(cudaMemset(dE, 0, field_bytes));
    CUDA_OK(cudaMemset(dH, 0, field_bytes));
    CUDA_OK(cudaMemset(dpE, 0, 2*field_bytes));
    CUDA_OK(cudaMemset(dpH, 0, 2*field_bytes));
  } else {
    CUDA_OK(copy(dE,E)); CUDA_OK(copy(dH,H)); CUDA_OK(copy(dpE,pE)); CUDA_OK(copy(dpH,pH));
    if (!z_profile) {
      CUDA_OK(copy(da,a)); CUDA_OK(copy(db,b)); CUDA_OK(copy(dik,ik)); CUDA_OK(copy(die,ie)); CUDA_OK(copy(dim,im)); CUDA_OK(copy(dse,se)); CUDA_OK(copy(dsh,sh));
    }
  }
  if (uniform) {
    std::fprintf(stderr,"uniform_substrate=true\n");
  } else if (native) {
    CUDA_OK(cudaMalloc(&d_material_id, n));
    if (spectrum) {
      unsigned char* workspace = nullptr;
      CUDA_OK(cudaMalloc(&workspace,plane));
      const auto bars = bic::make_bars(tilt,empty ? 0. : 140.);
      CUDA_OK(bic::build_material(d_material_id,workspace,nx,bars,planes,nullptr));
      CUDA_OK(cudaFree(workspace));
    } else {
      const auto coverage = rectangle.coverage<pillar::large.nx>(nx,ny);
      pillar::material<<<(n+255)/256,256>>>(d_material_id, grid, coverage, planes);
      CUDA_OK(cudaGetLastError());
    }
  } else if (z_profile) {
    CUDA_OK(cudaMalloc((void**)&d_material_id, material_ids.size() * sizeof(unsigned char)));
    CUDA_OK(cudaMemcpy(d_material_id, material_ids.data(), material_ids.size() * sizeof(unsigned char), cudaMemcpyHostToDevice));
  }
  if (gaussian) {
    auto spec = fdtdx_cuda::gaussian_plane(dx, wavelength, bandwidth, .99/std::sqrt(3.),
                                           xl ? supercell::samples : plane, h_offset, (native ? argv[3] : positional[3])[0] == 'y');
    CUDA_OK(alloc(&dsrc_e, 3ull*steps*nf));
    CUDA_OK(alloc(&dsrc_h, 3ull*steps*nf));
    fdtdx_cuda::generate_plane<<<(steps+255)/256,256>>>(spec,dsrc_e,dsrc_h,steps);
    CUDA_OK(cudaGetLastError());
  } else if (!src_e.empty()) { CUDA_OK(alloc(&dsrc_e,src_e.size()*nf)); CUDA_OK(alloc(&dsrc_h,src_h.size()*nf)); CUDA_OK(cudaMemcpy(dsrc_e,src_e.data(),src_e.size()*nf,cudaMemcpyHostToDevice)); CUDA_OK(cudaMemcpy(dsrc_h,src_h.data(),src_h.size()*nf,cudaMemcpyHostToDevice)); }
  if (generic_uniform_source) {
    CUDA_OK(cudaMalloc(&generic_source_e_d, generic_source_e.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&generic_source_h_d, generic_source_h.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(generic_source_e_d, generic_source_e.data(), generic_source_e.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(generic_source_h_d, generic_source_h.data(), generic_source_h.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  if (generic_time_block_width && generic_uniform_source) {
    CUDA_OK(cudaMalloc(&generic_step_base_d, sizeof(int)));
    CUDA_OK(cudaMemset(generic_step_base_d, 0, sizeof(int)));
    const int batch_count = (steps + generic_time_block_depth - 1) / generic_time_block_depth;
    CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&generic_step_base_h),
                          static_cast<size_t>(batch_count) * sizeof(int), cudaHostAllocPortable));
    for (int batch = 0; batch < batch_count; ++batch)
      generic_step_base_h[batch] = batch * generic_time_block_depth;
  }
  float* d_omega = nullptr;
  const size_t phasor_size = spectrum ? bic::output_floats : 4;
  constexpr int detector_threads = 512;
  int detector_blocks = (plane + detector_threads - 1) / detector_threads;
  const bool batch_spectrum = spectrum && !uniform && planes && !scalar_spectrum;
  if (batch_spectrum) {
    CUDA_OK(alloc(&drecord,2ull*plane*depth*nf));
    CUDA_OK(alloc(&dpartial,size_t(bic::output_floats)*depth*nf));
  }
  if (have_detector) {
    CUDA_OK(alloc(&dphase,phase.size()*nf)); CUDA_OK(cudaMemcpy(dphase,phase.data(),phase.size()*nf,cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&dphasor,phasor_size*nf));
    CUDA_OK(cudaMemset(dphasor,0,phasor_size*nf));
    if (spectrum) {
      const auto frequencies = bic::angular_frequencies();
      CUDA_OK(cudaMalloc(&d_omega,sizeof(frequencies)));
      CUDA_OK(cudaMemcpy(d_omega,frequencies.data(),sizeof(frequencies),cudaMemcpyHostToDevice));
      bic::timestamps<<<(steps+255)/256,256>>>(dphase,dt,0,steps);
      CUDA_OK(cudaGetLastError());
    } else if (dt > 0 && steps > 0) {
      detector_clock<<<(steps+255)/256,256>>>(dphase, steps, dt, omega);
      CUDA_OK(cudaGetLastError());
    }
    if (fast_detector) CUDA_OK(cudaMalloc((void**)&drecord,2ull*plane*nf));
    if (record_detector) CUDA_OK(cudaMalloc((void**)&drecord,(size_t)steps*plane*2*nf));
  }
  const double device_setup_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - device_setup_start).count();
  std::fprintf(stderr, "device_setup_s %.9f\n", device_setup_s);
  const int trace_q = trace_enabled ? (trace_i * ny + trace_j) * nz + trace_k : -1;
  if (trace_enabled) CUDA_OK(cudaMalloc((void**)&dtrace, static_cast<size_t>(steps) * 18 * nf));
  bool material_lossless = lossless;
  if (material_lossless) {
    for (size_t q = 0; q < se.size() && material_lossless; ++q)
      if (se[q] != 0.0f || sh[q] != 0.0f) material_lossless = false;
    for (size_t q = 0; q < im.size() && material_lossless; ++q)
      if (im[q] != 1.0f) material_lossless = false;
  }
  // The specialized equations reorder floating-point operations.  That is
  // observably different from the original fdtdx reference for arbitrary
  // initial fields, even when sigma is zero.  Keep the implementation for
  // later work, but use the reference-order kernel until a bitwise proof is
  // available.
  bool use_lossless = false;
  if (cuda_graph && (gaussian || !src_e.empty() || generic_uniform_source || have_detector || !checkpoint_prefix.empty() || trace_enabled)) {
    std::fprintf(stderr, "--cuda-graph requires no source, detector, checkpoint, or trace output\n");
    return 1;
  }
  constexpr float c = 0.99f / 1.7320508075688772f; constexpr float eta0 = 376.730313668f;
  // 128 threads gave the best stable time on the A100 PCIe node in the
  // block-size sweep (64/128/256/512).  Each thread owns one cell, so this
  // changes scheduling only and leaves all arithmetic unchanged.
  constexpr int threads = 128;
  int blocks=(n+threads-1)/threads;
  constexpr int tile_steps = 4096;
  float *line = nullptr, *samples = nullptr;
  float2* wave_tile = nullptr;
  if (uniform) {
    CUDA_OK(cudaMalloc(&line,4*nz*nf));
    CUDA_OK(cudaMalloc(&samples,steps*nf));
    if (spectrum) CUDA_OK(cudaMalloc(&wave_tile,std::min(steps,tile_steps)*bic::waves*sizeof(float2)));
  }
  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));
  auto write_checkpoint = [&](int step) -> bool {
    if (checkpoint_prefix.empty()) return true;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    std::ostringstream path;
    path << checkpoint_prefix << "_step_" << std::setw(6) << std::setfill('0') << step << ".bin";
    std::ofstream out(path.str(), std::ios::binary);
    if (!out) return false;
    out.write((char*)&h, sizeof(h));
    auto copy_back = [](float* host, float* device, size_t bytes) {
      return cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    if (!copy_back(E.data(), dE, E.size()*nf) || !copy_back(H.data(), dH, H.size()*nf) ||
        !copy_back(pE.data(), dpE, pE.size()*nf) || !copy_back(pH.data(), dpH, pH.size()*nf)) return false;
    out.write((char*)E.data(), E.size()*nf); out.write((char*)H.data(), H.size()*nf);
    out.write((char*)pE.data(), pE.size()*nf); out.write((char*)pH.data(), pH.size()*nf);
    return static_cast<bool>(out);
  };
  auto launch_e = [&](cudaStream_t s, float* h_in, float* pe_in, float* e_in,
                      float* e_out, float* pe_out, int time_step) -> cudaError_t {
    if (use_lossless) update_e_lossless_kernel<<<blocks,threads,0,s>>>(h_in,pe_in,db,da,dik,e_in,die,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,pml,zero_interior_psi,c);
    else if (in_place && warp_z_neighbors) update_e_kernel<true, true, true, ProfileStorage::GlobalCPML, true><<<blocks,threads,0,s>>>(h_in,nullptr,db,da,dik,nullptr,die,d_material_id,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else if (in_place) update_e_kernel<true, true, true, ProfileStorage::GlobalCPML><<<blocks,threads,3*threads*sizeof(float),s>>>(h_in,nullptr,db,da,dik,nullptr,die,d_material_id,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else if (native && warp_z_neighbors) update_e_kernel<true, true, false, ProfileStorage::GlobalCPML, true><<<blocks,threads,0,s>>>(h_in,pe_in,db,da,dik,e_in,die,d_material_id,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else if (native) update_e_kernel<true, true, false, ProfileStorage::GlobalCPML><<<blocks,threads,3*threads*sizeof(float),s>>>(h_in,pe_in,db,da,dik,e_in,die,d_material_id,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else if (sparse_psi && warp_z_neighbors) update_e_kernel<true, true, false, ProfileStorage::Constant, true><<<blocks,threads,0,s>>>(h_in,pe_in,db,da,dik,e_in,die,d_material_id,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else if (sparse_psi) update_e_kernel<true, true><<<blocks,threads,3*threads*sizeof(float),s>>>(h_in,pe_in,db,da,dik,e_in,die,d_material_id,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else if (z_profile && warp_z_neighbors) update_e_kernel<true, false, false, ProfileStorage::Constant, true><<<blocks,threads,0,s>>>(h_in,pe_in,db,da,dik,e_in,die,d_material_id,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else if (z_profile) update_e_kernel<true><<<blocks,threads,3*threads*sizeof(float),s>>>(h_in,pe_in,db,da,dik,e_in,die,d_material_id,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else if (warp_z_neighbors) update_e_kernel<false, false, false, ProfileStorage::Constant, true><<<blocks,threads,0,s>>>(h_in,pe_in,db,da,dik,e_in,die,nullptr,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    else update_e_kernel<false><<<blocks,threads,3*threads*sizeof(float),s>>>(h_in,pe_in,db,da,dik,e_in,die,nullptr,dse,e_out,pe_out,dsrc_e,src_z,source_stride,time_step,nx,ny,nz,c,eta0,material_first);
    return cudaGetLastError();
  };
  auto launch_h = [&](cudaStream_t s, float* e_in, float* ph_in, float* h_in,
                      float* h_out, float* ph_out, int time_step) -> cudaError_t {
    if (use_lossless) update_h_lossless_kernel<<<blocks,threads,0,s>>>(e_in,ph_in,db,da,dik,h_in,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,pml,zero_interior_psi,c);
    else if (in_place && warp_z_neighbors) update_h_kernel<true, true, true, ProfileStorage::GlobalCPML, true><<<blocks,threads,0,s>>>(e_in,nullptr,db,da,dik,nullptr,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else if (in_place) update_h_kernel<true, true, true, ProfileStorage::GlobalCPML><<<blocks,threads,3*threads*sizeof(float),s>>>(e_in,nullptr,db,da,dik,nullptr,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else if (native && warp_z_neighbors) update_h_kernel<true, true, false, ProfileStorage::GlobalCPML, true><<<blocks,threads,0,s>>>(e_in,ph_in,db,da,dik,h_in,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else if (native) update_h_kernel<true, true, false, ProfileStorage::GlobalCPML><<<blocks,threads,3*threads*sizeof(float),s>>>(e_in,ph_in,db,da,dik,h_in,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else if (sparse_psi && warp_z_neighbors) update_h_kernel<true, true, false, ProfileStorage::Constant, true><<<blocks,threads,0,s>>>(e_in,ph_in,db,da,dik,h_in,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else if (sparse_psi) update_h_kernel<true, true><<<blocks,threads,3*threads*sizeof(float),s>>>(e_in,ph_in,db,da,dik,h_in,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else if (z_profile && warp_z_neighbors) update_h_kernel<true, false, false, ProfileStorage::Constant, true><<<blocks,threads,0,s>>>(e_in,ph_in,db,da,dik,h_in,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else if (z_profile) update_h_kernel<true><<<blocks,threads,3*threads*sizeof(float),s>>>(e_in,ph_in,db,da,dik,h_in,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else if (warp_z_neighbors) update_h_kernel<false, false, false, ProfileStorage::Constant, true><<<blocks,threads,0,s>>>(e_in,ph_in,db,da,dik,h_in,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    else update_h_kernel<false><<<blocks,threads,3*threads*sizeof(float),s>>>(e_in,ph_in,db,da,dik,h_in,dim,dsh,h_out,ph_out,dsrc_h,src_z,source_stride,time_step,nx,ny,nz,c,eta0);
    return cudaGetLastError();
  };
  float* expanded = nullptr;
  if (xl && save_fields) CUDA_OK(alloc(&expanded, supercell::values*nf));
  cudaEvent_t ev0, ev1; CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1)); CUDA_OK(cudaEventRecord(ev0, stream));
  cudaGraphExec_t graph_pair_exec = nullptr, graph_tail_exec = nullptr, batch_exec = nullptr;
  auto capture_graph = [&](int graph_steps, cudaGraphExec_t* executable) -> cudaError_t {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) return err;
    float *ge = dE, *geo = dEo, *gpe = dpE, *gpeo = dpEo;
    float *gh = dH, *gho = dHo, *gph = dpH, *gpho = dpHo;
    for (int s = 0; s < graph_steps; ++s) {
      err = launch_e(stream, gh, gpe, ge, geo, gpeo, 0);
      if (err != cudaSuccess) break;
      std::swap(ge, geo); std::swap(gpe, gpeo);
      err = launch_h(stream, ge, gph, gh, gho, gpho, 0);
      if (err != cudaSuccess) break;
      std::swap(gh, gho); std::swap(gph, gpho);
    }
    cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) return err;
    if (end_err != cudaSuccess) return end_err;
    err = cudaGraphInstantiate(executable, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    return err;
  };
  auto measure_plane = [&](int step) {
    if (spectrum && planes && !scalar_spectrum)
      bic::grouped_sample<3>(dE,dphasor,dphase,d_omega,monitor_z,nx,nz,step,stream);
    else if (spectrum) bic::sample(dE,dphasor,dphase,d_omega,monitor_z,nx,nz,step,planes,stream);
    else if (xl) supercell::detector<<<2,1024,0,stream>>>(dE,dphasor,dphase,step);
    else if (nx == 160 && ny == 160) {
      if (planes) large_plane_phasor<true><<<2,1024,0,stream>>>(dE,dphasor,dphase,monitor_z,nz,step);
      else large_plane_phasor<false><<<2,1024,0,stream>>>(dE,dphasor,dphase,monitor_z,nz,step);
    } else {
      // Preserve the upstream reduction tree independently of field layout.
      const int lanes = plane == 1600 ? 128 : 416;
      if (planes) plane_phasor_kernel<true><<<2,lanes,0,stream>>>(dE,dphasor,dphase,monitor_z,nx,ny,nz,step);
      else plane_phasor_kernel<false><<<2,lanes,0,stream>>>(dE,dphasor,dphase,monitor_z,nx,ny,nz,step);
    }
  };
  if (uniform) {
    const int pol = argv[3][0] == 'y';
    if (large) {
      static_assert(pillar::large.nz == 2*pillar::medium.nz);
      if (pol) bic::advance_empty<true,false,2><<<1,nz/2,0,stream>>>(grid,steps,c,da,db,dsrc_e,dsrc_h,samples,line);
      else bic::advance_empty<false,false,2><<<1,nz/2,0,stream>>>(grid,steps,c,da,db,dsrc_e,dsrc_h,samples,line);
    } else if (!spectrum) {
      if (pol) bic::advance_empty<true,false><<<1,nz,0,stream>>>(grid,steps,c,da,db,dsrc_e,dsrc_h,samples,line);
      else bic::advance_empty<false,false><<<1,nz,0,stream>>>(grid,steps,c,da,db,dsrc_e,dsrc_h,samples,line);
    } else if (pol) bic::advance_empty<true><<<1,nz,0,stream>>>(grid,steps,c,da,db,dsrc_e,dsrc_h,samples,line);
    else bic::advance_empty<false><<<1,nz,0,stream>>>(grid,steps,c,da,db,dsrc_e,dsrc_h,samples,line);
    CUDA_OK(cudaGetLastError());
    if (save_fields) bic::expand_empty<<<(n+255)/256,256,0,stream>>>(line,n,nz,pol,dE,dH,dpE,dpH);
    CUDA_OK(cudaGetLastError());
    if (!spectrum) {
      if (xl) bic::empty_pillar_phasor<true,true><<<1,2,0,stream>>>(samples,dphase,dphasor,steps,pol);
      else if (large) bic::empty_pillar_phasor<false,true><<<1,2,0,stream>>>(samples,dphase,dphasor,steps,pol);
      else if (small) bic::empty_pillar_phasor<true><<<1,2,0,stream>>>(samples,dphase,dphasor,steps,pol);
      else bic::empty_pillar_phasor<false><<<1,2,0,stream>>>(samples,dphase,dphasor,steps,pol);
      CUDA_OK(cudaGetLastError());
    } else for (int base=0; base<steps; base+=tile_steps) {
      const int count = std::min(tile_steps,steps-base);
      const int blocks = (count*bic::waves+127)/128;
      if (small) bic::empty_phases<true><<<blocks,128,0,stream>>>(
          samples+base,dphase+base,d_omega,wave_tile,count);
      else bic::empty_phases<false><<<blocks,128,0,stream>>>(
          samples+base,dphase+base,d_omega,wave_tile,count);
      CUDA_OK(cudaGetLastError());
      bic::accumulate_empty<<<(bic::waves+31)/32,32,0,stream>>>(wave_tile,dphasor,count,pol);
      CUDA_OK(cudaGetLastError());
    }
  } else if (width) {
    // At local step t the E slab shifts down t planes. H shifts down
    // t+1, so E(z+1) is ready and H(z) is never overwritten too soon.
    // Keep the two monitored planes in a single slab throughout the batch.
    const int first_left = width == nz ? 0 : (monitor_z + width/2) % width - width;
    // M's 80x80 plane is divisible by both values. 320 threads leaves the
    // same coalesced plane traversal with slightly lower scheduling overhead
    // than the former 640-thread block on A100.
    constexpr int small_threads = 160, medium_threads = 320;
    static_assert(pillar::small.nx*pillar::small.ny % small_threads == 0);
    static_assert(pillar::large.nx*pillar::large.ny % threads == 0);
    static_assert(pillar::medium.nx*pillar::medium.ny % medium_threads == 0);
    std::fprintf(stderr,"field_layout=%s\n",planes ? "zxy" : "xyz");
    if (!plane_threads) plane_threads = small ? small_threads : large ? threads : medium_threads;
    if (planes) std::fprintf(stderr,"plane_threads=%d\n",plane_threads);
    const dim3 block = planes ? dim3(plane_threads) : dim3(width, threads/width);
    auto region = [&](int lo, int hi) {
      if (planes) return dim3(plane/block.x,1,hi-lo);
      return dim3(ny/block.y, nx, (hi-lo+width-1)/width);
    };
    auto launch_batch = [&](auto layout, int base, int count) -> cudaError_t {
      for (int left=first_left; left<nz; left+=width) {
        const int right = left+width;
        for (int t=0; t<count; ++t) {
          const int step = base+t;
          const int e0=std::max(0,left-t), e1=right>=nz ? nz : right-t;
          const int h0=std::max(0,left-t-1), h1=right>=nz ? nz : right-t-1;
          if (e1>e0) {
            time_block::update<true,decltype(layout)::value><<<region(e0,e1),block,0,stream>>>(
                dE,dH,dpE,d_material_id,da,db,dsrc_e,step,grid,e0,e1,c);
            if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
          }
          if (h1>h0) {
            if constexpr (decltype(layout)::value != 0) {
              if (batch_spectrum && monitor_z >= h0 && monitor_z < h1) {
                time_block::update<false,decltype(layout)::value,true><<<region(h0,h1),block,0,stream>>>(
                    dH,dE,dpH,d_material_id,da,db,dsrc_h,step,grid,h0,h1,c,drecord+2*t*plane);
                if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
                continue;
              }
            }
            time_block::update<false,decltype(layout)::value><<<region(h0,h1),block,0,stream>>>(
                dH,dE,dpH,d_material_id,da,db,dsrc_h,step,grid,h0,h1,c);
            if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
          }
          if (!batch_spectrum && monitor_z >= e0 && monitor_z < e1) {
            measure_plane(step);
            if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
          }
        }
      }
      if (batch_spectrum) {
        if (small) return bic::finish_batch<40>(drecord,dpartial,dphasor,dphase,d_omega,base,count,stream);
        return bic::finish_batch<80>(drecord,dpartial,dphasor,dphase,d_omega,base,count,stream);
      }
      return cudaSuccess;
    };
    auto enqueue_batch = [&](int base, int count) {
      if (!planes) return launch_batch(std::integral_constant<int,0>{},base,count);
      if (small) return launch_batch(std::integral_constant<int,pillar::small.ny>{},base,count);
      if (large) return launch_batch(std::integral_constant<int,pillar::large.ny>{},base,count);
      return launch_batch(std::integral_constant<int,pillar::medium.ny>{},base,count);
    };
    int base = 0;
    if (block_graph && steps >= 2*depth) {
      cudaGraph_t graph = nullptr;
      // The other polarization may allocate on its own device during capture.
      CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      const auto capture_status = enqueue_batch(0,depth);
      CUDA_OK(cudaStreamEndCapture(stream,&graph));
      CUDA_OK(capture_status);
      CUDA_OK(cudaGraphInstantiate(&batch_exec,graph,nullptr,nullptr,0));
      CUDA_OK(cudaGraphDestroy(graph));
      // Every replay reads batch-local indices. Once a batch finishes,
      // its first slots can be replaced by the next disjoint input slice.
      // The stream orders copies after all previous field and detector reads.
      for (; base+depth<=steps; base+=depth) {
        if (base) {
          CUDA_OK(cudaMemcpyAsync(dsrc_e,dsrc_e+3*base,3*depth*nf,cudaMemcpyDeviceToDevice,stream));
          CUDA_OK(cudaMemcpyAsync(dsrc_h,dsrc_h+3*base,3*depth*nf,cudaMemcpyDeviceToDevice,stream));
          const int stride = spectrum ? 1 : 2;
          CUDA_OK(cudaMemcpyAsync(dphase,dphase+stride*base,stride*depth*nf,cudaMemcpyDeviceToDevice,stream));
        }
        CUDA_OK(cudaGraphLaunch(batch_exec,stream));
      }
      std::fprintf(stderr,"block_graph_replays=%d tail=%d\n",base/depth,steps-base);
    }
    // No capture for short runs. A final partial batch uses the untouched tail.
    for (; base<steps; base+=depth)
      CUDA_OK(enqueue_batch(base,std::min(depth,steps-base)));
  } else if (generic_time_block_width) {
    // Experimental generic z-slab time blocking. The state remains in the
    // established component-major, z-contiguous layout. Each slab advances
    // through the requested temporal batch before the next slab, and the
    // overlap in e0/e1 and h0/h1 supplies the one-plane dependency halo.
    const int slab_width = generic_time_block_width;
    const int batch_depth = generic_time_block_depth;
    const pillar::Grid generic_grid{nx, ny, nz, 0, steps, src_z, -1, 0.0};
    const dim3 block(slab_width, 128 / slab_width);
    const dim3 grid_xy(ny / block.y, nx);
    auto record_generic_detector = [&](int detector_step) -> cudaError_t {
      if (!have_detector) return cudaSuccess;
      if (plane_detector) {
        measure_plane(detector_step);
      } else if (fast_detector) {
        phasor_record_kernel<<<detector_blocks,detector_threads,0,stream>>>(
            dE,drecord,monitor_z,nx,ny,nz,0);
        phasor_finalize_records_kernel<<<1,1,0,stream>>>(
            drecord,dphasor,dphase,detector_step,plane);
      } else if (record_detector) {
        phasor_record_kernel<<<detector_blocks,detector_threads,0,stream>>>(
            dE,drecord,monitor_z,nx,ny,nz,detector_step);
      } else {
        phasor_kernel<<<1,1,0,stream>>>(
            dE,dphasor,dphase,monitor_z,nx,ny,nz,detector_step);
      }
      return cudaGetLastError();
    };
    auto enqueue_time_batch = [&](int base, int count) -> cudaError_t {
      for (int left = 0; left < nz; left += slab_width) {
        const int right = std::min(nz, left + slab_width);
        for (int local_t = 0; local_t < count; ++local_t) {
          const bool indexed_step = generic_uniform_source && !have_detector;
          const int region_step = base + local_t;
          const int step = indexed_step ? local_t : region_step;
          const int* step_base = indexed_step ? generic_step_base_d : nullptr;
          const int e0 = std::max(0, left - region_step);
          const int e1 = right == nz ? nz : std::min(nz, right - region_step);
          const int h0 = std::max(0, left - region_step - 1);
          const int h1 = right == nz ? nz : std::min(nz, right - region_step - 1);
          if (e1 > e0) {
            const dim3 launch(grid_xy.x, grid_xy.y, (e1-e0+slab_width-1)/slab_width);
            if (generic_uniform_source) {
              time_block::update<true, 0, false, false, true><<<launch,block,0,stream>>>(
                  dE,dH,dpE,d_material_id,generic_profiles,generic_profiles+6*nz,
                  generic_source_e_d,step,generic_grid,e0,e1,c,nullptr,step_base);
            } else {
              time_block::update<true, 0, false, false, false><<<launch,block,0,stream>>>(
                  dE,dH,dpE,d_material_id,generic_profiles,generic_profiles+6*nz,
                  nullptr,step,generic_grid,e0,e1,c);
            }
            if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
          }
          if (have_detector && monitor_z >= e0 && monitor_z < e1) {
            if (auto err = record_generic_detector(step); err != cudaSuccess) return err;
          }
          if (h1 > h0) {
            const dim3 launch(grid_xy.x, grid_xy.y, (h1-h0+slab_width-1)/slab_width);
            if (generic_uniform_source) {
              time_block::update<false, 0, false, false, true><<<launch,block,0,stream>>>(
                  dH,dE,dpH,d_material_id,generic_profiles,generic_profiles+6*nz,
                  generic_source_h_d,step,generic_grid,h0,h1,c,nullptr,step_base);
            } else {
              time_block::update<false, 0, false, false, false><<<launch,block,0,stream>>>(
                  dH,dE,dpH,d_material_id,generic_profiles,generic_profiles+6*nz,
                  nullptr,step,generic_grid,h0,h1,c);
            }
            if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
          }
        }
      }
      return cudaSuccess;
    };
    cudaGraphExec_t time_graph = nullptr;
    // Source runs use a device-resident batch base. The graph captures local
    // step numbers and reads the current base on every replay, so source
    // indexing remains dynamic without rebuilding the graph.
    if (steps >= 2 * batch_depth && !have_detector) {
      cudaGraph_t graph = nullptr;
      int zero_base = 0;
      if (generic_uniform_source)
        CUDA_OK(cudaMemcpy(generic_step_base_d, &zero_base, sizeof(zero_base), cudaMemcpyHostToDevice));
      CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      CUDA_OK(enqueue_time_batch(0, batch_depth));
      CUDA_OK(cudaStreamEndCapture(stream, &graph));
      CUDA_OK(cudaGraphInstantiate(&time_graph, graph, nullptr, nullptr, 0));
      CUDA_OK(cudaGraphDestroy(graph));
      int base = 0;
      for (; base + batch_depth <= steps; base += batch_depth) {
        if (generic_uniform_source)
          CUDA_OK(cudaMemcpyAsync(generic_step_base_d, &generic_step_base_h[base / batch_depth],
                                  sizeof(base), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaGraphLaunch(time_graph, stream));
      }
      if (base < steps) {
        if (generic_uniform_source)
          CUDA_OK(cudaMemcpyAsync(generic_step_base_d, &generic_step_base_h[base / batch_depth],
                                  sizeof(base), cudaMemcpyHostToDevice, stream));
        CUDA_OK(enqueue_time_batch(base, steps-base));
      }
    } else {
      if (generic_uniform_source) {
        int zero_base = 0;
        CUDA_OK(cudaMemcpy(generic_step_base_d, &zero_base, sizeof(zero_base), cudaMemcpyHostToDevice));
      }
      CUDA_OK(enqueue_time_batch(0, steps));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    if (time_graph) CUDA_OK(cudaGraphExecDestroy(time_graph));
    std::fprintf(stderr, "generic_time_block=enabled width=%d depth=%d\n", slab_width, batch_depth);
  } else if (cuda_graph) {
    if (steps / 2 > 0) CUDA_OK(capture_graph(2, &graph_pair_exec));
    if (steps % 2 != 0) CUDA_OK(capture_graph(1, &graph_tail_exec));
    std::fprintf(stderr, "cuda_graph=enabled pair_launches=%d tail=%d\n", steps / 2, steps % 2);
    for (int pair = 0; pair < steps / 2; ++pair) CUDA_OK(cudaGraphLaunch(graph_pair_exec, stream));
    if (steps % 2 != 0) {
      CUDA_OK(cudaGraphLaunch(graph_tail_exec, stream));
      // The pair graph returns to the original buffers. The one-step tail
      // leaves the newest state in the alternate buffers, so make the host
      // pointers agree with the device state before copies and output.
      std::swap(dE, dEo); std::swap(dpE, dpEo);
      std::swap(dH, dHo); std::swap(dpH, dpHo);
    }
  } else for (int it = 0; it < steps; ++it) {
    CUDA_OK(launch_e(stream, dH, dpE, dE, dEo, dpEo, it));
    std::swap(dE, dEo); std::swap(dpE, dpEo);
    CUDA_OK(launch_h(stream, dE, dpH, dH, dHo, dpHo, it));
    std::swap(dH, dHo); std::swap(dpH, dpHo);
    if (trace_enabled) trace_cell_kernel<<<1,1,0,stream>>>(dE,dH,dpE,dpH,dtrace,trace_q,it,n);
    if (trace_enabled) CUDA_OK(cudaGetLastError());
    if (!write_checkpoint(it + 1)) {
      std::fprintf(stderr, "failed to write checkpoint for step %d\n", it + 1);
      return 1;
    }
    if (have_detector) {
      if (plane_detector) {
        measure_plane(it);
      } else if (fast_detector) {
        // Interpolate all plane points in parallel. The final one-thread sum
        // reads q0 in the original order and preserves float32 rounding.
        phasor_record_kernel<<<detector_blocks,detector_threads,0,stream>>>(
            dE,drecord,monitor_z,nx,ny,nz,0);
        phasor_finalize_records_kernel<<<1,1,0,stream>>>(
            drecord,dphasor,dphase,it,plane);
      } else if (record_detector) {
        phasor_record_kernel<<<detector_blocks,detector_threads,0,stream>>>(dE,drecord,monitor_z,nx,ny,nz,it);
      } else phasor_kernel<<<1,1,0,stream>>>(dE,dphasor,dphase,monitor_z,nx,ny,nz,it);
      CUDA_OK(cudaGetLastError());
    }
  }
  if (xl && save_fields) {
    supercell::expand<<<(supercell::values+255)/256,256,0,stream>>>(expanded,dE,dH,dpE,dpH);
    CUDA_OK(cudaGetLastError());
  }
  CUDA_OK(cudaEventRecord(ev1, stream)); CUDA_OK(cudaEventSynchronize(ev1)); float elapsed_ms=0; CUDA_OK(cudaEventElapsedTime(&elapsed_ms,ev0,ev1));
  std::fprintf(stderr, "kernel_s %.9f steps %d cells %d\n", elapsed_ms/1000.0f, steps, n);
  if (have_detector) {
    std::vector<float> ph(phasor_size);
    if (record_detector) {
      std::vector<float> records((size_t)steps * plane * 2);
      CUDA_OK(cudaMemcpy(records.data(),drecord,records.size()*nf,cudaMemcpyDeviceToHost));
      auto reduce_start = std::chrono::steady_clock::now();
      for (int it = 0; it < steps; ++it) {
        volatile float sx = 0.0f, sy = 0.0f;
        size_t base = (size_t)it * plane * 2;
        for (int q0 = 0; q0 < plane; ++q0) { sx += records[base + 2*q0]; sy += records[base + 2*q0 + 1]; }
        float scale = 1.0f / (float)plane;
        float pc = phase[2*it], ps = phase[2*it+1];
        ph[0] += (sx * scale) * pc; ph[1] += (sx * scale) * ps;
        ph[2] += (sy * scale) * pc; ph[3] += (sy * scale) * ps;
      }
      auto reduce_end = std::chrono::steady_clock::now();
      std::fprintf(stderr, "detector_reduce_s %.9f\n", std::chrono::duration<float>(reduce_end-reduce_start).count());
    } else {
      CUDA_OK(cudaMemcpy(ph.data(),dphasor,phasor_size*nf,cudaMemcpyDeviceToHost));
    }
    if (pillar_out) {
      if (ph.size() != pillar_out->size()) return 1;
      std::copy(ph.begin(),ph.end(),pillar_out->begin());
    }
    if (spectrum_out) {
      static_assert(bic::output_floats == std::tuple_size<fdtdx_cuda::Spectrum>::value);
      if (!spectrum) return 1;
      std::copy(ph.begin(), ph.end(), spectrum_out->begin());
    }
    std::ofstream po(std::string(positional[1])+".phasor",std::ios::binary);
    po.write(reinterpret_cast<const char*>(ph.data()),phasor_size*nf);
    po.close();
    if (!po) {
      std::fprintf(stderr,"failed to write detector output\n");
      return 1;
    }
  }
  if (trace_enabled) {
    std::vector<float> trace(static_cast<size_t>(steps) * 18);
    CUDA_OK(cudaMemcpy(trace.data(), dtrace, trace.size() * nf, cudaMemcpyDeviceToHost));
    std::ofstream to(trace_output, std::ios::binary);
    if (!to) {
      std::fprintf(stderr, "failed to open trace output %s\n", trace_output.c_str());
      return 1;
    }
    int metadata[7] = {nx, ny, nz, steps, trace_i, trace_j, trace_k};
    to.write((char*)metadata, sizeof(metadata));
    to.write((char*)trace.data(), trace.size() * nf);
  }
  if (save_fields) {
    // Stream the final state once, in the same component order as write_state.
    // XL already has all components in the expanded device array.
    const Header shape = xl ? Header{supercell::width, supercell::width, supercell::nz} : h;
    std::ofstream out(positional[1], std::ios::binary);
    out.write(reinterpret_cast<const char*>(&shape), sizeof(shape));
    std::vector<float> buffer(std::min<size_t>(1u << 22, 6ull*n));
    double transfer_s = 0, write_s = 0;
    auto emit = [&](const float* device, size_t count) -> bool {
      using Clock = std::chrono::steady_clock;
      for (size_t base = 0; base < count; base += buffer.size()) {
        if (!out) return false;
        size_t bytes = std::min(buffer.size(), count-base)*nf;
        auto start = Clock::now();
        auto rc = cudaMemcpy(buffer.data(), device+base, bytes, cudaMemcpyDeviceToHost);
        if (rc != cudaSuccess) {
          std::fprintf(stderr, "state transfer: %s\n", cudaGetErrorString(rc));
          return false;
        }
        auto copied = Clock::now();
        out.write(reinterpret_cast<const char*>(buffer.data()), bytes);
        transfer_s += std::chrono::duration<double>(copied-start).count();
        write_s += std::chrono::duration<double>(Clock::now()-copied).count();
      }
      return bool(out);
    };
    double restore_s = 0;
    float* scratch = nullptr;
    if (planes) CUDA_OK(cudaMalloc(&scratch,n*nf));
    auto write_components = [&](const float* data, int count) {
      if (!planes) return emit(data, count*size_t(n));
      for (int i=0; i<count; ++i) {
        auto start = std::chrono::steady_clock::now();
        time_block::restore<<<(n+255)/256,256>>>(scratch,data+i*n,plane,nz);
        if (cudaGetLastError()!=cudaSuccess || cudaStreamSynchronize(nullptr)!=cudaSuccess) return false;
        restore_s += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if (!emit(scratch,n)) return false;
      }
      return true;
    };
    bool written = xl ? emit(expanded, supercell::values)
                      : write_components(dE,3) && write_components(dH,3) &&
                        write_components(dpE,6) && write_components(dpH,6);
    if (scratch) {
      std::fprintf(stderr,"state_restore_s %.9f\n",restore_s);
      CUDA_OK(cudaFree(scratch));
    }
    out.close();
    if (xl) CUDA_OK(cudaFree(expanded));
    if (!written || !out) {
      std::fprintf(stderr, "failed to write state %s\n", positional[1]);
      return 1;
    }
    std::fprintf(stderr, "state_d2h_s %.9f state_write_s %.9f\n", transfer_s, write_s);
  }
  if (uniform) {
    CUDA_OK(cudaFree(line)); CUDA_OK(cudaFree(samples)); CUDA_OK(cudaFree(wave_tile));
  }
  if (batch_exec != nullptr) cudaGraphExecDestroy(batch_exec);
  if (graph_pair_exec != nullptr) cudaGraphExecDestroy(graph_pair_exec);
  if (graph_tail_exec != nullptr) cudaGraphExecDestroy(graph_tail_exec);
  cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(stream); cudaFree(dE); cudaFree(dH); cudaFree(dpE); cudaFree(dpH); cudaFree(da); if (!native) cudaFree(db); cudaFree(dik); cudaFree(die); cudaFree(dim); cudaFree(dse); cudaFree(dsh); cudaFree(generic_profiles); if (!in_place) { cudaFree(dEo); cudaFree(dHo); cudaFree(dpEo); cudaFree(dpHo); } cudaFree(dsrc_e); cudaFree(dsrc_h); cudaFree(generic_source_e_d); cudaFree(generic_source_h_d); cudaFree(generic_step_base_d); cudaFreeHost(generic_step_base_h); cudaFree(dphase); cudaFree(d_omega); cudaFree(dphasor); cudaFree(dpartial); cudaFree(drecord); cudaFree(dtrace); cudaFree(d_material_id); return 0;
}

static int run_pillar_response(int argc, char** argv, const char* mode) {
  bool save_fields = true, dual = false;
  int widths = 0;
  auto usage = [&]() {
    std::fprintf(stderr,"usage: %s %s prefix [--width-nm X Y] [--no-fields] [--dual-gpu]\n",argv[0],argv[1]);
    return 1;
  };
  if (argc < 3 || !*argv[2]) return usage();
  for (int i=3; i<argc; ++i) {
    if (!std::strcmp(argv[i],"--no-fields") && save_fields) save_fields = false;
    else if (!std::strcmp(argv[i],"--dual-gpu") && !dual) dual = true;
    else if (!std::strcmp(argv[i],"--width-nm") && !widths && i+2 < argc) {
      widths = i+1;
      i += 2;
    } else return usage();
  }
  if (dual) {
    int count = 0;
    CUDA_OK(cudaGetDeviceCount(&count));
    if (count < 2) {
      std::fprintf(stderr,"--dual-gpu requires two visible CUDA devices\n");
      return 1;
    }
  }
  const std::string prefix(argv[2]);
  fdtdx_cuda::PillarResponse responses[2];
  // Each host thread owns its CUDA context, constants, stream and output paths.
  auto run = [&](int i) -> int {
    if (dual) {
      CUDA_OK(cudaSetDevice(i));
      std::fprintf(stderr,"polarization=%c cuda_device=%d\n","xy"[i],i);
    }
    const char* pol = i ? "y" : "x";
    const auto path = prefix+"."+pol, bare = path+".empty";
    const char* args[] = {argv[0],mode,path.c_str(),pol,"--width-nm",
                          widths ? argv[widths] : nullptr,widths ? argv[widths+1] : nullptr};
    const char* reference[] = {argv[0],mode,bare.c_str(),pol,"--empty"};
    fdtdx_cuda::PillarPhasor pillar{}, empty{};
    if (simulate(widths ? 7 : 4,args,nullptr,&pillar,save_fields) ||
        simulate(5,reference,nullptr,&empty,save_fields)) return 1;
    if (!fdtdx_cuda::pillar_response(pillar,empty,i,responses[i])) {
      std::fprintf(stderr,"invalid reference or nonfinite response for %s\n",pol);
      return 1;
    }
    return 0;
  };
  if (dual) {
    try {
      auto y = std::async(std::launch::async,run,1);
      const int x_status = run(0);
      const int y_status = y.get();
      if (x_status || y_status) return 1;
    } catch (const std::exception& e) {
      std::fprintf(stderr,"dual GPU run failed: %s\n",e.what());
      return 1;
    }
  } else if (run(0) || run(1)) return 1;
  return fdtdx_cuda::write_pillar_response(prefix+".json",responses);
}

int main(int argc, char** argv) {
  if (argc > 1) {
    for (const char* size : {"s","m","l","xl"}) {
      if (std::string("--pillar-response-")+size == argv[1])
        return run_pillar_response(argc,argv,(std::string("--pillar-")+size).c_str());
    }
  }
  const bool pair_s = argc > 1 && !std::strcmp(argv[1],"--bic-pair-s");
  const bool pair_m = argc > 1 && !std::strcmp(argv[1],"--bic-pair-m");
  if (!pair_s && !pair_m) return simulate(argc,argv);
  if ((argc != 4 && argc != 6) || (argc == 6 && std::strcmp(argv[4],"--tilt-deg")) ||
      !*argv[2]) {
    std::fprintf(stderr,"usage: %s --bic-pair-s|--bic-pair-m prefix x|y [--tilt-deg angle]\n",argv[0]);
    return 1;
  }

  // Validate the user-specified geometry first. Each run creates fresh
  // zero fields, source, detector and CPML state in the same CUDA context.
  const char* mode = pair_s ? "--bic-s" : "--bic-m";
  const std::string prefix(argv[2]);
  const auto bars_path = prefix + ".bars", empty_path = prefix + ".empty";
  const char* bars_args[] = {argv[0], mode, bars_path.c_str(), argv[3],
                             "--tilt-deg", argc == 6 ? argv[5] : nullptr};
  const char* empty_args[] = {argv[0], mode, empty_path.c_str(), argv[3], "--empty"};
  fdtdx_cuda::Spectrum bars{}, empty{};
  if (simulate(argc,bars_args,&bars) || simulate(5,empty_args,&empty)) return 1;
  return fdtdx_cuda::write_transmission(bars,empty,argv[3][0],prefix+".csv");
}
