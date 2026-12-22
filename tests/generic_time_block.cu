// Exploratory generic M-case time-block runner.
// The production CLI has a separate explicit entry point. This runner keeps a
// direct host-side cross-check for profile and source assumptions.
#include "time_block.cuh"
#include "fdtdx_cuda/case_io.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <unordered_map>
#include <cmath>
#include <vector>

static bool cuda_ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
  return false;
}

static bool write_state(const char* path, const fdtdx_cuda::CaseData& state) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out.write(reinterpret_cast<const char*>(&state.shape), sizeof(state.shape));
  for (const auto* values : {&state.E, &state.H, &state.psi_E, &state.psi_H})
    out.write(reinterpret_cast<const char*>(values->data()),
              static_cast<std::streamsize>(values->size() * sizeof(float)));
  return static_cast<bool>(out);
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s case.bin output.bin steps [width] [source.bin]\n", argv[0]);
    return 2;
  }
  fdtdx_cuda::CaseData host;
  std::string error;
  if (!fdtdx_cuda::read_case_file(argv[1], host, &error)) {
    std::fprintf(stderr, "read case: %s\n", error.c_str());
    return 1;
  }
  const int steps = std::atoi(argv[3]);
  const int width = argc > 4 ? std::atoi(argv[4]) : 64;
  fdtdx_cuda::SourceData source;
  const bool have_source = argc > 5;
  if (have_source && !fdtdx_cuda::read_source_file(argv[5], source, &error)) {
    std::fprintf(stderr, "read source: %s\n", error.c_str());
    return 1;
  }
  const int nx = host.shape.nx, ny = host.shape.ny, nz = host.shape.nz;
  const int plane = nx * ny, n = plane * nz;
  std::vector<float> source_e, source_h;
  if (have_source) {
    if (source.shape.nx != nx || source.shape.ny != ny || source.shape.nz != nz ||
        source.steps < steps || source.source_z < 0 || source.source_z >= nz) return 7;
    source_e.resize(static_cast<size_t>(3) * steps);
    source_h.resize(static_cast<size_t>(3) * steps);
    for (int t = 0; t < steps; ++t) for (int c = 0; c < 3; ++c) {
      const size_t base = (static_cast<size_t>(t) * 3 + c) * plane;
      source_e[static_cast<size_t>(t) * 3 + c] = source.source_e[base];
      source_h[static_cast<size_t>(t) * 3 + c] = source.source_h[base];
      for (int q = 1; q < plane; ++q)
        if (source.source_e[base + q] != source.source_e[base] ||
            source.source_h[base + q] != source.source_h[base]) return 8;
    }
  }
  if (steps < 1 || width < 1 || width > 128 || 128 % width != 0) return 2;

  // The prototype is restricted to the same separable, isotropic conditions
  // required by the native time_block kernel.
  for (int c = 1; c < 3; ++c)
    for (int q = 0; q < n; ++q)
      if (host.inv_eps[c*n + q] != host.inv_eps[q] || host.inv_mu[c*n + q] != 1.0f ||
          host.sigma_e[c*n + q] != 0.0f || host.sigma_h[c*n + q] != 0.0f)
        return 3;
  for (int component = 0; component < 6; ++component)
    for (int q = 1; q < n; ++q)
      if (host.a[component*n + q] != host.a[component*n + (q % nz)] ||
          host.b[component*n + q] != host.b[component*n + (q % nz)]) return 4;
  for (int component = 0; component < 6; ++component)
    for (int k = 0; k < nz; ++k)
      if (host.invk[component*n + k] != 1.0f) return 5;

  std::vector<float> material_values(256, 1.0f);
  std::unordered_map<std::uint32_t, unsigned char> ids;
  std::vector<unsigned char> material(n);
  for (int q = 0; q < n; ++q) {
    const std::uint32_t bits = *reinterpret_cast<const std::uint32_t*>(&host.inv_eps[q]);
    auto it = ids.find(bits);
    if (it == ids.end()) {
      if (ids.size() >= 256) return 6;
      const unsigned char id = static_cast<unsigned char>(ids.size());
      ids.emplace(bits, id);
      material_values[id] = host.inv_eps[q];
      material[q] = id;
    } else material[q] = it->second;
  }
  std::vector<float> profiles(12 * nz);
  for (int c = 0; c < 6; ++c) {
    std::copy_n(host.a.data() + c*n, nz, profiles.data() + c*nz);
    std::copy_n(host.b.data() + c*n, nz, profiles.data() + (6+c)*nz);
  }

  float *d_fields = nullptr, *d_profiles = nullptr, *d_source_e = nullptr, *d_source_h = nullptr;
  unsigned char* d_material = nullptr;
  if (!cuda_ok(cudaMalloc(&d_fields, 18ull*n*sizeof(float)), "allocate fields") ||
      !cuda_ok(cudaMalloc(&d_profiles, profiles.size()*sizeof(float)), "allocate profiles") ||
      !cuda_ok(cudaMalloc(&d_material, material.size()), "allocate material") ||
      (have_source && (!cuda_ok(cudaMalloc(&d_source_e, source_e.size()*sizeof(float)), "allocate E source") ||
                       !cuda_ok(cudaMalloc(&d_source_h, source_h.size()*sizeof(float)), "allocate H source")))) return 1;
  if (!cuda_ok(cudaMemcpy(d_fields, host.E.data(), 3ull*n*sizeof(float), cudaMemcpyHostToDevice), "copy E") ||
      !cuda_ok(cudaMemcpy(d_fields+3ull*n, host.H.data(), 3ull*n*sizeof(float), cudaMemcpyHostToDevice), "copy H") ||
      !cuda_ok(cudaMemcpy(d_fields+6ull*n, host.psi_E.data(), 6ull*n*sizeof(float), cudaMemcpyHostToDevice), "copy psi E") ||
      !cuda_ok(cudaMemcpy(d_fields+12ull*n, host.psi_H.data(), 6ull*n*sizeof(float), cudaMemcpyHostToDevice), "copy psi H") ||
      !cuda_ok(cudaMemcpy(d_profiles, profiles.data(), profiles.size()*sizeof(float), cudaMemcpyHostToDevice), "copy profiles") ||
      !cuda_ok(cudaMemcpy(d_material, material.data(), material.size(), cudaMemcpyHostToDevice), "copy material") ||
      !cuda_ok(cudaMemcpyToSymbol(c_inv_eps_values, material_values.data(), material_values.size()*sizeof(float)), "copy material table") ||
      (have_source && (!cuda_ok(cudaMemcpy(d_source_e, source_e.data(), source_e.size()*sizeof(float), cudaMemcpyHostToDevice), "copy E source") ||
                       !cuda_ok(cudaMemcpy(d_source_h, source_h.data(), source_h.size()*sizeof(float), cudaMemcpyHostToDevice), "copy H source")))) return 1;

  cudaStream_t stream = nullptr;
  if (!cuda_ok(cudaStreamCreate(&stream), "create stream")) return 1;
  if (!cuda_ok(cudaDeviceSynchronize(), "pre-stream synchronize")) return 1;
  const float c = 0.99f / 1.7320508075688772f;
  const pillar::Grid grid{nx, ny, nz, 0, steps, have_source ? source.source_z : -1, -1, 5e-9};
  const dim3 block(width, 128 / width);
  const dim3 grid_xy(ny / block.y, nx);
  const int depth = width;
  cudaEvent_t event_start = nullptr, event_end = nullptr;
  if (!cuda_ok(cudaEventCreate(&event_start), "create start event") ||
      !cuda_ok(cudaEventCreate(&event_end), "create end event")) return 1;
  cudaEventRecord(event_start, stream);
  // Same dependency-safe slab schedule as the native path. Every slab is
  // advanced through all requested steps before moving to the next slab.
  auto enqueue_batch = [&](int base, int count) -> bool {
    for (int left = 0; left < nz; left += depth) {
      const int right = std::min(nz, left + depth);
      for (int local_t = 0; local_t < count; ++local_t) {
        const int t = base + local_t;
        const int e0 = std::max(0, left - t);
        const int e1 = right == nz ? nz : std::min(nz, right - t);
        const int h0 = std::max(0, left - t - 1);
        const int h1 = right == nz ? nz : std::min(nz, right - t - 1);
        if (e1 > e0) {
          const dim3 launch(grid_xy.x, grid_xy.y, (e1-e0+width-1)/width);
          time_block::update<true,0,false,false><<<launch,block,0,stream>>>(d_fields,d_fields+3*n,d_fields+6*n,
              d_material,d_profiles,d_profiles+6*nz,have_source ? d_source_e : nullptr,t,grid,e0,e1,c);
          if (!cuda_ok(cudaGetLastError(), "launch E")) return false;
        }
        if (h1 > h0) {
          const dim3 launch(grid_xy.x, grid_xy.y, (h1-h0+width-1)/width);
          time_block::update<false,0,false,false><<<launch,block,0,stream>>>(d_fields+3*n,d_fields,d_fields+12*n,
              d_material,d_profiles,d_profiles+6*nz,have_source ? d_source_h : nullptr,t,grid,h0,h1,c);
          if (!cuda_ok(cudaGetLastError(), "launch H")) return false;
        }
      }
    }
    return true;
  };
  cudaGraphExec_t graph_exec = nullptr;
  if (!have_source && steps >= 2 * depth) {
    if (!cuda_ok(cudaDeviceSynchronize(), "pre-capture synchronize")) return 1;
    cudaGraph_t graph = nullptr;
    if (!cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin graph")) return 1;
    const bool captured = enqueue_batch(0, depth);
    if (!cuda_ok(cudaStreamEndCapture(stream, &graph), "end graph") || !captured) return 1;
    if (!cuda_ok(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate graph")) return 1;
    cudaGraphDestroy(graph);
    int base = 0;
    for (; base + depth <= steps; base += depth)
      if (!cuda_ok(cudaGraphLaunch(graph_exec, stream), "launch graph")) return 1;
    if (base < steps && !enqueue_batch(base, steps - base)) return 1;
  } else if (!enqueue_batch(0, steps)) return 1;
  if (!cuda_ok(cudaEventRecord(event_end, stream), "record end event") ||
      !cuda_ok(cudaEventSynchronize(event_end), "synchronize")) return 1;
  float elapsed_ms = 0.0f;
  cudaEventElapsedTime(&elapsed_ms, event_start, event_end);
  std::fprintf(stderr, "kernel_s %.9f steps %d cells %d\n", elapsed_ms / 1000.0f, steps, n);
  if (!cuda_ok(cudaMemcpy(host.E.data(), d_fields, 3ull*n*sizeof(float), cudaMemcpyDeviceToHost), "read E") ||
      !cuda_ok(cudaMemcpy(host.H.data(), d_fields+3ull*n, 3ull*n*sizeof(float), cudaMemcpyDeviceToHost), "read H") ||
      !cuda_ok(cudaMemcpy(host.psi_E.data(), d_fields+6ull*n, 6ull*n*sizeof(float), cudaMemcpyDeviceToHost), "read psi E") ||
      !cuda_ok(cudaMemcpy(host.psi_H.data(), d_fields+12ull*n, 6ull*n*sizeof(float), cudaMemcpyDeviceToHost), "read psi H")) return 1;
  if (graph_exec) cudaGraphExecDestroy(graph_exec);
  cudaFree(d_fields); cudaFree(d_profiles); cudaFree(d_material);
  cudaFree(d_source_e); cudaFree(d_source_h);
  cudaEventDestroy(event_start); cudaEventDestroy(event_end);
  cudaStreamDestroy(stream);
  if (!write_state(argv[2], host)) return 1;
  std::fprintf(stderr, "generic_time_block steps=%d width=%d\n", steps, width);
  return 0;
}
