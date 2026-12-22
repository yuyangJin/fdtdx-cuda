#include "domain_decomp.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
#ifndef DOMAIN_NX
#define DOMAIN_NX 8
#endif
#ifndef DOMAIN_NY
#define DOMAIN_NY 8
#endif
#ifndef DOMAIN_NZ
#define DOMAIN_NZ 16
#endif
#ifndef DOMAIN_STEPS
#define DOMAIN_STEPS 4
#endif
constexpr int nx = DOMAIN_NX, ny = DOMAIN_NY, nz = DOMAIN_NZ, steps = DOMAIN_STEPS;
constexpr int plane = nx * ny, cells = plane * nz;
constexpr float c = 0.99f / 1.7320508075688772f;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

struct Part {
  int device = -1, offset = 0, owned = 0, local_nz = 0;
  float *e = nullptr, *h = nullptr, *pe = nullptr, *ph = nullptr;
  float *a = nullptr, *b = nullptr;
  unsigned char* material = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t ready = nullptr;
};

std::vector<float> local_interleaved(const std::vector<float>& full, int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(3 * plane * local_nz, 0.0f);
  for (int lk = 0; lk < local_nz; ++lk) {
    const int gk = offset + lk - 1;
    if (gk < 0 || gk >= nz) continue;
    for (int p = 0; p < plane; ++p) {
      for (int component = 0; component < 3; ++component) {
        out[3 * (lk * plane + p) + component] =
            full[(component * plane + p) * nz + gk];
      }
    }
  }
  return out;
}

std::vector<float> local_profile(const std::vector<float>& full, int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(6 * local_nz);
  for (int component = 0; component < 6; ++component)
    for (int lk = 0; lk < local_nz; ++lk) {
      const int gk = offset + lk - 1;
      const int source_k = gk < 0 ? 0 : (gk >= nz ? nz - 1 : gk);
      out[component * local_nz + lk] = full[component * nz + source_k];
    }
  return out;
}

std::vector<unsigned char> local_material(const std::vector<unsigned char>& full,
                                          int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<unsigned char> out(plane * local_nz);
  for (int lk = 0; lk < local_nz; ++lk) {
    const int gk = offset + lk - 1;
    const int source_k = gk < 0 ? 0 : (gk >= nz ? nz - 1 : gk);
    for (int p = 0; p < plane; ++p) out[lk * plane + p] = full[p * nz + source_k];
  }
  return out;
}

void allocate_part(Part& part, int device, int offset, int owned,
                   const std::vector<float>& full_e, const std::vector<float>& full_h,
                   const std::vector<unsigned char>& full_material,
                   const std::vector<float>& profile_a,
                   const std::vector<float>& profile_b) {
  part.device = device; part.offset = offset; part.owned = owned; part.local_nz = owned + 2;
  check(cudaSetDevice(device), "set device");
  check(cudaStreamCreateWithFlags(&part.stream, cudaStreamNonBlocking), "create domain stream");
  check(cudaEventCreateWithFlags(&part.ready, cudaEventDisableTiming), "create domain event");
  const auto e = local_interleaved(full_e, offset, owned);
  const auto h = local_interleaved(full_h, offset, owned);
  const std::vector<float> psi(6 * plane * part.local_nz, 0.0f);
  const auto a = local_profile(profile_a, offset, owned);
  const auto b = local_profile(profile_b, offset, owned);
  const auto material = local_material(full_material, offset, owned);
  check(cudaMalloc(&part.e, e.size() * sizeof(float)), "alloc E");
  check(cudaMalloc(&part.h, h.size() * sizeof(float)), "alloc H");
  check(cudaMalloc(&part.pe, psi.size() * sizeof(float)), "alloc psi E");
  check(cudaMalloc(&part.ph, psi.size() * sizeof(float)), "alloc psi H");
  check(cudaMalloc(&part.a, a.size() * sizeof(float)), "alloc a");
  check(cudaMalloc(&part.b, b.size() * sizeof(float)), "alloc b");
  check(cudaMalloc(&part.material, material.size()), "alloc material");
  check(cudaMemcpy(part.e, e.data(), e.size() * sizeof(float), cudaMemcpyHostToDevice), "copy E");
  check(cudaMemcpy(part.h, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "copy H");
  check(cudaMemcpy(part.pe, psi.data(), psi.size() * sizeof(float), cudaMemcpyHostToDevice), "copy psi E");
  check(cudaMemcpy(part.ph, psi.data(), psi.size() * sizeof(float), cudaMemcpyHostToDevice), "copy psi H");
  check(cudaMemcpy(part.a, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice), "copy a");
  check(cudaMemcpy(part.b, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice), "copy b");
  check(cudaMemcpy(part.material, material.data(), material.size(), cudaMemcpyHostToDevice), "copy material");
  const float inv_eps[2] = {1.0f, 1.7f};
  check(cudaMemcpyToSymbol(c_inv_eps_values, inv_eps, sizeof(inv_eps)), "copy material constants");
}

void launch(Part& part, bool electric) {
  check(cudaSetDevice(part.device), "set launch device");
  const int n = plane * part.local_nz;
  const int blocks = (n + 127) / 128;
  if (electric)
    domain_decomp::update_interleaved_z_profile<true><<<blocks, 128>>>(
        part.h, part.pe, part.a, part.b, part.e, part.h, part.material,
        part.e, part.pe, nx, ny, part.local_nz, c);
  else
    domain_decomp::update_interleaved_z_profile<false><<<blocks, 128>>>(
        part.e, part.ph, part.a, part.b, part.e, part.h, part.material,
        part.h, part.ph, nx, ny, part.local_nz, c);
  check(cudaGetLastError(), "launch plane-major domain kernel");
  check(cudaDeviceSynchronize(), "sync plane-major domain kernel");
}

void launch_async(Part& part, bool electric) {
  check(cudaSetDevice(part.device), "set async launch device");
  const int n = plane * part.local_nz;
  const int blocks = (n + 127) / 128;
  if (electric)
    domain_decomp::update_interleaved_z_profile<true><<<blocks, 128, 0, part.stream>>>(
        part.h, part.pe, part.a, part.b, part.e, part.h, part.material,
        part.e, part.pe, nx, ny, part.local_nz, c);
  else
    domain_decomp::update_interleaved_z_profile<false><<<blocks, 128, 0, part.stream>>>(
        part.e, part.ph, part.a, part.b, part.e, part.h, part.material,
        part.h, part.ph, nx, ny, part.local_nz, c);
  check(cudaGetLastError(), "launch async plane-major kernel");
  check(cudaEventRecord(part.ready, part.stream), "record async domain event");
}

void launch_both_async(Part& first, Part& second, bool electric) {
  std::thread first_thread([&] { launch_async(first, electric); });
  std::thread second_thread([&] { launch_async(second, electric); });
  first_thread.join();
  second_thread.join();
}

void exchange(Part& from, Part& to, float* from_field, float* to_field,
              int from_k, int to_k) {
  const size_t bytes = static_cast<size_t>(3 * plane) * sizeof(float);
  check(cudaMemcpyPeer(to_field + static_cast<size_t>(3 * to_k * plane), to.device,
                       from_field + static_cast<size_t>(3 * from_k * plane), from.device,
                       bytes), "copy contiguous halo");
}

void exchange_async(Part& from, Part& to, float* from_field, float* to_field,
                    int from_k, int to_k) {
  const size_t bytes = static_cast<size_t>(3 * plane) * sizeof(float);
  check(cudaSetDevice(to.device), "set async halo destination");
  check(cudaStreamWaitEvent(to.stream, from.ready, 0), "wait source domain event");
  check(cudaMemcpyPeerAsync(to_field + static_cast<size_t>(3 * to_k * plane), to.device,
                            from_field + static_cast<size_t>(3 * from_k * plane), from.device,
                            bytes, to.stream), "copy async contiguous halo");
}

void gather(const Part& part, const float* device_field, std::vector<float>& out) {
  check(cudaSetDevice(part.device), "set gather device");
  std::vector<float> local(3 * plane * part.local_nz);
  check(cudaMemcpy(local.data(), device_field, local.size() * sizeof(float), cudaMemcpyDeviceToHost),
        "read plane-major field");
  for (int lk = 1; lk <= part.owned; ++lk) {
    const int gk = part.offset + lk - 1;
    for (int p = 0; p < plane; ++p)
      for (int component = 0; component < 3; ++component)
        out[(component * plane + p) * nz + gk] = local[3 * (lk * plane + p) + component];
  }
}
}  // namespace

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "sync";
  const bool async_mode = std::strcmp(mode, "async") == 0 ||
                          std::strcmp(mode, "domain_async") == 0;
  const bool domain_only = std::strcmp(mode, "domain") == 0 ||
                           std::strcmp(mode, "domain_async") == 0;
  const bool single_mode = argc > 1 && std::strcmp(argv[1], "single") == 0;
  int count = 0;
  check(cudaGetDeviceCount(&count), "get device count");
  if (count < 2) return 3;
  std::mt19937 rng(1337);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> e(3 * cells), h(3 * cells);
  for (float& value : e) value = dist(rng);
  for (float& value : h) value = dist(rng);
  std::vector<unsigned char> material(cells);
  for (int p = 0; p < plane; ++p)
    for (int k = 0; k < nz; ++k) material[p * nz + k] = ((p + k) % 5) == 0;
  std::vector<float> a(6 * nz, 0.0f), b(6 * nz, 1.0f);
  for (int k = 0; k < nz; ++k) if (k < 2 || k >= nz - 2) {
    a[2 * nz + k] = 0.05f; a[5 * nz + k] = 0.07f;
    b[2 * nz + k] = 0.9f; b[5 * nz + k] = 0.88f;
  }

  float *re=nullptr, *rh=nullptr, *rpe=nullptr, *rph=nullptr, *ra=nullptr, *rb=nullptr;
  unsigned char* rm=nullptr;
  check(cudaSetDevice(0), "set reference device");
  check(cudaMalloc(&re, e.size() * sizeof(float)), "alloc ref E");
  check(cudaMalloc(&rh, h.size() * sizeof(float)), "alloc ref H");
  check(cudaMalloc(&rpe, 6 * cells * sizeof(float)), "alloc ref psi E");
  check(cudaMalloc(&rph, 6 * cells * sizeof(float)), "alloc ref psi H");
  check(cudaMalloc(&ra, a.size() * sizeof(float)), "alloc ref a");
  check(cudaMalloc(&rb, b.size() * sizeof(float)), "alloc ref b");
  check(cudaMalloc(&rm, material.size()), "alloc ref material");
  std::vector<float> zero(6 * cells, 0.0f);
  check(cudaMemcpy(re, e.data(), e.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ref E");
  check(cudaMemcpy(rh, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ref H");
  check(cudaMemcpy(rpe, zero.data(), zero.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ref psi E");
  check(cudaMemcpy(rph, zero.data(), zero.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ref psi H");
  check(cudaMemcpy(ra, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ref a");
  check(cudaMemcpy(rb, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ref b");
  check(cudaMemcpy(rm, material.data(), material.size(), cudaMemcpyHostToDevice), "copy ref material");
  const float inv_eps[2] = {1.0f, 1.7f};
  check(cudaMemcpyToSymbol(c_inv_eps_values, inv_eps, sizeof(inv_eps)), "copy ref constants");

  Part parts[2];
  const int split = nz / 2;
  if (split < 1 || split >= nz) return 4;
  allocate_part(parts[0], 0, 0, split, e, h, material, a, b);
  allocate_part(parts[1], 1, split, nz - split, e, h, material, a, b);
  check(cudaSetDevice(0), "enable peer 0"); check(cudaDeviceEnablePeerAccess(1, 0), "peer 0");
  check(cudaSetDevice(1), "enable peer 1"); check(cudaDeviceEnablePeerAccess(0, 0), "peer 1");

  const int blocks = (cells + 127) / 128;
  double halo_ms = 0.0;
  const auto work_start = std::chrono::steady_clock::now();
  for (int step = 0; step < steps; ++step) {
    if (single_mode) {
      check(cudaSetDevice(0), "single reference E device");
      update_e_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<blocks,128>>>(
          rh,nullptr,rb,ra,nullptr,nullptr,nullptr,rm,nullptr,re,rpe,nullptr,-1,plane,step,nx,ny,nz,c,376.730313668f,true);
      check(cudaGetLastError(), "single reference E launch");
      check(cudaDeviceSynchronize(), "single reference E sync");
      update_h_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<blocks,128>>>(
          re,nullptr,rb,ra,nullptr,rh,nullptr,nullptr,rh,rph,nullptr,-1,plane,step,nx,ny,nz,c,376.730313668f);
      check(cudaGetLastError(), "single reference H launch");
      check(cudaDeviceSynchronize(), "single reference H sync");
      continue;
    }
    if (domain_only) {
      if (async_mode) {
        launch_both_async(parts[0], parts[1], true);
      } else {
        launch(parts[1], true); launch(parts[0], true);
      }
      auto domain_start = std::chrono::steady_clock::now();
      if (async_mode) {
        exchange_async(parts[0],parts[1],parts[0].e,parts[1].e,split,0);
        exchange_async(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1);
      } else {
        exchange(parts[0],parts[1],parts[0].e,parts[1].e,split,0);
        exchange(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1);
      }
      halo_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-domain_start).count();
      if (async_mode) {
        launch_both_async(parts[0], parts[1], false);
      } else {
        launch(parts[1], false); launch(parts[0], false);
      }
      domain_start = std::chrono::steady_clock::now();
      if (async_mode) {
        exchange_async(parts[0],parts[1],parts[0].h,parts[1].h,split,0);
        exchange_async(parts[1],parts[0],parts[1].h,parts[0].h,1,parts[0].local_nz-1);
      } else {
        exchange(parts[0],parts[1],parts[0].h,parts[1].h,split,0);
        exchange(parts[1],parts[0],parts[1].h,parts[0].h,1,parts[0].local_nz-1);
      }
      halo_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-domain_start).count();
      continue;
    }
    check(cudaSetDevice(0), "reference E device");
    update_e_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<blocks,128>>>(
        rh,nullptr,rb,ra,nullptr,nullptr,nullptr,rm,nullptr,re,rpe,nullptr,-1,plane,step,nx,ny,nz,c,376.730313668f,true);
    if (async_mode) {
      check(cudaDeviceSynchronize(), "sync reference E before async domains");
      launch_both_async(parts[0], parts[1], true);
    } else {
      launch(parts[1], true); launch(parts[0], true);
    }
    auto start = std::chrono::steady_clock::now();
    if (async_mode) {
      exchange_async(parts[0],parts[1],parts[0].e,parts[1].e,split,0);
      exchange_async(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1);
    } else {
      exchange(parts[0],parts[1],parts[0].e,parts[1].e,split,0);
      exchange(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1);
    }
    halo_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    check(cudaSetDevice(0), "reference H device");
    update_h_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<blocks,128>>>(
        re,nullptr,rb,ra,nullptr,rh,nullptr,nullptr,rh,rph,nullptr,-1,plane,step,nx,ny,nz,c,376.730313668f);
    if (async_mode) {
      check(cudaDeviceSynchronize(), "sync reference H before async domains");
      launch_both_async(parts[0], parts[1], false);
    } else {
      launch(parts[1], false); launch(parts[0], false);
    }
    start = std::chrono::steady_clock::now();
    if (async_mode) {
      exchange_async(parts[0],parts[1],parts[0].h,parts[1].h,split,0);
      exchange_async(parts[1],parts[0],parts[1].h,parts[0].h,1,parts[0].local_nz-1);
    } else {
      exchange(parts[0],parts[1],parts[0].h,parts[1].h,split,0);
      exchange(parts[1],parts[0],parts[1].h,parts[0].h,1,parts[0].local_nz-1);
    }
    halo_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  }
  check(cudaSetDevice(parts[0].device), "sync final domain 0");
  check(cudaStreamSynchronize(parts[0].stream), "sync final domain stream 0");
  check(cudaSetDevice(parts[1].device), "sync final domain 1");
  check(cudaStreamSynchronize(parts[1].stream), "sync final domain stream 1");
  const double work_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - work_start).count();
  std::vector<float> ref_e(e.size()), ref_h(h.size()), got_e(e.size()), got_h(h.size());
  check(cudaSetDevice(0), "read ref");
  check(cudaMemcpy(ref_e.data(), re, ref_e.size()*sizeof(float), cudaMemcpyDeviceToHost), "read ref E");
  check(cudaMemcpy(ref_h.data(), rh, ref_h.size()*sizeof(float), cudaMemcpyDeviceToHost), "read ref H");
  if (single_mode) {
    std::printf("single_mode_completed=true steps=%d work_host_ms=%.3f\n", steps, work_ms);
    check(cudaSetDevice(parts[0].device), "destroy single domain 0");
    check(cudaEventDestroy(parts[0].ready), "destroy single event 0");
    check(cudaStreamDestroy(parts[0].stream), "destroy single stream 0");
    check(cudaSetDevice(parts[1].device), "destroy single domain 1");
    check(cudaEventDestroy(parts[1].ready), "destroy single event 1");
    check(cudaStreamDestroy(parts[1].stream), "destroy single stream 1");
    return 0;
  }
  if (domain_only) {
    std::printf("domain_only_completed=true steps=%d mode=%s work_host_ms=%.3f halo_host_ms=%.3f\n",
                steps, mode, work_ms, halo_ms);
    check(cudaSetDevice(parts[0].device), "destroy domain-only 0");
    check(cudaEventDestroy(parts[0].ready), "destroy domain-only event 0");
    check(cudaStreamDestroy(parts[0].stream), "destroy domain-only stream 0");
    check(cudaSetDevice(parts[1].device), "destroy domain-only 1");
    check(cudaEventDestroy(parts[1].ready), "destroy domain-only event 1");
    check(cudaStreamDestroy(parts[1].stream), "destroy domain-only stream 1");
    return 0;
  }
  gather(parts[0], parts[0].e, got_e); gather(parts[1], parts[1].e, got_e);
  gather(parts[0], parts[0].h, got_h); gather(parts[1], parts[1].h, got_h);
  const bool e_equal = std::memcmp(ref_e.data(), got_e.data(), ref_e.size()*sizeof(float)) == 0;
  const bool h_equal = std::memcmp(ref_h.data(), got_h.data(), ref_h.size()*sizeof(float)) == 0;
  std::printf("plane_major_state_bitwise=%s E=%s H=%s mode=%s halo_host_ms=%.3f\n",
              e_equal && h_equal ? "passed" : "failed", e_equal ? "passed" : "failed",
              h_equal ? "passed" : "failed", single_mode ? "single" : (async_mode ? "async" : "sync"), halo_ms);
  check(cudaSetDevice(parts[0].device), "destroy domain 0");
  check(cudaEventDestroy(parts[0].ready), "destroy event 0");
  check(cudaStreamDestroy(parts[0].stream), "destroy stream 0");
  check(cudaSetDevice(parts[1].device), "destroy domain 1");
  check(cudaEventDestroy(parts[1].ready), "destroy event 1");
  check(cudaStreamDestroy(parts[1].stream), "destroy stream 1");
  return e_equal && h_equal ? 0 : 1;
}
