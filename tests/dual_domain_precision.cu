#include "domain_decomp.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <random>
#include <thread>
#include <vector>

namespace {
constexpr int nx = 8, ny = 8, nz = 16, default_steps = 4;
constexpr int plane = nx * ny;
constexpr int cells = plane * nz;
constexpr float c = 0.99f / 1.7320508075688772f;
constexpr float eta0 = 376.730313668f;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

struct Part {
  int device = -1, owned = 0, offset = 0, local_nz = 0;
  float *e = nullptr, *h = nullptr, *pe = nullptr, *ph = nullptr;
  float *e_pack = nullptr, *h_pack = nullptr;
  float *a = nullptr, *b = nullptr;
  unsigned char* material = nullptr;
};

std::vector<float> local_field(const std::vector<float>& full, int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(3 * plane * local_nz);
  for (int component = 0; component < 3; ++component)
    for (int p = 0; p < plane; ++p)
      for (int lk = 0; lk < local_nz; ++lk) {
        int gk = offset + lk - 1;
        out[(component * plane + p) * local_nz + lk] =
            (gk >= 0 && gk < nz) ? full[(component * plane + p) * nz + gk] : 0.0f;
      }
  return out;
}

std::vector<float> local_psi(int owned, int offset) {
  (void)offset;
  return std::vector<float>(6 * plane * (owned + 2), 0.0f);
}

std::vector<float> local_profile(const std::vector<float>& full, int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(6 * local_nz);
  for (int component = 0; component < 6; ++component)
    for (int lk = 0; lk < local_nz; ++lk) {
      int gk = std::clamp(offset + lk - 1, 0, nz - 1);
      out[component * local_nz + lk] = full[component * nz + gk];
    }
  return out;
}

std::vector<unsigned char> local_material(const std::vector<unsigned char>& full,
                                          int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<unsigned char> out(plane * local_nz);
  for (int p = 0; p < plane; ++p)
    for (int lk = 0; lk < local_nz; ++lk) {
      int gk = std::clamp(offset + lk - 1, 0, nz - 1);
      out[p * local_nz + lk] = full[p * nz + gk];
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
  const auto e = local_field(full_e, offset, owned);
  const auto h = local_field(full_h, offset, owned);
  const auto pe = local_psi(owned, offset), ph = local_psi(owned, offset);
  const auto a = local_profile(profile_a, offset, owned);
  const auto b = local_profile(profile_b, offset, owned);
  const auto material = local_material(full_material, offset, owned);
  const size_t field_bytes = e.size() * sizeof(float);
  const size_t psi_bytes = pe.size() * sizeof(float);
  check(cudaMalloc(&part.e, field_bytes), "alloc local E");
  check(cudaMalloc(&part.h, field_bytes), "alloc local H");
  check(cudaMalloc(&part.pe, psi_bytes), "alloc local psi E");
  check(cudaMalloc(&part.ph, psi_bytes), "alloc local psi H");
  check(cudaMalloc(&part.e_pack, 3 * plane * sizeof(float)), "alloc E halo pack");
  check(cudaMalloc(&part.h_pack, 3 * plane * sizeof(float)), "alloc H halo pack");
  check(cudaMalloc(&part.a, a.size() * sizeof(float)), "alloc local a");
  check(cudaMalloc(&part.b, b.size() * sizeof(float)), "alloc local b");
  check(cudaMalloc(&part.material, material.size()), "alloc local material");
  check(cudaMemcpy(part.e, e.data(), field_bytes, cudaMemcpyHostToDevice), "copy local E");
  check(cudaMemcpy(part.h, h.data(), field_bytes, cudaMemcpyHostToDevice), "copy local H");
  check(cudaMemcpy(part.pe, pe.data(), psi_bytes, cudaMemcpyHostToDevice), "copy local psi E");
  check(cudaMemcpy(part.ph, ph.data(), psi_bytes, cudaMemcpyHostToDevice), "copy local psi H");
  check(cudaMemcpy(part.a, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice), "copy local a");
  check(cudaMemcpy(part.b, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice), "copy local b");
  check(cudaMemcpy(part.material, material.data(), material.size(), cudaMemcpyHostToDevice), "copy local material");
  const int values[2] = {1, 2};
  const float inv_eps[2] = {1.0f, 1.7f};
  check(cudaMemcpyToSymbol(c_inv_eps_values, inv_eps, sizeof(inv_eps)), "copy material constants");
  (void)values;
}

void exchange_plane(const Part& from, const Part& to, float* from_field, float* to_field,
                    float* from_pack, float* to_pack, int from_k, int to_k) {
  check(cudaSetDevice(from.device), "set source halo device");
  const int blocks = (3 * plane + 127) / 128;
  domain_decomp::pack_z_plane<<<blocks, 128>>>(from_field, from_pack, plane, from.local_nz, from_k);
  check(cudaGetLastError(), "pack field halo");
  check(cudaDeviceSynchronize(), "sync pack field halo");
  check(cudaMemcpyPeer(to_pack, to.device, from_pack, from.device,
                       static_cast<size_t>(3 * plane) * sizeof(float)),
        "copy packed field halo");
  check(cudaSetDevice(to.device), "set destination halo device");
  domain_decomp::unpack_z_plane<<<blocks, 128>>>(to_pack, to_field, plane, to.local_nz, to_k);
  check(cudaGetLastError(), "unpack field halo");
  check(cudaDeviceSynchronize(), "sync unpack field halo");
}

void launch_domain(Part& p, bool electric) {
  check(cudaSetDevice(p.device), "set launch device");
  const int n = plane * p.local_nz;
  const int blocks = (n + 127) / 128;
  if (electric)
    domain_decomp::update_sparse_z_profile<true><<<blocks,128>>>(
        p.h, p.pe, p.a, p.b, p.e, p.h, p.material, p.e, p.pe, nullptr, -1, 0,
        nx, ny, p.local_nz, c, eta0);
  else
    domain_decomp::update_sparse_z_profile<false><<<blocks,128>>>(
        p.e, p.ph, p.a, p.b, p.e, p.h, p.material, p.h, p.ph, nullptr, -1, 0,
        nx, ny, p.local_nz, c, eta0);
  check(cudaGetLastError(), "launch domain kernel");
  check(cudaDeviceSynchronize(), "sync domain kernel");
}

void launch_domain_no_sync(Part& p, bool electric) {
  check(cudaSetDevice(p.device), "set launch device");
  const int n = plane * p.local_nz;
  const int blocks = (n + 127) / 128;
  if (electric)
    domain_decomp::update_sparse_z_profile<true><<<blocks,128>>>(
        p.h, p.pe, p.a, p.b, p.e, p.h, p.material, p.e, p.pe, nullptr, -1, 0,
        nx, ny, p.local_nz, c, eta0);
  else
    domain_decomp::update_sparse_z_profile<false><<<blocks,128>>>(
        p.e, p.ph, p.a, p.b, p.e, p.h, p.material, p.h, p.ph, nullptr, -1, 0,
        nx, ny, p.local_nz, c, eta0);
  check(cudaGetLastError(), "launch concurrent domain kernel");
}

void launch_domain_both(Part& first, Part& second, bool electric) {
  std::thread first_thread([&] { launch_domain_no_sync(first, electric); });
  std::thread second_thread([&] { launch_domain_no_sync(second, electric); });
  first_thread.join();
  second_thread.join();
  check(cudaSetDevice(first.device), "sync first concurrent domain");
  check(cudaDeviceSynchronize(), "sync first concurrent domain kernel");
  check(cudaSetDevice(second.device), "sync second concurrent domain");
  check(cudaDeviceSynchronize(), "sync second concurrent domain kernel");
}

}  // namespace

int main(int argc, char** argv) {
  const bool benchmark = argc > 1 && std::strcmp(argv[1], "benchmark") == 0;
  const int steps = benchmark ? 1000 : default_steps;
  int count = 0;
  check(cudaGetDeviceCount(&count), "get device count");
  if (count < 2) {
    std::fprintf(stderr, "dual_domain_precision requires two CUDA devices\n");
    return 3;
  }
  std::mt19937 rng(1337);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> e(3 * cells), h(3 * cells);
  for (float& value : e) value = dist(rng);
  for (float& value : h) value = dist(rng);
  std::vector<unsigned char> material(cells);
  for (int p = 0; p < plane; ++p)
    for (int k = 0; k < nz; ++k)
      material[p * nz + k] = static_cast<unsigned char>(((p + k) % 5) == 0);
  std::vector<float> a(6 * nz, 0.0f), b(6 * nz, 1.0f);
  for (int k = 0; k < nz; ++k) {
    if (k < 2 || k >= nz - 2) {
      a[2 * nz + k] = 0.05f; a[5 * nz + k] = 0.07f;
      b[2 * nz + k] = 0.9f; b[5 * nz + k] = 0.88f;
    }
  }

  // Full-domain reference on device 0.
  check(cudaSetDevice(0), "set reference device");
  float *re=nullptr,*rh=nullptr,*rpe=nullptr,*rph=nullptr,*ra=nullptr,*rb=nullptr;
  unsigned char* rm=nullptr;
  check(cudaMalloc(&re,e.size()*sizeof(float)), "alloc reference E");
  check(cudaMalloc(&rh,h.size()*sizeof(float)), "alloc reference H");
  check(cudaMalloc(&rpe,6*cells*sizeof(float)), "alloc reference psi E");
  check(cudaMalloc(&rph,6*cells*sizeof(float)), "alloc reference psi H");
  check(cudaMalloc(&ra,a.size()*sizeof(float)), "alloc reference a");
  check(cudaMalloc(&rb,b.size()*sizeof(float)), "alloc reference b");
  check(cudaMalloc(&rm,material.size()), "alloc reference material");
  check(cudaMemcpy(re,e.data(),e.size()*sizeof(float),cudaMemcpyHostToDevice), "copy reference E");
  check(cudaMemcpy(rh,h.data(),h.size()*sizeof(float),cudaMemcpyHostToDevice), "copy reference H");
  std::vector<float> zero_psi(6*cells,0.0f);
  check(cudaMemcpy(rpe,zero_psi.data(),zero_psi.size()*sizeof(float),cudaMemcpyHostToDevice), "copy reference psi E");
  check(cudaMemcpy(rph,zero_psi.data(),zero_psi.size()*sizeof(float),cudaMemcpyHostToDevice), "copy reference psi H");
  check(cudaMemcpy(ra,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice), "copy reference a");
  check(cudaMemcpy(rb,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice), "copy reference b");
  check(cudaMemcpy(rm,material.data(),material.size(),cudaMemcpyHostToDevice), "copy reference material");
  const float inv_eps[2] = {1.0f,1.7f};
  check(cudaMemcpyToSymbol(c_inv_eps_values, inv_eps, sizeof(inv_eps)), "copy reference constants");

  Part parts[2];
  allocate_part(parts[0],0,0,8,e,h,material,a,b);
  allocate_part(parts[1],1,8,8,e,h,material,a,b);
  check(cudaSetDevice(0), "enable peer 0");
  cudaDeviceEnablePeerAccess(1,0);
  check(cudaSetDevice(1), "enable peer 1");
  cudaDeviceEnablePeerAccess(0,0);

  const int full_blocks = (cells + 127) / 128;
  double halo_ms = 0.0;
  double domain_compute_ms = 0.0;
  double single_gpu_ms = 0.0;
  if (benchmark) {
    check(cudaSetDevice(0), "benchmark single GPU device");
    const auto single_start = std::chrono::steady_clock::now();
    for (int step = 0; step < steps; ++step) {
      update_e_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<full_blocks,128,0>>>(
          rh,nullptr,rb,ra,nullptr,nullptr,nullptr,rm,nullptr,re,rpe,nullptr,-1,plane,step,nx,ny,nz,c,eta0,true);
      check(cudaGetLastError(), "benchmark single E launch");
      update_h_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<full_blocks,128,0>>>(
          re,nullptr,rb,ra,nullptr,rh,nullptr,nullptr,rh,rph,nullptr,-1,plane,step,nx,ny,nz,c,eta0);
      check(cudaGetLastError(), "benchmark single H launch");
    }
    check(cudaDeviceSynchronize(), "benchmark single GPU sync");
    single_gpu_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - single_start).count();
  }
  for (int step = 0; step < steps; ++step) {
    if (!benchmark) {
      check(cudaSetDevice(0), "reference device E");
      update_e_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<full_blocks,128,0>>>(
          rh,nullptr,rb,ra,nullptr,nullptr,nullptr,rm,nullptr,re,rpe,nullptr,-1,plane,step,nx,ny,nz,c,eta0,true);
    }
    auto domain_start = std::chrono::steady_clock::now();
    if (benchmark) {
      launch_domain_both(parts[0], parts[1], true);
    } else {
      check(cudaSetDevice(1), "domain E device 1"); launch_domain(parts[1], true);
      check(cudaSetDevice(0), "domain E device 0"); launch_domain(parts[0], true);
    }
    domain_compute_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - domain_start).count();
    auto halo_start = std::chrono::steady_clock::now();
    exchange_plane(parts[0],parts[1],parts[0].e,parts[1].e,parts[0].e_pack,parts[1].e_pack,8,0);
    exchange_plane(parts[1],parts[0],parts[1].e,parts[0].e,parts[1].e_pack,parts[0].e_pack,1,parts[0].local_nz-1);
    halo_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - halo_start).count();
    check(cudaSetDevice(0), "reference sync E"); check(cudaDeviceSynchronize(), "reference E sync");
    if (!benchmark) {
      check(cudaSetDevice(0), "reference device H");
      update_h_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<full_blocks,128,0>>>(
          re,nullptr,rb,ra,nullptr,rh,nullptr,nullptr,rh,rph,nullptr,-1,plane,step,nx,ny,nz,c,eta0);
    }
    domain_start = std::chrono::steady_clock::now();
    if (benchmark) {
      launch_domain_both(parts[0], parts[1], false);
    } else {
      check(cudaSetDevice(1), "domain H device 1"); launch_domain(parts[1], false);
      check(cudaSetDevice(0), "domain H device 0"); launch_domain(parts[0], false);
    }
    domain_compute_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - domain_start).count();
    halo_start = std::chrono::steady_clock::now();
    exchange_plane(parts[0],parts[1],parts[0].h,parts[1].h,parts[0].h_pack,parts[1].h_pack,8,0);
    exchange_plane(parts[1],parts[0],parts[1].h,parts[0].h,parts[1].h_pack,parts[0].h_pack,1,parts[0].local_nz-1);
    halo_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - halo_start).count();
    check(cudaSetDevice(0), "reference sync H"); check(cudaDeviceSynchronize(), "reference H sync");
  }

  if (benchmark) {
    const double dual_total_ms = domain_compute_ms + halo_ms;
    std::printf("dual_domain_benchmark_steps=%d single_gpu_host_ms=%.3f "
                "dual_compute_host_ms=%.3f halo_host_ms=%.3f dual_total_host_ms=%.3f "
                "speedup=%.3f\n", steps, single_gpu_ms, domain_compute_ms, halo_ms,
                dual_total_ms, single_gpu_ms / dual_total_ms);
    return 0;
  }

  std::vector<float> ref_e(e.size()), ref_h(h.size()), got_e(e.size()), got_h(h.size());
  check(cudaSetDevice(0), "copy reference output");
  check(cudaMemcpy(ref_e.data(),re,ref_e.size()*sizeof(float),cudaMemcpyDeviceToHost), "read reference E");
  check(cudaMemcpy(ref_h.data(),rh,ref_h.size()*sizeof(float),cudaMemcpyDeviceToHost), "read reference H");
  auto gather = [&](const Part& p, std::vector<float>& out) {
    check(cudaSetDevice(p.device), "set gather device");
    std::vector<float> local(3*plane*p.local_nz);
    check(cudaMemcpy(local.data(),p.e,local.size()*sizeof(float),cudaMemcpyDeviceToHost), "read domain E");
    for (int comp=0; comp<3; ++comp) for (int pp=0; pp<plane; ++pp)
      for (int lk=1; lk<=p.owned; ++lk) {
        int gk=p.offset+lk-1;
        out[(comp*plane+pp)*nz+gk]=local[(comp*plane+pp)*p.local_nz+lk];
      }
  };
  gather(parts[0],got_e); gather(parts[1],got_e);
  auto gather_h = [&](const Part& p, std::vector<float>& out) {
    check(cudaSetDevice(p.device), "set gather H device");
    std::vector<float> local(3*plane*p.local_nz);
    check(cudaMemcpy(local.data(),p.h,local.size()*sizeof(float),cudaMemcpyDeviceToHost), "read domain H");
    for (int comp=0; comp<3; ++comp) for (int pp=0; pp<plane; ++pp)
      for (int lk=1; lk<=p.owned; ++lk) {
        int gk=p.offset+lk-1;
        out[(comp*plane+pp)*nz+gk]=local[(comp*plane+pp)*p.local_nz+lk];
      }
  };
  gather_h(parts[0],got_h); gather_h(parts[1],got_h);
  const bool e_equal = std::memcmp(ref_e.data(),got_e.data(),ref_e.size()*sizeof(float))==0;
  const bool h_equal = std::memcmp(ref_h.data(),got_h.data(),ref_h.size()*sizeof(float))==0;
  std::printf("dual_domain_state_bitwise=%s E=%s H=%s\n", e_equal&&h_equal?"passed":"failed",
              e_equal?"passed":"failed", h_equal?"passed":"failed");
  std::printf("halo_exchange_host_ms=%.3f steps=%d\n", halo_ms, steps);
  return e_equal && h_equal ? 0 : 1;
}
