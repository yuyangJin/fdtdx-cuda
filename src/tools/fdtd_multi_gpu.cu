#include "domain_decomp.cuh"
#include "fdtdx_cuda/case_io.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
constexpr float kC = 0.99f / 1.7320508075688772f;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

struct Part {
  int device = -1, offset = 0, owned = 0, local_nz = 0, plane = 0;
  int core_offset = 0, core_owned = 0, halo = 0;
  int sparse_interior_begin = 0, sparse_interior_end = 0;
  float *e = nullptr, *h = nullptr, *pe = nullptr, *ph = nullptr;
  float *a = nullptr, *b = nullptr, *src_e = nullptr, *src_h = nullptr;
  unsigned char* material = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t ready = nullptr;
  double slice_ms = 0.0, device_alloc_ms = 0.0, state_h2d_ms = 0.0;
  double coeff_h2d_ms = 0.0, source_h2d_ms = 0.0;
};

std::vector<float> local_field(const float* full, int plane, int nz,
                               int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(3 * plane * local_nz, 0.0f);
  for (int lk = 0; lk < local_nz; ++lk)
    for (int p = 0; p < plane; ++p)
      for (int comp = 0; comp < 3; ++comp) {
        const int gk = offset + lk - 1;
        if (gk >= 0 && gk < nz)
          out[3 * (lk * plane + p) + comp] = full[(comp * plane + p) * nz + gk];
      }
  return out;
}

std::vector<float> local_psi(const float* full, int plane, int nz,
                             int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(6 * plane * local_nz, 0.0f);
  for (int lk = 0; lk < local_nz; ++lk)
    for (int p = 0; p < plane; ++p)
      for (int comp = 0; comp < 6; ++comp) {
        const int gk = offset + lk - 1;
        if (gk >= 0 && gk < nz)
          out[6 * (lk * plane + p) + comp] = full[(comp * plane + p) * nz + gk];
      }
  return out;
}

std::vector<float> local_profile(const float* full, int plane, int nz,
                                 int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(6 * local_nz);
  for (int comp = 0; comp < 6; ++comp)
    for (int lk = 0; lk < local_nz; ++lk) {
      const int gk = offset + lk - 1;
      const int ck = gk < 0 ? 0 : (gk >= nz ? nz - 1 : gk);
      out[comp * local_nz + lk] = full[comp * plane * nz + ck];
    }
  return out;
}

std::vector<unsigned char> local_material(const std::vector<unsigned char>& full,
                                          int plane, int nz, int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<unsigned char> out(plane * local_nz);
  for (int lk = 0; lk < local_nz; ++lk)
    for (int p = 0; p < plane; ++p) {
      const int gk = offset + lk - 1;
      const int ck = gk < 0 ? 0 : (gk >= nz ? nz - 1 : gk);
      out[lk * plane + p] = full[p * nz + ck];
    }
  return out;
}

void allocate_part(Part& part, int device, int offset, int owned,
                   int core_offset, int core_owned, int halo,
                   const fdtdx_cuda::MappedDomainCaseData& state,
                   const std::vector<unsigned char>& material,
                   const std::vector<float>& materials,
                   const float* source_e, const float* source_h,
                   int source_bytes, int source_z,
                   bool zero_e, bool zero_h, bool zero_pe, bool zero_ph) {
  const int nx = state.shape.nx, ny = state.shape.ny, nz = state.shape.nz;
  const int plane = nx * ny;
  part.device = device; part.offset = offset; part.owned = owned;
  part.core_offset = core_offset; part.core_owned = core_owned; part.halo = halo;
  const int local_nz = owned + 2;
  part.local_nz = local_nz; part.plane = plane;
  const size_t field_count = static_cast<size_t>(3) * plane * local_nz;
  const size_t psi_count = static_cast<size_t>(6) * plane * local_nz;
  const auto slice_start = std::chrono::steady_clock::now();
  // Only positive-zero input arrays use memset. Any nonzero or negative-zero
  // input keeps the original host slicing and H2D copy path.
  const auto e = zero_e ? std::vector<float>() : local_field(state.E, plane, nz, offset, owned);
  const auto h = zero_h ? std::vector<float>() : local_field(state.H, plane, nz, offset, owned);
  const auto pe = zero_pe ? std::vector<float>() : local_psi(state.psi_E, plane, nz, offset, owned);
  const auto ph = zero_ph ? std::vector<float>() : local_psi(state.psi_H, plane, nz, offset, owned);
  const auto a = local_profile(state.a, plane, nz, offset, owned);
  const auto b = local_profile(state.b, plane, nz, offset, owned);
  // Find the longest local z interval where both active CPML recurrences are
  // provably inactive. The sparse path already establishes zero initial psi
  // and exact a=0,b=1 for the x/y components. In this interval the z psi
  // values remain zero too, so the kernel can omit the profile and psi loads.
  const size_t full_n = static_cast<size_t>(plane) * nz;
  int best_begin = 0, best_end = 0, current_begin = -1;
  for (int local_k = 0; local_k < owned; ++local_k) {
    const int global_k = offset + local_k;
    const size_t q = static_cast<size_t>(global_k);
    std::uint32_t a_e_bits = 0, b_e_bits = 0, a_h_bits = 0, b_h_bits = 0;
    std::memcpy(&a_e_bits, &state.a[2 * full_n + q], sizeof(a_e_bits));
    std::memcpy(&b_e_bits, &state.b[2 * full_n + q], sizeof(b_e_bits));
    std::memcpy(&a_h_bits, &state.a[5 * full_n + q], sizeof(a_h_bits));
    std::memcpy(&b_h_bits, &state.b[5 * full_n + q], sizeof(b_h_bits));
    const bool inactive = a_e_bits == 0u && b_e_bits == 0x3f800000u &&
                          a_h_bits == 0u && b_h_bits == 0x3f800000u;
    if (inactive) {
      if (current_begin < 0) current_begin = local_k;
    } else if (current_begin >= 0) {
      if (local_k - current_begin > best_end - best_begin) {
        best_begin = current_begin; best_end = local_k;
      }
      current_begin = -1;
    }
  }
  if (current_begin >= 0 && owned - current_begin > best_end - best_begin) {
    best_begin = current_begin; best_end = owned;
  }
  part.sparse_interior_begin = best_begin;
  part.sparse_interior_end = best_end;
  const auto ids = local_material(material, plane, nz, offset, owned);
  part.slice_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - slice_start).count();
  const auto alloc_start = std::chrono::steady_clock::now();
  check(cudaSetDevice(device), "set part device");
  check(cudaStreamCreateWithFlags(&part.stream, cudaStreamNonBlocking), "create stream");
  check(cudaEventCreateWithFlags(&part.ready, cudaEventDisableTiming), "create event");
  float table[256] = {};
  for (size_t i = 0; i < materials.size(); ++i) table[i] = materials[i];
  check(cudaMemcpyToSymbol(c_inv_eps_values, table, sizeof(table)), "copy material table");
  check(cudaMalloc(&part.e, field_count*sizeof(float)), "alloc E");
  check(cudaMalloc(&part.h, field_count*sizeof(float)), "alloc H");
  check(cudaMalloc(&part.pe, psi_count*sizeof(float)), "alloc psi E");
  check(cudaMalloc(&part.ph, psi_count*sizeof(float)), "alloc psi H");
  check(cudaMalloc(&part.a, a.size()*sizeof(float)), "alloc a");
  check(cudaMalloc(&part.b, b.size()*sizeof(float)), "alloc b");
  check(cudaMalloc(&part.material, ids.size()), "alloc material");
  part.device_alloc_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - alloc_start).count();
  const auto state_copy_start = std::chrono::steady_clock::now();
  if (zero_e) check(cudaMemset(part.e, 0, field_count*sizeof(float)), "zero E");
  else check(cudaMemcpy(part.e,e.data(),e.size()*sizeof(float),cudaMemcpyHostToDevice), "copy E");
  if (zero_h) check(cudaMemset(part.h, 0, field_count*sizeof(float)), "zero H");
  else check(cudaMemcpy(part.h,h.data(),h.size()*sizeof(float),cudaMemcpyHostToDevice), "copy H");
  if (zero_pe) check(cudaMemset(part.pe, 0, psi_count*sizeof(float)), "zero psi E");
  else check(cudaMemcpy(part.pe,pe.data(),pe.size()*sizeof(float),cudaMemcpyHostToDevice), "copy psi E");
  if (zero_ph) check(cudaMemset(part.ph, 0, psi_count*sizeof(float)), "zero psi H");
  else check(cudaMemcpy(part.ph,ph.data(),ph.size()*sizeof(float),cudaMemcpyHostToDevice), "copy psi H");
  part.state_h2d_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - state_copy_start).count();
  const auto coeff_copy_start = std::chrono::steady_clock::now();
  check(cudaMemcpy(part.a,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice), "copy a");
  check(cudaMemcpy(part.b,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice), "copy b");
  check(cudaMemcpy(part.material,ids.data(),ids.size(),cudaMemcpyHostToDevice), "copy material");
  part.coeff_h2d_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - coeff_copy_start).count();
  const bool source_is_local = source_bytes > 0 &&
      source_z >= offset && source_z < offset + owned;
  if (source_is_local) {
    const auto source_copy_start = std::chrono::steady_clock::now();
    check(cudaMalloc(&part.src_e,source_bytes), "alloc source E");
    check(cudaMalloc(&part.src_h,source_bytes), "alloc source H");
    check(cudaMemcpy(part.src_e,source_e,source_bytes,cudaMemcpyHostToDevice), "copy source E");
    check(cudaMemcpy(part.src_h,source_h,source_bytes,cudaMemcpyHostToDevice), "copy source H");
    part.source_h2d_ms = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now() - source_copy_start).count();
  }
}

void launch(Part& p, bool electric, bool sparse_psi, int source_z, int source_step,
            int nx, int ny, int nz, int source_plane) {
  check(cudaSetDevice(p.device), "set launch device");
  const int blocks = (p.plane * p.owned + 127) / 128;
  if (electric) {
    if (sparse_psi)
      domain_decomp::update_global_q_interleaved_z_profile<true, true, true><<<blocks,128,0,p.stream>>>(
          p.h,p.pe,p.a,p.b,p.e,p.material,p.e,p.pe,p.src_e,source_z,source_step,
          source_plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC,
          p.sparse_interior_begin,p.sparse_interior_end);
    else
      domain_decomp::update_global_q_interleaved_z_profile<true, false><<<blocks,128,0,p.stream>>>(
          p.h,p.pe,p.a,p.b,p.e,p.material,p.e,p.pe,p.src_e,source_z,source_step,
          source_plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC);
  } else {
    if (sparse_psi)
      domain_decomp::update_global_q_interleaved_z_profile<false, true, true><<<blocks,128,0,p.stream>>>(
          p.e,p.ph,p.a,p.b,p.h,p.material,p.h,p.ph,p.src_h,source_z,source_step,
          source_plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC,
          p.sparse_interior_begin,p.sparse_interior_end);
    else
      domain_decomp::update_global_q_interleaved_z_profile<false, false><<<blocks,128,0,p.stream>>>(
          p.e,p.ph,p.a,p.b,p.h,p.material,p.h,p.ph,p.src_h,source_z,source_step,
          source_plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC);
  }
  check(cudaGetLastError(), "launch field kernel");
  check(cudaEventRecord(p.ready,p.stream), "record field event");
}

void launch_both(Part& a, Part& b, bool electric, bool sparse_psi, int source_z, int source_step,
                 int nx, int ny, int nz, int source_plane) {
  // Kernel launches are asynchronous on each device stream. Enqueueing the
  // two devices sequentially avoids creating two host threads for every half
  // step while both GPUs still execute concurrently.
  launch(a,electric,sparse_psi,source_z,source_step,nx,ny,nz,source_plane);
  launch(b,electric,sparse_psi,source_z,source_step,nx,ny,nz,source_plane);
}

void exchange_async(Part& from, Part& to, float* from_field, float* to_field,
                    int from_k, int to_k, int components = 3, int count = 1) {
  check(cudaSetDevice(to.device), "set halo destination");
  check(cudaStreamWaitEvent(to.stream,from.ready,0), "wait field event");
  const size_t offset_from = static_cast<size_t>(components * from_k * from.plane);
  const size_t offset_to = static_cast<size_t>(components * to_k * to.plane);
  check(cudaMemcpyPeerAsync(to_field+offset_to,to.device,from_field+offset_from,
                            from.device,static_cast<size_t>(components*count*from.plane)*sizeof(float),to.stream),
        "copy halo");
}

void synchronize(Part& a, Part& b) {
  check(cudaSetDevice(a.device), "sync GPU0"); check(cudaStreamSynchronize(a.stream), "sync stream 0");
  check(cudaSetDevice(b.device), "sync GPU1"); check(cudaStreamSynchronize(b.stream), "sync stream 1");
}

void destroy(Part& p) {
  check(cudaSetDevice(p.device), "set destroy device");
  cudaFree(p.e); cudaFree(p.h); cudaFree(p.pe); cudaFree(p.ph);
  cudaFree(p.a); cudaFree(p.b); cudaFree(p.material); cudaFree(p.src_e); cudaFree(p.src_h);
  cudaEventDestroy(p.ready); cudaStreamDestroy(p.stream);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5) {
    std::fprintf(stderr, "usage: %s case.bin output_state.bin steps [source.bin]\n", argv[0]);
    return 1;
  }
  const std::string case_path=argv[1], output_path=argv[2];
  const auto program_start = std::chrono::steady_clock::now();
  const int steps=std::atoi(argv[3]);
  if (steps <= 0) return 1;
  const std::string source_path=argc==5?argv[4]:std::string();
  fdtdx_cuda::MappedDomainCaseData state; std::string error;
  const auto case_read_start = std::chrono::steady_clock::now();
  if (!fdtdx_cuda::map_domain_case_file(case_path,state,&error)) { std::fprintf(stderr,"read case failed: %s\n",error.c_str()); return 1; }
  const double case_read_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - case_read_start).count();
  fdtdx_cuda::MappedSourceData source;
  const bool has_source=!source_path.empty();
  double source_read_ms = 0.0;
  if (has_source) {
    const auto source_read_start = std::chrono::steady_clock::now();
    if (!fdtdx_cuda::map_source_file_prefix(source_path,steps,source,&error) ||
        source.shape.nx!=state.shape.nx || source.shape.ny!=state.shape.ny ||
        source.shape.nz!=state.shape.nz || steps>source.steps) {
      std::fprintf(stderr,"read source failed: %s\n",error.c_str()); return 1;
    }
    source_read_ms = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now() - source_read_start).count();
  }
  const int nx=state.shape.nx,ny=state.shape.ny,nz=state.shape.nz,plane=nx*ny,n=plane*nz;
  const auto material_start = std::chrono::steady_clock::now();
  std::unordered_map<unsigned,int> material_map;
  std::vector<unsigned> material_bits;
  std::vector<float> materials;
  std::vector<unsigned char> material(n);
  for(int q=0;q<n;++q){
    unsigned bits; std::memcpy(&bits,&state.inv_eps[q],sizeof(bits));
    int id = -1;
    if (material_bits.size() < 8) {
      for (size_t candidate = 0; candidate < material_bits.size(); ++candidate) {
        if (material_bits[candidate] == bits) {
          id = static_cast<int>(candidate);
          break;
        }
      }
    } else {
      const auto it = material_map.find(bits);
      if (it != material_map.end()) id = it->second;
    }
    if (id < 0) {
      id = static_cast<int>(materials.size());
      if (id >= 256) return 1;
      material_bits.push_back(bits);
      materials.push_back(state.inv_eps[q]);
      if (material_bits.size() == 8) {
        for (size_t candidate = 0; candidate < material_bits.size(); ++candidate)
          material_map.emplace(material_bits[candidate], static_cast<int>(candidate));
      } else if (material_bits.size() > 8) {
        material_map.emplace(bits, id);
      }
    }
    material[q] = static_cast<unsigned char>(id);
    if(state.inv_eps[n+q]!=state.inv_eps[q] || state.inv_eps[2*n+q]!=state.inv_eps[q]){std::fprintf(stderr,"case is not isotropic\n");return 1;}
  }
  const double material_map_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - material_start).count();
  const auto profile_check_start = std::chrono::steady_clock::now();
  for (int comp = 0; comp < 6; ++comp) {
    const float* a_profile = state.a + comp * n;
    const float* b_profile = state.b + comp * n;
    for (int p = 1; p < plane; ++p) {
      const bool a_bytes_differ = std::memcmp(a_profile + p * nz, a_profile,
                                               static_cast<size_t>(nz) * sizeof(float)) != 0;
      const bool b_bytes_differ = std::memcmp(b_profile + p * nz, b_profile,
                                               static_cast<size_t>(nz) * sizeof(float)) != 0;
      if (a_bytes_differ || b_bytes_differ) {
        // Preserve the old scalar comparison semantics for cases such as
        // positive/negative zero. The byte comparison is the common fast
        // path for ordinary finite profile data.
        for (int k = 0; k < nz; ++k) {
          if (a_profile[p * nz + k] != a_profile[k] ||
              b_profile[p * nz + k] != b_profile[k]) {
            std::fprintf(stderr,"profile is not z separable\n");
            return 1;
          }
        }
      }
    }
  }
  const double profile_check_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - profile_check_start).count();
  int device_count=0; check(cudaGetDeviceCount(&device_count),"get device count"); if(device_count<2){std::fprintf(stderr,"requires two GPUs\n");return 3;}
  const int source_z=has_source?source.source_z:-1;
  const int source_bytes=has_source?steps*3*plane*sizeof(float):0;
  const float* src_e=has_source?source.source_e:nullptr;
  const float* src_h=has_source?source.source_h:nullptr;
  // Temporal halo batching is the production default for the M-scale domain
  // path. Set FDTD_BATCH_DEPTH=1 to reproduce the original one-plane mode.
  int batch_depth = 16;
  if (const char* value = std::getenv("FDTD_BATCH_DEPTH")) {
    batch_depth = std::atoi(value);
    if (batch_depth < 1 || batch_depth > 128) batch_depth = 16;
  }
  const int split=nz/2;
  const int halo = batch_depth > 1 ? batch_depth + 1 : 0;
  if (halo > 0 && (split <= halo || nz - split <= halo)) {
    std::fprintf(stderr,"batch halo is too wide for z split, using depth=1\n");
    batch_depth = 1;
  }
  const int effective_halo = batch_depth > 1 ? batch_depth + 1 : 0;
  const auto positive_zero = [](float value) {
    return value == 0.0f && !std::signbit(value);
  };
  const auto zero_scan_start = std::chrono::steady_clock::now();
  bool zero_e = false, zero_h = false, zero_pe = false, zero_ph = false;
  std::thread zero_e_scan([&] {
    zero_e = state.E_file_hole || std::all_of(state.E, state.E + 3 * n, positive_zero);
  });
  std::thread zero_h_scan([&] {
    zero_h = state.H_file_hole || std::all_of(state.H, state.H + 3 * n, positive_zero);
  });
  std::thread zero_pe_scan([&] {
    zero_pe = state.psi_E_file_hole || std::all_of(state.psi_E, state.psi_E + 6 * n, positive_zero);
  });
  std::thread zero_ph_scan([&] {
    zero_ph = state.psi_H_file_hole || std::all_of(state.psi_H, state.psi_H + 6 * n, positive_zero);
  });
  zero_e_scan.join(); zero_h_scan.join(); zero_pe_scan.join(); zero_ph_scan.join();
  const double zero_scan_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - zero_scan_start).count();
  std::fprintf(stderr, "initial_zero_states=E:%s H:%s psi_E:%s psi_H:%s\n",
               zero_e ? "true" : "false", zero_h ? "true" : "false",
               zero_pe ? "true" : "false", zero_ph ? "true" : "false");
  // Select the sparse auxiliary-state kernel only after proving at runtime
  // that inactive x/y CPML components have a=0, b=1 and positive-zero state.
  // Cases with arbitrary nonzero auxiliary input keep the full path.
  const auto sparse_profile_components = [&](const float* a_values,
                                             const float* b_values) {
    // Components 2 and 5 are the active z-directed E/H profiles. Components
    // 0, 1, 3 and 4 describe the x/y profiles and must remain inactive.
    constexpr int inactive_components[] = {0, 1, 3, 4};
    for (int comp : inactive_components) {
      const size_t base = static_cast<size_t>(comp) * n;
      for (int q = 0; q < n; ++q) {
        std::uint32_t a_bits = 0, b_bits = 0;
        std::memcpy(&a_bits, &a_values[base + q], sizeof(a_bits));
        std::memcpy(&b_bits, &b_values[base + q], sizeof(b_bits));
        if (a_bits != 0u || b_bits != 0x3f800000u)
          return false;
      }
    }
    return true;
  };
  const auto sparse_profile_start = std::chrono::steady_clock::now();
  const bool sparse_profile = sparse_profile_components(state.a, state.b);
  const bool sparse_psi_e = zero_pe && sparse_profile;
  const bool sparse_psi_h = zero_ph && sparse_profile;
  const double sparse_profile_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - sparse_profile_start).count();
  std::fprintf(stderr, "sparse_psi=E:%s H:%s profile_check_ms=%.3f\n",
               sparse_psi_e ? "true" : "false", sparse_psi_h ? "true" : "false",
               sparse_profile_ms);
  // CPML memory only needs a halo exchange when it can be nonzero at the
  // partition boundary. If all exchanged planes have zero CPML ``a``
  // coefficients and zero initial psi state, the update keeps psi exactly
  // zero there, so copying it every batch is redundant. E/H halos remain
  // unconditional. The check is conservative for arbitrary input states.
  bool exchange_psi_halo = false;
  if (effective_halo > 0) {
    const int first_z = std::max(0, split - effective_halo);
    const int last_z = std::min(nz, split + effective_halo);
    for (int k = first_z; k < last_z && !exchange_psi_halo; ++k) {
      for (int comp = 0; comp < 6 && !exchange_psi_halo; ++comp) {
        const size_t base = static_cast<size_t>(comp) * n;
        for (int p = 0; p < plane; ++p) {
          const size_t q = static_cast<size_t>(p) * nz + k;
          if (state.a[base + q] != 0.0f ||
              state.psi_E[base + q] != 0.0f ||
              state.psi_H[base + q] != 0.0f) {
            exchange_psi_halo = true;
            break;
          }
        }
      }
    }
  }
  std::fprintf(stderr, "psi_halo_exchange=%s\n",
               exchange_psi_halo ? "enabled" : "skipped");
  Part parts[2];
  const int offset_a = 0, owned_a = split + effective_halo;
  const int offset_b = split - effective_halo, owned_b = nz - offset_b;
  std::thread setup_a([&] { allocate_part(parts[0],0,offset_a,owned_a,0,split,effective_halo,state,material,materials,src_e,src_h,source_bytes,source_z,zero_e,zero_h,zero_pe,zero_ph); });
  std::thread setup_b([&] { allocate_part(parts[1],1,offset_b,owned_b,split,nz-split,effective_halo,state,material,materials,src_e,src_h,source_bytes,source_z,zero_e,zero_h,zero_pe,zero_ph); });
  setup_a.join(); setup_b.join();
  std::fprintf(stderr, "sparse_interior_range=gpu0:%d-%d gpu1:%d-%d\n",
               parts[0].sparse_interior_begin, parts[0].sparse_interior_end,
               parts[1].sparse_interior_begin, parts[1].sparse_interior_end);
  if (has_source) fdtdx_cuda::release_mapped_source(source);
  const fdtdx_cuda::GridShape output_shape = state.shape;
  fdtdx_cuda::release_mapped_domain_case(state);
  check(cudaSetDevice(0),"enable peer 0"); auto p0=cudaDeviceEnablePeerAccess(1,0); if(p0!=cudaSuccess&&p0!=cudaErrorPeerAccessAlreadyEnabled)check(p0,"peer 0");
  check(cudaSetDevice(1),"enable peer 1"); auto p1=cudaDeviceEnablePeerAccess(0,0); if(p1!=cudaSuccess&&p1!=cudaErrorPeerAccessAlreadyEnabled)check(p1,"peer 1");
  const double setup_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - program_start).count();
  double e_stage_ms = 0.0, h_stage_ms = 0.0;
  const auto loop_start = std::chrono::steady_clock::now();
  if (batch_depth == 1) {
    for(int step=0;step<steps;++step){
      const auto e_start = std::chrono::steady_clock::now();
      launch_both(parts[0],parts[1],true,sparse_psi_e,source_z,step,nx,ny,nz,plane);
      exchange_async(parts[0],parts[1],parts[0].e,parts[1].e,split,0);
      exchange_async(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1);
      synchronize(parts[0],parts[1]);
      e_stage_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - e_start).count();
      const auto h_start = std::chrono::steady_clock::now();
      launch_both(parts[0],parts[1],false,sparse_psi_h,source_z,step,nx,ny,nz,plane);
      exchange_async(parts[0],parts[1],parts[0].h,parts[1].h,split,0);
      exchange_async(parts[1],parts[0],parts[1].h,parts[0].h,1,parts[0].local_nz-1);
      synchronize(parts[0],parts[1]);
      h_stage_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - h_start).count();
    }
  } else {
    // Prototype temporal batching. Each partition contains batch_depth+1
    // overlap planes. The owner exchanges those planes once per batch, then
    // advances the owned region and overlap locally for batch_depth steps.
    const int count = effective_halo;
    for (int base = 0; base < steps; base += batch_depth) {
      if (base > 0) {
        const int a_upper = 1 + parts[0].core_owned;
        const int b_lower = 1;
        exchange_async(parts[0],parts[1],parts[0].e,parts[1].e,
                       a_upper-count,b_lower,3,count);
        exchange_async(parts[1],parts[0],parts[1].e,parts[0].e,
                       1+effective_halo, a_upper,3,count);
        exchange_async(parts[0],parts[1],parts[0].h,parts[1].h,
                       a_upper-count,b_lower,3,count);
        exchange_async(parts[1],parts[0],parts[1].h,parts[0].h,
                       1+effective_halo, a_upper,3,count);
        if (exchange_psi_halo) {
          exchange_async(parts[0],parts[1],parts[0].pe,parts[1].pe,
                         a_upper-count,b_lower,6,count);
          exchange_async(parts[1],parts[0],parts[1].pe,parts[0].pe,
                         1+effective_halo, a_upper,6,count);
          exchange_async(parts[0],parts[1],parts[0].ph,parts[1].ph,
                         a_upper-count,b_lower,6,count);
          exchange_async(parts[1],parts[0],parts[1].ph,parts[0].ph,
                         1+effective_halo, a_upper,6,count);
        }
      }
      const int local_steps = std::min(batch_depth, steps-base);
      for (int t = 0; t < local_steps; ++t) {
        const int step = base + t;
        launch_both(parts[0],parts[1],true,sparse_psi_e,source_z,step,nx,ny,nz,plane);
        launch_both(parts[0],parts[1],false,sparse_psi_h,source_z,step,nx,ny,nz,plane);
      }
    }
  }
  const double loop_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - loop_start).count();
  fdtdx_cuda::CaseData output; output.shape=output_shape; output.E.resize(3*n); output.H.resize(3*n); output.psi_E.resize(6*n); output.psi_H.resize(6*n);
  float *full_e=nullptr,*full_h=nullptr,*full_pe=nullptr,*full_ph=nullptr;
  check(cudaSetDevice(0), "set gather GPU");
  check(cudaMalloc(&full_e, static_cast<size_t>(3*n)*sizeof(float)), "alloc gathered E");
  check(cudaMalloc(&full_h, static_cast<size_t>(3*n)*sizeof(float)), "alloc gathered H");
  check(cudaMalloc(&full_pe, static_cast<size_t>(6*n)*sizeof(float)), "alloc gathered psi E");
  check(cudaMalloc(&full_ph, static_cast<size_t>(6*n)*sizeof(float)), "alloc gathered psi H");
  auto gather_to_gpu0=[&](const Part& p, const float* local, float* full, int components) {
    const size_t bytes=static_cast<size_t>(components*p.plane*p.core_owned)*sizeof(float);
    const size_t local_offset=static_cast<size_t>(components*p.plane*(p.core_offset-p.offset+1));
    const size_t full_offset=static_cast<size_t>(components*p.plane*p.core_offset);
    if (p.device == 0) check(cudaMemcpy(full+full_offset,local+local_offset,bytes,cudaMemcpyDeviceToDevice),"copy local gather");
    else check(cudaMemcpyPeer(full+full_offset,0,local+local_offset,p.device,bytes),"peer gather");
  };
  gather_to_gpu0(parts[0],parts[0].e,full_e,3); gather_to_gpu0(parts[1],parts[1].e,full_e,3);
  gather_to_gpu0(parts[0],parts[0].h,full_h,3); gather_to_gpu0(parts[1],parts[1].h,full_h,3);
  gather_to_gpu0(parts[0],parts[0].pe,full_pe,6); gather_to_gpu0(parts[1],parts[1].pe,full_pe,6);
  gather_to_gpu0(parts[0],parts[0].ph,full_ph,6); gather_to_gpu0(parts[1],parts[1].ph,full_ph,6);
  float *out_e=nullptr,*out_h=nullptr,*out_pe=nullptr,*out_ph=nullptr;
  check(cudaMalloc(&out_e,static_cast<size_t>(3*n)*sizeof(float)),"alloc output E");
  check(cudaMalloc(&out_h,static_cast<size_t>(3*n)*sizeof(float)),"alloc output H");
  check(cudaMalloc(&out_pe,static_cast<size_t>(6*n)*sizeof(float)),"alloc output psi E");
  check(cudaMalloc(&out_ph,static_cast<size_t>(6*n)*sizeof(float)),"alloc output psi H");
  const int restore_blocks3=(3*n+255)/256, restore_blocks6=(6*n+255)/256;
  domain_decomp::restore_interleaved_components<3><<<restore_blocks3,256>>>(full_e,out_e,plane,nz);
  domain_decomp::restore_interleaved_components<3><<<restore_blocks3,256>>>(full_h,out_h,plane,nz);
  domain_decomp::restore_interleaved_components<6><<<restore_blocks6,256>>>(full_pe,out_pe,plane,nz);
  domain_decomp::restore_interleaved_components<6><<<restore_blocks6,256>>>(full_ph,out_ph,plane,nz);
  check(cudaGetLastError(),"launch output restore"); check(cudaDeviceSynchronize(),"sync output restore");
  check(cudaMemcpy(output.E.data(),out_e,output.E.size()*sizeof(float),cudaMemcpyDeviceToHost),"read output E");
  check(cudaMemcpy(output.H.data(),out_h,output.H.size()*sizeof(float),cudaMemcpyDeviceToHost),"read output H");
  check(cudaMemcpy(output.psi_E.data(),out_pe,output.psi_E.size()*sizeof(float),cudaMemcpyDeviceToHost),"read output psi E");
  check(cudaMemcpy(output.psi_H.data(),out_ph,output.psi_H.size()*sizeof(float),cudaMemcpyDeviceToHost),"read output psi H");
  cudaFree(full_e); cudaFree(full_h); cudaFree(full_pe); cudaFree(full_ph);
  cudaFree(out_e); cudaFree(out_h); cudaFree(out_pe); cudaFree(out_ph);
  const double output_start_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - program_start).count();
  if(!fdtdx_cuda::write_state_file(output_path,output.shape,output,&error)){std::fprintf(stderr,"write state failed: %s\n",error.c_str());return 1;}
  const double total_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - program_start).count();
  const auto max_part_metric = [&](auto selector) {
    return std::max(selector(parts[0]), selector(parts[1]));
  };
  std::printf("fdtd_multi_gpu_completed=true steps=%d grid=%dx%dx%d source=%s batch_depth=%d sparse_psi_e=%s sparse_psi_h=%s case_read_ms=%.3f source_read_ms=%.3f material_map_ms=%.3f profile_check_ms=%.3f zero_scan_ms=%.3f sparse_profile_ms=%.3f setup_ms=%.3f slice_ms=%.3f device_alloc_ms=%.3f state_h2d_ms=%.3f coeff_h2d_ms=%.3f source_h2d_ms=%.3f loop_ms=%.3f output_prepare_ms=%.3f output_write_ms=%.3f total_ms=%.3f E_stage_ms=%.3f H_stage_ms=%.3f\n",steps,nx,ny,nz,has_source?"true":"false",batch_depth,sparse_psi_e?"true":"false",sparse_psi_h?"true":"false",case_read_ms,source_read_ms,material_map_ms,profile_check_ms,zero_scan_ms,sparse_profile_ms,setup_ms,max_part_metric([](const Part& p){return p.slice_ms;}),max_part_metric([](const Part& p){return p.device_alloc_ms;}),max_part_metric([](const Part& p){return p.state_h2d_ms;}),max_part_metric([](const Part& p){return p.coeff_h2d_ms;}),max_part_metric([](const Part& p){return p.source_h2d_ms;}),loop_ms,output_start_ms-setup_ms-loop_ms,total_ms-output_start_ms,total_ms,e_stage_ms,h_stage_ms);
  destroy(parts[0]); destroy(parts[1]); return 0;
}
