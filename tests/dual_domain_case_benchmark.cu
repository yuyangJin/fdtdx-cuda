#include "domain_decomp.cuh"
#include "fdtdx_cuda/case_io.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
constexpr float kC = 0.99f / 1.7320508075688772f;
constexpr float kEta0 = 376.730313668f;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

struct Part {
  int device = -1, offset = 0, owned = 0, local_nz = 0;
  int nx = 0, ny = 0, plane = 0;
  float *e = nullptr, *h = nullptr, *pe = nullptr, *ph = nullptr;
  float *a = nullptr, *b = nullptr;
  unsigned char* material = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t ready = nullptr;
};

std::vector<float> local_field(const std::vector<float>& full, int nx, int ny, int nz,
                               int offset, int owned) {
  const int plane = nx * ny, local_nz = owned + 2;
  std::vector<float> out(3 * plane * local_nz, 0.0f);
  for (int lk = 0; lk < local_nz; ++lk) {
    const int gk = offset + lk - 1;
    if (gk < 0 || gk >= nz) continue;
    for (int p = 0; p < plane; ++p)
      for (int comp = 0; comp < 3; ++comp)
        out[3 * (lk * plane + p) + comp] = full[(comp * plane + p) * nz + gk];
  }
  return out;
}

std::vector<float> local_psi(const std::vector<float>& full, int nx, int ny, int nz,
                             int offset, int owned) {
  const int plane = nx * ny, local_nz = owned + 2;
  std::vector<float> out(6 * plane * local_nz, 0.0f);
  for (int lk = 0; lk < local_nz; ++lk) {
    const int gk = offset + lk - 1;
    if (gk < 0 || gk >= nz) continue;
    for (int p = 0; p < plane; ++p)
      for (int comp = 0; comp < 6; ++comp)
        out[6 * (lk * plane + p) + comp] = full[(comp * plane + p) * nz + gk];
  }
  return out;
}

std::vector<float> local_profile(const std::vector<float>& full, int n, int nz,
                                 int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(6 * local_nz);
  for (int comp = 0; comp < 6; ++comp)
    for (int lk = 0; lk < local_nz; ++lk) {
      const int gk = offset + lk - 1;
      const int source_k = gk < 0 ? 0 : (gk >= nz ? nz - 1 : gk);
      out[comp * local_nz + lk] = full[comp * n + source_k];
    }
  return out;
}

std::vector<unsigned char> local_material(const std::vector<unsigned char>& full,
                                          int nx, int ny, int nz,
                                          int offset, int owned) {
  const int plane = nx * ny, local_nz = owned + 2;
  std::vector<unsigned char> out(plane * local_nz);
  for (int lk = 0; lk < local_nz; ++lk) {
    const int gk = offset + lk - 1;
    const int source_k = gk < 0 ? 0 : (gk >= nz ? nz - 1 : gk);
    for (int p = 0; p < plane; ++p) out[lk * plane + p] = full[p * nz + source_k];
  }
  return out;
}

void allocate_part(Part& part, int device, int offset, int owned,
                   const fdtdx_cuda::CaseData& state,
                   const std::vector<unsigned char>& material,
                   const std::vector<float>& material_values) {
  const int nx = state.shape.nx, ny = state.shape.ny, nz = state.shape.nz;
  const int n = nx * ny * nz, plane = nx * ny;
  part.device = device; part.offset = offset; part.owned = owned;
  part.local_nz = owned + 2; part.nx = nx; part.ny = ny; part.plane = plane;
  check(cudaSetDevice(device), "set part device");
  check(cudaStreamCreateWithFlags(&part.stream, cudaStreamNonBlocking), "create part stream");
  check(cudaEventCreateWithFlags(&part.ready, cudaEventDisableTiming), "create part event");
  const auto e = local_field(state.E, nx, ny, nz, offset, owned);
  const auto h = local_field(state.H, nx, ny, nz, offset, owned);
  const auto pe = local_psi(state.psi_E, nx, ny, nz, offset, owned);
  const auto ph = local_psi(state.psi_H, nx, ny, nz, offset, owned);
  const auto a = local_profile(state.a, n, nz, offset, owned);
  const auto b = local_profile(state.b, n, nz, offset, owned);
  const auto ids = local_material(material, nx, ny, nz, offset, owned);
  check(cudaMalloc(&part.e, e.size() * sizeof(float)), "alloc part E");
  check(cudaMalloc(&part.h, h.size() * sizeof(float)), "alloc part H");
  check(cudaMalloc(&part.pe, pe.size() * sizeof(float)), "alloc part psi E");
  check(cudaMalloc(&part.ph, ph.size() * sizeof(float)), "alloc part psi H");
  check(cudaMalloc(&part.a, a.size() * sizeof(float)), "alloc part a");
  check(cudaMalloc(&part.b, b.size() * sizeof(float)), "alloc part b");
  check(cudaMalloc(&part.material, ids.size()), "alloc part material");
  check(cudaMemcpy(part.e, e.data(), e.size()*sizeof(float), cudaMemcpyHostToDevice), "copy part E");
  check(cudaMemcpy(part.h, h.data(), h.size()*sizeof(float), cudaMemcpyHostToDevice), "copy part H");
  check(cudaMemcpy(part.pe, pe.data(), pe.size()*sizeof(float), cudaMemcpyHostToDevice), "copy part psi E");
  check(cudaMemcpy(part.ph, ph.data(), ph.size()*sizeof(float), cudaMemcpyHostToDevice), "copy part psi H");
  check(cudaMemcpy(part.a, a.data(), a.size()*sizeof(float), cudaMemcpyHostToDevice), "copy part a");
  check(cudaMemcpy(part.b, b.data(), b.size()*sizeof(float), cudaMemcpyHostToDevice), "copy part b");
  check(cudaMemcpy(part.material, ids.data(), ids.size(), cudaMemcpyHostToDevice), "copy part material");
  float table[256] = {};
  for (size_t i = 0; i < material_values.size(); ++i) table[i] = material_values[i];
  check(cudaMemcpyToSymbol(c_inv_eps_values, table, sizeof(table)), "copy part eps table");
}

void launch(Part& p, bool electric, bool async) {
  check(cudaSetDevice(p.device), "set launch device");
  const int n = p.plane * p.local_nz, blocks = (n + 127) / 128;
  cudaStream_t stream = async ? p.stream : nullptr;
  if (electric)
    domain_decomp::update_interleaved_z_profile<true><<<blocks,128,0,stream>>>(
        p.h,p.pe,p.a,p.b,p.e,p.h,p.material,p.e,p.pe,p.nx,p.ny,p.local_nz,kC);
  else
    domain_decomp::update_interleaved_z_profile<false><<<blocks,128,0,stream>>>(
        p.e,p.ph,p.a,p.b,p.e,p.h,p.material,p.h,p.ph,p.nx,p.ny,p.local_nz,kC);
  check(cudaGetLastError(), "launch case domain kernel");
  if (async) check(cudaEventRecord(p.ready, p.stream), "record case domain event");
  else check(cudaDeviceSynchronize(), "sync case domain kernel");
}

void launch_both(Part& a, Part& b, bool electric, bool async) {
  if (!async) { launch(b,electric,false); launch(a,electric,false); return; }
  std::thread ta([&] { launch(a,electric,true); });
  std::thread tb([&] { launch(b,electric,true); });
  ta.join(); tb.join();
}

void exchange(Part& from, Part& to, float* from_field, float* to_field,
              int from_k, int to_k, bool async) {
  const size_t bytes = static_cast<size_t>(3 * from.plane) * sizeof(float);
  const size_t from_offset = static_cast<size_t>(3 * from_k * from.plane);
  const size_t to_offset = static_cast<size_t>(3 * to_k * to.plane);
  if (async) {
    check(cudaSetDevice(to.device), "set case halo destination");
    check(cudaStreamWaitEvent(to.stream, from.ready, 0), "wait case halo event");
    check(cudaMemcpyPeerAsync(to_field + to_offset, to.device,
                              from_field + from_offset, from.device, bytes, to.stream),
          "copy async case halo");
  } else {
    check(cudaMemcpyPeer(to_field + to_offset, to.device,
                         from_field + from_offset, from.device, bytes),
          "copy case halo");
  }
}

void gather(const Part& p, const float* field, int nz, std::vector<float>& out) {
  check(cudaSetDevice(p.device), "set case gather device");
  std::vector<float> local(3 * p.plane * p.local_nz);
  check(cudaMemcpy(local.data(), field, local.size()*sizeof(float), cudaMemcpyDeviceToHost),
        "read case domain field");
  for (int lk = 1; lk <= p.owned; ++lk) {
    const int gk = p.offset + lk - 1;
    for (int pp = 0; pp < p.plane; ++pp)
      for (int comp = 0; comp < 3; ++comp)
        out[(comp*p.plane + pp)*nz + gk] = local[3*(lk*p.plane+pp)+comp];
  }
}

void destroy(Part& p) {
  check(cudaSetDevice(p.device), "set destroy device");
  cudaFree(p.e); cudaFree(p.h); cudaFree(p.pe); cudaFree(p.ph);
  cudaFree(p.a); cudaFree(p.b); cudaFree(p.material);
  cudaEventDestroy(p.ready); cudaStreamDestroy(p.stream);
}
}  // namespace

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin";
  const int steps = argc > 2 ? std::atoi(argv[2]) : 1000;
  const std::string mode = argc > 3 ? argv[3] : "domain_async";
  const bool async = mode == "domain_async" || mode == "verify_async";
  const bool verify = mode == "verify" || mode == "verify_async";
  const bool single = mode == "single";
  fdtdx_cuda::CaseData state;
  std::string error;
  if (steps <= 0 || !fdtdx_cuda::read_case_file(path, state, &error)) {
    std::fprintf(stderr, "read case failed: %s\n", error.c_str()); return 1;
  }
  const int nx=state.shape.nx, ny=state.shape.ny, nz=state.shape.nz;
  const int n=nx*ny*nz, plane=nx*ny;
  std::unordered_map<unsigned, int> material_map;
  std::vector<float> material_values;
  std::vector<unsigned char> material(n);
  for (int q=0; q<n; ++q) {
    unsigned bits; std::memcpy(&bits, &state.inv_eps[q], sizeof(bits));
    auto it=material_map.find(bits);
    if (it==material_map.end()) {
      int id=static_cast<int>(material_values.size());
      if (id >= 256) { std::fprintf(stderr,"too many materials\n"); return 1; }
      material_map.emplace(bits,id); material_values.push_back(state.inv_eps[q]); material[q]=static_cast<unsigned char>(id);
    } else material[q]=static_cast<unsigned char>(it->second);
    if (state.inv_eps[n+q] != state.inv_eps[q] || state.inv_eps[2*n+q] != state.inv_eps[q]) {
      std::fprintf(stderr,"case is not isotropic\n"); return 1;
    }
  }
  for (int comp=0; comp<6; ++comp) for (int k=0;k<nz;++k) {
    const float av=state.a[comp*n+k], bv=state.b[comp*n+k];
    for (int p=0;p<plane;++p) { const int q=p*nz+k;
      if (state.a[comp*n+q] != av || state.b[comp*n+q] != bv) { std::fprintf(stderr,"profile is not z separable\n"); return 1; }
    }
  }
  int count=0; check(cudaGetDeviceCount(&count),"get device count"); if(count<2){std::fprintf(stderr,"requires two GPUs\n");return 3;}
  const float eps_table[256] = {};
  (void)eps_table;
  float *re=nullptr,*rh=nullptr,*rpe=nullptr,*rph=nullptr,*ra=nullptr,*rb=nullptr;
  unsigned char* rm=nullptr;
  check(cudaSetDevice(0),"set reference");
  check(cudaMalloc(&re,state.E.size()*sizeof(float)),"alloc ref E"); check(cudaMalloc(&rh,state.H.size()*sizeof(float)),"alloc ref H");
  check(cudaMalloc(&rpe,state.psi_E.size()*sizeof(float)),"alloc ref psi E"); check(cudaMalloc(&rph,state.psi_H.size()*sizeof(float)),"alloc ref psi H");
  check(cudaMalloc(&ra,state.a.size()*sizeof(float)),"alloc ref a"); check(cudaMalloc(&rb,state.b.size()*sizeof(float)),"alloc ref b"); check(cudaMalloc(&rm,material.size()),"alloc ref material");
  check(cudaMemcpy(re,state.E.data(),state.E.size()*sizeof(float),cudaMemcpyHostToDevice),"copy ref E"); check(cudaMemcpy(rh,state.H.data(),state.H.size()*sizeof(float),cudaMemcpyHostToDevice),"copy ref H");
  check(cudaMemcpy(rpe,state.psi_E.data(),state.psi_E.size()*sizeof(float),cudaMemcpyHostToDevice),"copy ref psi E"); check(cudaMemcpy(rph,state.psi_H.data(),state.psi_H.size()*sizeof(float),cudaMemcpyHostToDevice),"copy ref psi H");
  check(cudaMemcpy(ra,state.a.data(),state.a.size()*sizeof(float),cudaMemcpyHostToDevice),"copy ref a"); check(cudaMemcpy(rb,state.b.data(),state.b.size()*sizeof(float),cudaMemcpyHostToDevice),"copy ref b"); check(cudaMemcpy(rm,material.data(),material.size(),cudaMemcpyHostToDevice),"copy ref material");
  float table[256]={}; for(size_t i=0;i<material_values.size();++i)table[i]=material_values[i]; check(cudaMemcpyToSymbol(c_inv_eps_values,table,sizeof(table)),"copy ref eps table");
  Part parts[2]; const int split=nz/2; allocate_part(parts[0],0,0,split,state,material,material_values); allocate_part(parts[1],1,split,nz-split,state,material,material_values);
  check(cudaSetDevice(0),"enable peer 0"); auto pe0=cudaDeviceEnablePeerAccess(1,0); if(pe0!=cudaSuccess&&pe0!=cudaErrorPeerAccessAlreadyEnabled)check(pe0,"peer 0");
  check(cudaSetDevice(1),"enable peer 1"); auto pe1=cudaDeviceEnablePeerAccess(0,0); if(pe1!=cudaSuccess&&pe1!=cudaErrorPeerAccessAlreadyEnabled)check(pe1,"peer 1");
  const int blocks=(n+127)/128; const auto start=std::chrono::steady_clock::now();
  for(int step=0;step<steps;++step){
    if(verify){check(cudaSetDevice(0),"ref E device");update_e_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<blocks,128>>>(rh,nullptr,rb,ra,nullptr,nullptr,nullptr,rm,nullptr,re,rpe,nullptr,-1,plane,step,nx,ny,nz,kC,kEta0,true);check(cudaDeviceSynchronize(),"ref E sync");}
    if(single){check(cudaSetDevice(0),"single E device");update_e_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<blocks,128>>>(rh,nullptr,rb,ra,nullptr,nullptr,nullptr,rm,nullptr,re,rpe,nullptr,-1,plane,step,nx,ny,nz,kC,kEta0,true);check(cudaGetLastError(),"single E");check(cudaDeviceSynchronize(),"single E sync");}
    if(!single){launch_both(parts[0],parts[1],true,async);exchange(parts[0],parts[1],parts[0].e,parts[1].e,split,0,async);exchange(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1,async);}
    if(verify){check(cudaSetDevice(0),"ref H device");update_h_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<blocks,128>>>(re,nullptr,rb,ra,nullptr,rh,nullptr,nullptr,rh,rph,nullptr,-1,plane,step,nx,ny,nz,kC,kEta0);check(cudaDeviceSynchronize(),"ref H sync");}
    if(single){check(cudaSetDevice(0),"single H device");update_h_kernel<true,true,true,ProfileStorage::GlobalCPML,true><<<blocks,128>>>(re,nullptr,rb,ra,nullptr,rh,nullptr,nullptr,rh,rph,nullptr,-1,plane,step,nx,ny,nz,kC,kEta0);check(cudaGetLastError(),"single H");check(cudaDeviceSynchronize(),"single H sync");}
    if(!single){launch_both(parts[0],parts[1],false,async);exchange(parts[0],parts[1],parts[0].h,parts[1].h,split,0,async);exchange(parts[1],parts[0],parts[1].h,parts[0].h,1,parts[0].local_nz-1,async);}
  }
  check(cudaSetDevice(0),"final device 0");check(cudaDeviceSynchronize(),"final device 0 sync");check(cudaSetDevice(1),"final device 1");check(cudaDeviceSynchronize(),"final device 1 sync");
  const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  if(verify){std::vector<float> refE(state.E.size()),refH(state.H.size()),gotE(state.E.size()),gotH(state.H.size());check(cudaSetDevice(0),"read ref");check(cudaMemcpy(refE.data(),re,refE.size()*sizeof(float),cudaMemcpyDeviceToHost),"read ref E");check(cudaMemcpy(refH.data(),rh,refH.size()*sizeof(float),cudaMemcpyDeviceToHost),"read ref H");gather(parts[0],parts[0].e,nz,gotE);gather(parts[1],parts[1].e,nz,gotE);gather(parts[0],parts[0].h,nz,gotH);gather(parts[1],parts[1].h,nz,gotH);const bool ee=std::memcmp(refE.data(),gotE.data(),refE.size()*sizeof(float))==0;const bool hh=std::memcmp(refH.data(),gotH.data(),refH.size()*sizeof(float))==0;std::printf("m_case_domain_bitwise=%s E=%s H=%s steps=%d elapsed_ms=%.3f\n",ee&&hh?"passed":"failed",ee?"passed":"failed",hh?"passed":"failed",steps,ms);}
  else std::printf("m_case_domain_mode=%s steps=%d elapsed_ms=%.3f materials=%zu\n",mode.c_str(),steps,ms,material_values.size());
  destroy(parts[0]);destroy(parts[1]);cudaSetDevice(0);cudaFree(re);cudaFree(rh);cudaFree(rpe);cudaFree(rph);cudaFree(ra);cudaFree(rb);cudaFree(rm); return 0;
}
