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
  int plane = 0;
  float *e = nullptr, *h = nullptr, *pe = nullptr, *ph = nullptr;
  float *a = nullptr, *b = nullptr, *src_e = nullptr, *src_h = nullptr;
  float *e_pack = nullptr, *h_pack = nullptr;
  unsigned char* material = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t ready = nullptr, pack_ready = nullptr;
};

std::vector<float> local_field(const std::vector<float>& full, int plane, int nz,
                               int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(3 * plane * local_nz, 0.0f);
  for (int comp = 0; comp < 3; ++comp)
    for (int p = 0; p < plane; ++p)
      for (int lk = 0; lk < local_nz; ++lk) {
        const int gk = offset + lk - 1;
        if (gk >= 0 && gk < nz)
          out[(comp * plane + p) * local_nz + lk] = full[(comp * plane + p) * nz + gk];
      }
  return out;
}

std::vector<float> local_psi(const std::vector<float>& full, int plane, int nz,
                             int offset, int owned) {
  const int local_nz = owned + 2;
  std::vector<float> out(6 * plane * local_nz, 0.0f);
  for (int comp = 0; comp < 6; ++comp)
    for (int p = 0; p < plane; ++p)
      for (int lk = 0; lk < local_nz; ++lk) {
        const int gk = offset + lk - 1;
        if (gk >= 0 && gk < nz)
          out[(comp * plane + p) * local_nz + lk] = full[(comp * plane + p) * nz + gk];
      }
  return out;
}

std::vector<float> local_profile(const std::vector<float>& full, int plane, int nz,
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
  for (int p = 0; p < plane; ++p)
    for (int lk = 0; lk < local_nz; ++lk) {
      const int gk = offset + lk - 1;
      const int ck = gk < 0 ? 0 : (gk >= nz ? nz - 1 : gk);
      out[p * local_nz + lk] = full[p * nz + ck];
    }
  return out;
}

void allocate_part(Part& part, int device, int offset, int owned,
                   const fdtdx_cuda::CaseData& state,
                   const std::vector<unsigned char>& material,
                   const std::vector<float>& material_values,
                   const std::vector<float>& source_e,
                   const std::vector<float>& source_h, int source_bytes) {
  const int nx = state.shape.nx, ny = state.shape.ny, nz = state.shape.nz;
  const int plane = nx * ny;
  part.device = device; part.offset = offset; part.owned = owned;
  part.local_nz = owned + 2; part.plane = plane;
  const auto e = local_field(state.E, plane, nz, offset, owned);
  const auto h = local_field(state.H, plane, nz, offset, owned);
  const auto pe = local_psi(state.psi_E, plane, nz, offset, owned);
  const auto ph = local_psi(state.psi_H, plane, nz, offset, owned);
  const auto a = local_profile(state.a, plane, nz, offset, owned);
  const auto b = local_profile(state.b, plane, nz, offset, owned);
  const auto ids = local_material(material, plane, nz, offset, owned);
  check(cudaSetDevice(device), "set part device");
  check(cudaStreamCreateWithFlags(&part.stream, cudaStreamNonBlocking), "create part stream");
  check(cudaEventCreateWithFlags(&part.ready, cudaEventDisableTiming), "create part event");
  check(cudaEventCreateWithFlags(&part.pack_ready, cudaEventDisableTiming), "create pack event");
  float table[256] = {};
  for (size_t i = 0; i < material_values.size(); ++i) table[i] = material_values[i];
  check(cudaMemcpyToSymbol(c_inv_eps_values, table, sizeof(table)), "copy part eps table");
  check(cudaMalloc(&part.e, e.size() * sizeof(float)), "alloc part E");
  check(cudaMalloc(&part.h, h.size() * sizeof(float)), "alloc part H");
  check(cudaMalloc(&part.pe, pe.size() * sizeof(float)), "alloc part psi E");
  check(cudaMalloc(&part.ph, ph.size() * sizeof(float)), "alloc part psi H");
  check(cudaMalloc(&part.a, a.size() * sizeof(float)), "alloc part a");
  check(cudaMalloc(&part.b, b.size() * sizeof(float)), "alloc part b");
  check(cudaMalloc(&part.material, ids.size()), "alloc part material");
  check(cudaMalloc(&part.src_e, source_bytes), "alloc part source E");
  check(cudaMalloc(&part.src_h, source_bytes), "alloc part source H");
  check(cudaMalloc(&part.e_pack, static_cast<size_t>(3 * plane) * sizeof(float)), "alloc E pack");
  check(cudaMalloc(&part.h_pack, static_cast<size_t>(3 * plane) * sizeof(float)), "alloc H pack");
  check(cudaMemcpy(part.e, e.data(), e.size()*sizeof(float), cudaMemcpyHostToDevice), "copy E");
  check(cudaMemcpy(part.h, h.data(), h.size()*sizeof(float), cudaMemcpyHostToDevice), "copy H");
  check(cudaMemcpy(part.pe, pe.data(), pe.size()*sizeof(float), cudaMemcpyHostToDevice), "copy psi E");
  check(cudaMemcpy(part.ph, ph.data(), ph.size()*sizeof(float), cudaMemcpyHostToDevice), "copy psi H");
  check(cudaMemcpy(part.a, a.data(), a.size()*sizeof(float), cudaMemcpyHostToDevice), "copy a");
  check(cudaMemcpy(part.b, b.data(), b.size()*sizeof(float), cudaMemcpyHostToDevice), "copy b");
  check(cudaMemcpy(part.material, ids.data(), ids.size(), cudaMemcpyHostToDevice), "copy material");
  check(cudaMemcpy(part.src_e, source_e.data(), source_bytes, cudaMemcpyHostToDevice), "copy source E");
  check(cudaMemcpy(part.src_h, source_h.data(), source_bytes, cudaMemcpyHostToDevice), "copy source H");
}

void launch(Part& p, bool electric, int source_z, int source_step, int nx, int ny, int nz,
            bool compact_blocks, bool async_mode) {
  check(cudaSetDevice(p.device), "set launch device");
  const dim3 grid = compact_blocks
      ? dim3((p.owned + 127) / 128, p.plane, 1)
      : dim3((p.plane * nz + 127) / 128, 1, 1);
  cudaStream_t stream = async_mode ? p.stream : nullptr;
  if (electric)
    domain_decomp::update_global_q_sparse_z_profile<true><<<grid,128,0,stream>>>(
        p.h,p.pe,p.a,p.b,p.e,p.material,p.e,p.pe,p.src_e,
        source_z,source_step,p.plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC,compact_blocks);
  else
    domain_decomp::update_global_q_sparse_z_profile<false><<<grid,128,0,stream>>>(
        p.e,p.ph,p.a,p.b,p.h,p.material,p.h,p.ph,p.src_h,
        source_z,source_step,p.plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC,compact_blocks);
  check(cudaGetLastError(), "launch domain source kernel");
  if (async_mode) check(cudaEventRecord(p.ready, p.stream), "record domain source event");
  else check(cudaDeviceSynchronize(), "sync domain source kernel");
}

void launch_both(Part& a, Part& b, bool electric, int source_z, int source_step,
                 int nx, int ny, int nz, bool compact_blocks, bool async_mode) {
  if (!async_mode) {
    launch(a,electric,source_z,source_step,nx,ny,nz,compact_blocks,false);
    launch(b,electric,source_z,source_step,nx,ny,nz,compact_blocks,false);
    return;
  }
  std::thread ta([&] { launch(a,electric,source_z,source_step,nx,ny,nz,compact_blocks,true); });
  std::thread tb([&] { launch(b,electric,source_z,source_step,nx,ny,nz,compact_blocks,true); });
  ta.join(); tb.join();
}

void exchange_component_plane(Part& from, Part& to, float* from_field, float* to_field,
                              int from_k, int to_k) {
  float* from_pack = from_field == from.e ? from.e_pack : from.h_pack;
  float* to_pack = to_field == to.e ? to.e_pack : to.h_pack;
  const int blocks = (3 * from.plane + 127) / 128;
  check(cudaSetDevice(from.device), "set pack device");
  domain_decomp::pack_z_plane<<<blocks,128>>>(from_field, from_pack, from.plane,
                                               from.local_nz, from_k);
  check(cudaGetLastError(), "pack component halo");
  check(cudaDeviceSynchronize(), "sync pack component halo");
  check(cudaMemcpyPeer(to_pack, to.device, from_pack, from.device,
                       static_cast<size_t>(3 * from.plane) * sizeof(float)),
        "copy component halo");
  check(cudaSetDevice(to.device), "set unpack device");
  domain_decomp::unpack_z_plane<<<blocks,128>>>(to_pack, to_field, to.plane,
                                                 to.local_nz, to_k);
  check(cudaGetLastError(), "unpack component halo");
  check(cudaDeviceSynchronize(), "sync unpack component halo");
}

void exchange_component_plane_async(Part& from, Part& to, float* from_field, float* to_field,
                                    int from_k, int to_k) {
  float* from_pack = from_field == from.e ? from.e_pack : from.h_pack;
  float* to_pack = to_field == to.e ? to.e_pack : to.h_pack;
  const int blocks = (3 * from.plane + 127) / 128;
  check(cudaSetDevice(from.device), "set async pack device");
  domain_decomp::pack_z_plane<<<blocks,128,0,from.stream>>>(from_field, from_pack,
                                                             from.plane, from.local_nz, from_k);
  check(cudaGetLastError(), "launch async pack");
  check(cudaEventRecord(from.pack_ready, from.stream), "record async pack event");
  check(cudaSetDevice(to.device), "set async unpack device");
  check(cudaStreamWaitEvent(to.stream, from.pack_ready, 0), "wait async pack event");
  check(cudaMemcpyPeerAsync(to_pack, to.device, from_pack, from.device,
                            static_cast<size_t>(3 * from.plane) * sizeof(float), to.stream),
        "copy async component halo");
  domain_decomp::unpack_z_plane<<<blocks,128,0,to.stream>>>(to_pack, to_field,
                                                             to.plane, to.local_nz, to_k);
  check(cudaGetLastError(), "launch async unpack");
}

void synchronize_parts(Part& a, Part& b) {
  check(cudaSetDevice(a.device), "sync part a");
  check(cudaStreamSynchronize(a.stream), "sync stream a");
  check(cudaSetDevice(b.device), "sync part b");
  check(cudaStreamSynchronize(b.stream), "sync stream b");
}

void gather(const Part& p, const float* field, int nz, std::vector<float>& out) {
  check(cudaSetDevice(p.device), "set gather device");
  std::vector<float> local(3 * p.plane * p.local_nz);
  check(cudaMemcpy(local.data(), field, local.size()*sizeof(float), cudaMemcpyDeviceToHost), "read field");
  for (int comp = 0; comp < 3; ++comp)
    for (int pp = 0; pp < p.plane; ++pp)
      for (int lk = 1; lk <= p.owned; ++lk) {
        const int gk = p.offset + lk - 1;
        out[(comp*p.plane + pp)*nz + gk] = local[(comp*p.plane + pp)*p.local_nz + lk];
      }
}

void destroy(Part& p) {
  check(cudaSetDevice(p.device), "set destroy device");
  cudaFree(p.e); cudaFree(p.h); cudaFree(p.pe); cudaFree(p.ph);
  cudaFree(p.a); cudaFree(p.b); cudaFree(p.material); cudaFree(p.src_e); cudaFree(p.src_h);
  cudaFree(p.e_pack); cudaFree(p.h_pack);
  cudaEventDestroy(p.ready); cudaEventDestroy(p.pack_ready); cudaStreamDestroy(p.stream);
}
}  // namespace

int main(int argc, char** argv) {
  const std::string case_path = argc > 1 ? argv[1] : "/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin";
  const std::string source_path = argc > 2 ? argv[2] : "/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_source.bin";
  const int steps = argc > 3 ? std::atoi(argv[3]) : 128;
  const bool compact_blocks = argc < 5 || std::strcmp(argv[4], "full") != 0;
  const bool async_mode = argc > 4 && std::strcmp(argv[4], "async") == 0;
  fdtdx_cuda::CaseData state; fdtdx_cuda::SourceData source; std::string error;
  if (!fdtdx_cuda::read_case_file(case_path, state, &error) ||
      !fdtdx_cuda::read_source_file(source_path, source, &error)) {
    std::fprintf(stderr, "read input failed: %s\n", error.c_str()); return 1;
  }
  const int nx=state.shape.nx, ny=state.shape.ny, nz=state.shape.nz, plane=nx*ny, n=plane*nz;
  if (source.shape.nx != nx || source.shape.ny != ny || source.shape.nz != nz ||
      source.source_z < 0 || steps > source.steps) return 1;
  std::unordered_map<unsigned, int> material_map; std::vector<float> material_values; std::vector<unsigned char> material(n);
  for (int q=0; q<n; ++q) {
    unsigned bits; std::memcpy(&bits,&state.inv_eps[q],sizeof(bits));
    auto it=material_map.find(bits);
    if (it==material_map.end()) { const int id=static_cast<int>(material_values.size()); material_map.emplace(bits,id); material_values.push_back(state.inv_eps[q]); material[q]=static_cast<unsigned char>(id); }
    else material[q]=static_cast<unsigned char>(it->second);
    if (state.inv_eps[n+q] != state.inv_eps[q] || state.inv_eps[2*n+q] != state.inv_eps[q]) return 1;
  }
  for (int comp=0; comp<6; ++comp) for (int k=0;k<nz;++k) {
    const float av=state.a[comp*n+k], bv=state.b[comp*n+k];
    for (int p=0;p<plane;++p) if (state.a[comp*n+p*nz+k] != av || state.b[comp*n+p*nz+k] != bv) return 1;
  }
  int count=0; check(cudaGetDeviceCount(&count),"get device count"); if(count<2) return 3;
  float ap[6*MAX_PROFILE_Z]={}, bp[6*MAX_PROFILE_Z]={}, table[256]={};
  for (int c=0;c<6;++c) for (int k=0;k<nz;++k) { ap[c*nz+k]=state.a[c*n+k]; bp[c*nz+k]=state.b[c*n+k]; }
  for(size_t i=0;i<material_values.size();++i) table[i]=material_values[i];
  check(cudaSetDevice(0),"set constants"); check(cudaMemcpyToSymbol(c_a_profile,ap,sizeof(ap)),"copy a profile"); check(cudaMemcpyToSymbol(c_b_profile,bp,sizeof(bp)),"copy b profile"); check(cudaMemcpyToSymbol(c_inv_eps_values,table,sizeof(table)),"copy eps table");
  const int source_bytes=steps*3*plane*sizeof(float);
  std::vector<float> src_e(source.source_e.begin(), source.source_e.begin()+steps*3*plane), src_h(source.source_h.begin(), source.source_h.begin()+steps*3*plane);
  float *re,*rh,*rpe,*rph; unsigned char* rm; check(cudaMalloc(&re,3*n*sizeof(float)),"alloc ref E"); check(cudaMalloc(&rh,3*n*sizeof(float)),"alloc ref H"); check(cudaMalloc(&rpe,6*n*sizeof(float)),"alloc ref psi E"); check(cudaMalloc(&rph,6*n*sizeof(float)),"alloc ref psi H"); check(cudaMalloc(&rm,n),"alloc ref material");
  check(cudaMemcpy(re,state.E.data(),3*n*sizeof(float),cudaMemcpyHostToDevice),"copy ref E"); check(cudaMemcpy(rh,state.H.data(),3*n*sizeof(float),cudaMemcpyHostToDevice),"copy ref H"); check(cudaMemcpy(rpe,state.psi_E.data(),6*n*sizeof(float),cudaMemcpyHostToDevice),"copy ref psi E"); check(cudaMemcpy(rph,state.psi_H.data(),6*n*sizeof(float),cudaMemcpyHostToDevice),"copy ref psi H"); check(cudaMemcpy(rm,material.data(),n,cudaMemcpyHostToDevice),"copy ref material");
  float *dsrc_e,*dsrc_h; check(cudaMalloc(&dsrc_e,source_bytes),"alloc ref source E"); check(cudaMalloc(&dsrc_h,source_bytes),"alloc ref source H"); check(cudaMemcpy(dsrc_e,src_e.data(),source_bytes,cudaMemcpyHostToDevice),"copy ref source E"); check(cudaMemcpy(dsrc_h,src_h.data(),source_bytes,cudaMemcpyHostToDevice),"copy ref source H");
  const int split=nz/2; Part parts[2]; allocate_part(parts[0],0,0,split,state,material,material_values,src_e,src_h,source_bytes); allocate_part(parts[1],1,split,nz-split,state,material,material_values,src_e,src_h,source_bytes);
  check(cudaSetDevice(0),"enable peer 0"); auto p0=cudaDeviceEnablePeerAccess(1,0); if(p0!=cudaSuccess && p0!=cudaErrorPeerAccessAlreadyEnabled) check(p0,"peer 0"); check(cudaSetDevice(1),"enable peer 1"); auto p1=cudaDeviceEnablePeerAccess(0,0); if(p1!=cudaSuccess && p1!=cudaErrorPeerAccessAlreadyEnabled) check(p1,"peer 1");
  const int blocks=(n+127)/128;
  const auto start = std::chrono::steady_clock::now();
  for(int step=0;step<steps;++step){
    check(cudaSetDevice(0),"ref E device"); update_e_kernel<true,true,true,ProfileStorage::Constant,false><<<blocks,128,3*128*sizeof(float)>>>(rh,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,rm,nullptr,re,rpe,dsrc_e,source.source_z,plane,step,nx,ny,nz,kC,kEta0,false); check(cudaDeviceSynchronize(),"ref E sync");
    launch_both(parts[0],parts[1],true,source.source_z,step,nx,ny,nz,compact_blocks,async_mode);
    if (async_mode) {
      exchange_component_plane_async(parts[0],parts[1],parts[0].e,parts[1].e,split,0);
      exchange_component_plane_async(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1);
      synchronize_parts(parts[0],parts[1]);
    } else {
      exchange_component_plane(parts[0],parts[1],parts[0].e,parts[1].e,split,0);
      exchange_component_plane(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1);
    }
    check(cudaSetDevice(0),"ref H device"); update_h_kernel<true,true,true,ProfileStorage::Constant,false><<<blocks,128,3*128*sizeof(float)>>>(re,nullptr,nullptr,nullptr,nullptr,rh,nullptr,nullptr,rh,rph,dsrc_h,source.source_z,plane,step,nx,ny,nz,kC,kEta0); check(cudaDeviceSynchronize(),"ref H sync");
    launch_both(parts[0],parts[1],false,source.source_z,step,nx,ny,nz,compact_blocks,async_mode);
    if (async_mode) {
      exchange_component_plane_async(parts[0],parts[1],parts[0].h,parts[1].h,split,0);
      exchange_component_plane_async(parts[1],parts[0],parts[1].h,parts[0].h,1,parts[0].local_nz-1);
      synchronize_parts(parts[0],parts[1]);
    } else {
      exchange_component_plane(parts[0],parts[1],parts[0].h,parts[1].h,split,0);
      exchange_component_plane(parts[1],parts[0],parts[1].h,parts[0].h,1,parts[0].local_nz-1);
    }
  }
  std::vector<float> refE(3*n),refH(3*n),gotE(3*n),gotH(3*n); check(cudaSetDevice(0),"read ref"); check(cudaMemcpy(refE.data(),re,refE.size()*sizeof(float),cudaMemcpyDeviceToHost),"read ref E"); check(cudaMemcpy(refH.data(),rh,refH.size()*sizeof(float),cudaMemcpyDeviceToHost),"read ref H"); gather(parts[0],parts[0].e,nz,gotE); gather(parts[1],parts[1].e,nz,gotE); gather(parts[0],parts[0].h,nz,gotH); gather(parts[1],parts[1].h,nz,gotH);
  const size_t no_diff = static_cast<size_t>(-1); size_t ed=no_diff,hd=no_diff;
  for(size_t i=0;i<refE.size();++i) if(std::memcmp(&refE[i],&gotE[i],sizeof(float))!=0){ed=i;break;}
  for(size_t i=0;i<refH.size();++i) if(std::memcmp(&refH[i],&gotH[i],sizeof(float))!=0){hd=i;break;}
  const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::printf("component_source_bitwise=%s E=%s H=%s steps=%d compact_blocks=%s async=%s elapsed_ms=%.3f\n",(ed==no_diff&&hd==no_diff)?"passed":"failed",ed==no_diff?"passed":"failed",hd==no_diff?"passed":"failed",steps,compact_blocks?"true":"false",async_mode?"true":"false",elapsed_ms);
  if(ed!=no_diff) std::printf("first_E_diff index=%zu ref=%.9g got=%.9g\n",ed,refE[ed],gotE[ed]);
  if(hd!=no_diff) std::printf("first_H_diff index=%zu ref=%.9g got=%.9g\n",hd,refH[hd],gotH[hd]);
  destroy(parts[0]); destroy(parts[1]); cudaFree(re);cudaFree(rh);cudaFree(rpe);cudaFree(rph);cudaFree(rm);cudaFree(dsrc_e);cudaFree(dsrc_h); return (ed!=no_diff||hd!=no_diff)?1:0;
}
