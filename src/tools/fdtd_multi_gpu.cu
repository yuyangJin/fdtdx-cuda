#include "domain_decomp.cuh"
#include "fdtdx_cuda/case_io.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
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
  float *e = nullptr, *h = nullptr, *pe = nullptr, *ph = nullptr;
  float *a = nullptr, *b = nullptr, *src_e = nullptr, *src_h = nullptr;
  int* source_step_base = nullptr;
  unsigned char* material = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t ready = nullptr;
  cudaGraphExec_t batch_graph = nullptr;
};

std::vector<float> local_field(const std::vector<float>& full, int plane, int nz,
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

std::vector<float> local_psi(const std::vector<float>& full, int plane, int nz,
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
                   const fdtdx_cuda::CaseData& state,
                   const std::vector<unsigned char>& material,
                   const std::vector<float>& materials,
                   const std::vector<float>& source_e,
                   const std::vector<float>& source_h, int source_bytes, int source_z,
                   bool zero_e, bool zero_h, bool zero_pe, bool zero_ph) {
  const int nx = state.shape.nx, ny = state.shape.ny, nz = state.shape.nz;
  const int plane = nx * ny;
  part.device = device; part.offset = offset; part.owned = owned;
  part.core_offset = core_offset; part.core_owned = core_owned; part.halo = halo;
  const int local_nz = owned + 2;
  part.local_nz = local_nz; part.plane = plane;
  const size_t field_count = static_cast<size_t>(3) * plane * local_nz;
  const size_t psi_count = static_cast<size_t>(6) * plane * local_nz;
  // Only positive-zero input arrays use memset. Any nonzero or negative-zero
  // input keeps the original host slicing and H2D copy path.
  const auto e = zero_e ? std::vector<float>() : local_field(state.E, plane, nz, offset, owned);
  const auto h = zero_h ? std::vector<float>() : local_field(state.H, plane, nz, offset, owned);
  const auto pe = zero_pe ? std::vector<float>() : local_psi(state.psi_E, plane, nz, offset, owned);
  const auto ph = zero_ph ? std::vector<float>() : local_psi(state.psi_H, plane, nz, offset, owned);
  const auto a = local_profile(state.a, plane, nz, offset, owned);
  const auto b = local_profile(state.b, plane, nz, offset, owned);
  const auto ids = local_material(material, plane, nz, offset, owned);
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
  if (zero_e) check(cudaMemset(part.e, 0, field_count*sizeof(float)), "zero E");
  else check(cudaMemcpy(part.e,e.data(),e.size()*sizeof(float),cudaMemcpyHostToDevice), "copy E");
  if (zero_h) check(cudaMemset(part.h, 0, field_count*sizeof(float)), "zero H");
  else check(cudaMemcpy(part.h,h.data(),h.size()*sizeof(float),cudaMemcpyHostToDevice), "copy H");
  if (zero_pe) check(cudaMemset(part.pe, 0, psi_count*sizeof(float)), "zero psi E");
  else check(cudaMemcpy(part.pe,pe.data(),pe.size()*sizeof(float),cudaMemcpyHostToDevice), "copy psi E");
  if (zero_ph) check(cudaMemset(part.ph, 0, psi_count*sizeof(float)), "zero psi H");
  else check(cudaMemcpy(part.ph,ph.data(),ph.size()*sizeof(float),cudaMemcpyHostToDevice), "copy psi H");
  check(cudaMemcpy(part.a,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice), "copy a");
  check(cudaMemcpy(part.b,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice), "copy b");
  check(cudaMemcpy(part.material,ids.data(),ids.size(),cudaMemcpyHostToDevice), "copy material");
  const bool source_is_local = source_bytes > 0 &&
      source_z >= offset && source_z < offset + owned;
  if (source_is_local) {
    check(cudaMalloc(&part.src_e,source_bytes), "alloc source E");
    check(cudaMalloc(&part.src_h,source_bytes), "alloc source H");
    check(cudaMemcpy(part.src_e,source_e.data(),source_bytes,cudaMemcpyHostToDevice), "copy source E");
    check(cudaMemcpy(part.src_h,source_h.data(),source_bytes,cudaMemcpyHostToDevice), "copy source H");
  }
  if (source_bytes > 0) {
    check(cudaMalloc(&part.source_step_base, sizeof(int)), "alloc source step base");
    check(cudaMemset(part.source_step_base, 0, sizeof(int)), "zero source step base");
  }
}

void launch(Part& p, bool electric, int source_z, int source_step,
            int nx, int ny, int nz, int source_plane) {
  check(cudaSetDevice(p.device), "set launch device");
  const int blocks = (p.plane * p.owned + 127) / 128;
  if (electric)
    domain_decomp::update_global_q_interleaved_z_profile<true><<<blocks,128,0,p.stream>>>(
        p.h,p.pe,p.a,p.b,p.e,p.material,p.e,p.pe,p.src_e,source_z,source_step,
        nullptr,source_plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC);
  else
    domain_decomp::update_global_q_interleaved_z_profile<false><<<blocks,128,0,p.stream>>>(
        p.e,p.ph,p.a,p.b,p.h,p.material,p.h,p.ph,p.src_h,source_z,source_step,
        nullptr,source_plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC);
  check(cudaGetLastError(), "launch field kernel");
  check(cudaEventRecord(p.ready,p.stream), "record field event");
}

void launch_graph_step(Part& p, bool electric, int local_step, int source_z,
                       int nx, int ny, int nz, int source_plane) {
  check(cudaSetDevice(p.device), "set graph launch device");
  const int blocks = (p.plane * p.owned + 127) / 128;
  if (electric)
    domain_decomp::update_global_q_interleaved_z_profile<true, true><<<blocks,128,0,p.stream>>>(
        p.h,p.pe,p.a,p.b,p.e,p.material,p.e,p.pe,p.src_e,source_z,local_step,
        p.source_step_base,source_plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC);
  else
    domain_decomp::update_global_q_interleaved_z_profile<false, true><<<blocks,128,0,p.stream>>>(
        p.e,p.ph,p.a,p.b,p.h,p.material,p.h,p.ph,p.src_h,source_z,local_step,
        p.source_step_base,source_plane,nx,ny,nz,p.offset,p.owned,p.local_nz,kC);
  check(cudaGetLastError(), "launch graph field kernel");
}

void launch_both(Part& a, Part& b, bool electric, int source_z, int source_step,
                 int nx, int ny, int nz, int source_plane) {
  // Kernel launches are asynchronous on each device stream. Enqueueing the
  // two devices sequentially avoids creating two host threads for every half
  // step while both GPUs still execute concurrently.
  launch(a,electric,source_z,source_step,nx,ny,nz,source_plane);
  launch(b,electric,source_z,source_step,nx,ny,nz,source_plane);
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
  cudaFree(p.source_step_base);
  if (p.batch_graph != nullptr) cudaGraphExecDestroy(p.batch_graph);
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
  fdtdx_cuda::CaseData state; std::string error;
  const auto case_read_start = std::chrono::steady_clock::now();
  if (!fdtdx_cuda::read_case_file_domain(case_path,state,&error)) { std::fprintf(stderr,"read case failed: %s\n",error.c_str()); return 1; }
  const double case_read_ms = std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now() - case_read_start).count();
  fdtdx_cuda::SourceData source;
  const bool has_source=!source_path.empty();
  double source_read_ms = 0.0;
  if (has_source) {
    const auto source_read_start = std::chrono::steady_clock::now();
    if (!fdtdx_cuda::read_source_file_prefix(source_path,steps,source,&error) ||
        source.shape.nx!=state.shape.nx || source.shape.ny!=state.shape.ny ||
        source.shape.nz!=state.shape.nz || steps>source.steps) {
      std::fprintf(stderr,"read source failed: %s\n",error.c_str()); return 1;
    }
    source_read_ms = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now() - source_read_start).count();
  }
  const int nx=state.shape.nx,ny=state.shape.ny,nz=state.shape.nz,plane=nx*ny,n=plane*nz;
  std::unordered_map<unsigned,int> material_map; std::vector<float> materials; std::vector<unsigned char> material(n);
  for(int q=0;q<n;++q){
    unsigned bits; std::memcpy(&bits,&state.inv_eps[q],sizeof(bits));
    auto it=material_map.find(bits);
    if(it==material_map.end()){int id=static_cast<int>(materials.size()); if(id>=256)return 1; material_map.emplace(bits,id); materials.push_back(state.inv_eps[q]); material[q]=static_cast<unsigned char>(id);}
    else material[q]=static_cast<unsigned char>(it->second);
    if(state.inv_eps[n+q]!=state.inv_eps[q] || state.inv_eps[2*n+q]!=state.inv_eps[q]){std::fprintf(stderr,"case is not isotropic\n");return 1;}
  }
  for(int comp=0;comp<6;++comp) for(int k=0;k<nz;++k){
    const float av=state.a[comp*n+k], bv=state.b[comp*n+k];
    for(int p=0;p<plane;++p) if(state.a[comp*n+p*nz+k]!=av || state.b[comp*n+p*nz+k]!=bv){std::fprintf(stderr,"profile is not z separable\n");return 1;}
  }
  int device_count=0; check(cudaGetDeviceCount(&device_count),"get device count"); if(device_count<2){std::fprintf(stderr,"requires two GPUs\n");return 3;}
  const int source_z=has_source?source.source_z:-1;
  const int source_bytes=has_source?steps*3*plane*sizeof(float):0;
  const std::vector<float> empty_source;
  const std::vector<float>& src_e=has_source?source.source_e:empty_source;
  const std::vector<float>& src_h=has_source?source.source_h:empty_source;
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
  const bool zero_e = std::all_of(state.E.begin(), state.E.end(), positive_zero);
  const bool zero_h = std::all_of(state.H.begin(), state.H.end(), positive_zero);
  const bool zero_pe = std::all_of(state.psi_E.begin(), state.psi_E.end(), positive_zero);
  const bool zero_ph = std::all_of(state.psi_H.begin(), state.psi_H.end(), positive_zero);
  std::fprintf(stderr, "initial_zero_states=E:%s H:%s psi_E:%s psi_H:%s\n",
               zero_e ? "true" : "false", zero_h ? "true" : "false",
               zero_pe ? "true" : "false", zero_ph ? "true" : "false");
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
  check(cudaSetDevice(0),"enable peer 0"); auto p0=cudaDeviceEnablePeerAccess(1,0); if(p0!=cudaSuccess&&p0!=cudaErrorPeerAccessAlreadyEnabled)check(p0,"peer 0");
  check(cudaSetDevice(1),"enable peer 1"); auto p1=cudaDeviceEnablePeerAccess(0,0); if(p1!=cudaSuccess&&p1!=cudaErrorPeerAccessAlreadyEnabled)check(p1,"peer 1");
  const double setup_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - program_start).count();
  double e_stage_ms = 0.0, h_stage_ms = 0.0;
  const auto loop_start = std::chrono::steady_clock::now();
  int* graph_source_bases = nullptr;
  if (batch_depth == 1) {
    for(int step=0;step<steps;++step){
      const auto e_start = std::chrono::steady_clock::now();
      launch_both(parts[0],parts[1],true,source_z,step,nx,ny,nz,plane);
      exchange_async(parts[0],parts[1],parts[0].e,parts[1].e,split,0);
      exchange_async(parts[1],parts[0],parts[1].e,parts[0].e,1,parts[0].local_nz-1);
      synchronize(parts[0],parts[1]);
      e_stage_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - e_start).count();
      const auto h_start = std::chrono::steady_clock::now();
      launch_both(parts[0],parts[1],false,source_z,step,nx,ny,nz,plane);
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
    const bool use_batch_graph = batch_depth > 1 && steps >= 2 * batch_depth;
    if (use_batch_graph && has_source) {
      const int batch_count = (steps + batch_depth - 1) / batch_depth;
      check(cudaHostAlloc(reinterpret_cast<void**>(&graph_source_bases),
                          static_cast<size_t>(batch_count) * sizeof(int),
                          cudaHostAllocPortable),
            "allocate graph source bases");
      for (int batch = 0; batch < batch_count; ++batch)
        graph_source_bases[batch] = batch * batch_depth;
    }
    if (use_batch_graph) {
      auto capture_batch_graph = [&](Part& p) {
        check(cudaSetDevice(p.device), "set graph capture device");
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(p.stream, cudaStreamCaptureModeThreadLocal),
              "begin domain batch graph capture");
        for (int t = 0; t < batch_depth; ++t) {
          launch_graph_step(p, true, t, source_z, nx, ny, nz, plane);
          launch_graph_step(p, false, t, source_z, nx, ny, nz, plane);
        }
        check(cudaStreamEndCapture(p.stream, &graph), "end domain batch graph capture");
        check(cudaGraphInstantiate(&p.batch_graph, graph, nullptr, nullptr, 0),
              "instantiate domain batch graph");
        check(cudaGraphDestroy(graph), "destroy domain batch graph");
      };
      // Capture is independent for each device because each partition owns a
      // different allocation and stream. No kernels execute during capture.
      capture_batch_graph(parts[0]);
      capture_batch_graph(parts[1]);
      std::fprintf(stderr, "domain_batch_graph=enabled depth=%d\n", batch_depth);
    }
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
      if (use_batch_graph && local_steps == batch_depth) {
        if (has_source) {
          for (Part& p : parts) {
            check(cudaSetDevice(p.device), "set graph source base device");
            check(cudaMemcpyAsync(p.source_step_base,
                                  &graph_source_bases[base / batch_depth], sizeof(base),
                                  cudaMemcpyHostToDevice, p.stream),
                  "copy graph source base");
          }
        }
        for (Part& p : parts) {
          check(cudaSetDevice(p.device), "set graph replay device");
          check(cudaGraphLaunch(p.batch_graph, p.stream), "launch domain batch graph");
          check(cudaEventRecord(p.ready, p.stream), "record domain graph event");
        }
      } else {
        for (int t = 0; t < local_steps; ++t) {
          const int step = base + t;
          launch_both(parts[0],parts[1],true,source_z,step,nx,ny,nz,plane);
          launch_both(parts[0],parts[1],false,source_z,step,nx,ny,nz,plane);
        }
      }
    }
  }
  // Graph launches are asynchronous host enqueue operations. Synchronize here
  // so loop_ms measures the actual propagation and halo work instead of moving
  // part of the graph execution into output preparation.
  synchronize(parts[0], parts[1]);
  if (graph_source_bases != nullptr) cudaFreeHost(graph_source_bases);
  const double loop_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - loop_start).count();
  fdtdx_cuda::CaseData output; output.shape=state.shape; output.E.resize(3*n); output.H.resize(3*n); output.psi_E.resize(6*n); output.psi_H.resize(6*n);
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
  std::printf("fdtd_multi_gpu_completed=true steps=%d grid=%dx%dx%d source=%s batch_depth=%d case_read_ms=%.3f source_read_ms=%.3f setup_ms=%.3f loop_ms=%.3f output_prepare_ms=%.3f output_write_ms=%.3f total_ms=%.3f E_stage_ms=%.3f H_stage_ms=%.3f\n",steps,nx,ny,nz,has_source?"true":"false",batch_depth,case_read_ms,source_read_ms,setup_ms,loop_ms,output_start_ms-setup_ms-loop_ms,total_ms-output_start_ms,total_ms,e_stage_ms,h_stage_ms);
  destroy(parts[0]); destroy(parts[1]); return 0;
}
