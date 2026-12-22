#include "bic_empty.cuh"
#include "time_block.cuh"

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  const int side = std::atoi(argv[1]), first = std::atoi(argv[2]), steps = std::atoi(argv[3]);
  const std::string prefix = argv[4];
  const std::string layout(argv[5]);
  const bool planes = layout != "xyz";
  if ((side != 40 && side != 80) || steps <= 0 || first < 0) return 2;
  const int area = side*side;
  const bool varying = layout == "batch";
  std::vector<float> data(6*area*(varying ? steps : 1)), field(data.size());
  std::ifstream in(prefix+".in",std::ios::binary);
  if (!in.read((char*)data.data(),data.size()*sizeof(float))) return 1;
  for (size_t q=0; q<data.size(); ++q)
    field[planes ? q/(2*area)*2*area + q%2*area + q/2%area : q] = data[q];
  float *device_e, *out, *times, *omega;
  const auto freq = bic::angular_frequencies();
  std::array<float,bic::output_floats> result{};
  CUDA_OK(cudaMalloc(&device_e,field.size()*sizeof(float)));
  CUDA_OK(cudaMemcpy(device_e,field.data(),field.size()*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_OK(cudaMalloc(&out,sizeof(result)));
  CUDA_OK(cudaMemset(out,0,sizeof(result)));
  CUDA_OK(cudaMalloc(&omega,sizeof(freq)));
  CUDA_OK(cudaMemcpy(omega,freq.data(),sizeof(freq),cudaMemcpyHostToDevice));
  CUDA_OK(cudaMalloc(&times,steps*sizeof(float)));
  const float dt = float(.99/std::sqrt(3.)*(400.e-9/side)/pillar::speed);
  bic::timestamps<<<(steps+127)/128,128>>>(times,dt,first,steps);
  CUDA_OK(cudaGetLastError());
  if (varying) {
    const int depth = side == 40 ? 32 : 24;
    // Exercise the production H update with two changing E planes. The
    // zero CPML profile and off-grid source isolate the detector reads.
    const pillar::Grid grid{side,side,2,0,steps,-1,0,400e-9/side};
    float *samples, *partial, *h, *profile;
    CUDA_OK(cudaMalloc(&h,6*area*sizeof(float)));
    CUDA_OK(cudaMemset(h,0,6*area*sizeof(float)));
    CUDA_OK(cudaMalloc(&profile,12*sizeof(float)));
    CUDA_OK(cudaMemset(profile,0,12*sizeof(float)));
    CUDA_OK(cudaMalloc(&samples,2*depth*area*sizeof(float)));
    CUDA_OK(cudaMalloc(&partial,depth*sizeof(result)));
    for (int base=0; base<steps; base+=depth) {
      const int count = std::min(depth,steps-base);
      for (int t=0; t<count; ++t) {
        const float* e = device_e+6*area*(base+t);
        const dim3 blocks(10,1,2);
        if (side == 40) time_block::update<false,40,true><<<blocks,160>>>(
            h,e,nullptr,nullptr,profile,profile,nullptr,t,grid,0,2,.5f,samples+2*area*t);
        else time_block::update<false,80,true><<<blocks,640>>>(
            h,e,nullptr,nullptr,profile,profile,nullptr,t,grid,0,2,.5f,samples+2*area*t);
        CUDA_OK(cudaGetLastError());
      }
      if (side == 40) CUDA_OK(bic::finish_batch<40>(samples,partial,out,times,omega,base,count,nullptr));
      else CUDA_OK(bic::finish_batch<80>(samples,partial,out,times,omega,base,count,nullptr));
    }
    CUDA_OK(cudaFree(h));
    CUDA_OK(cudaFree(profile));
    CUDA_OK(cudaFree(samples));
    CUDA_OK(cudaFree(partial));
  } else if (layout == "uniform") {
    float* trace;
    float2* tile;
    CUDA_OK(cudaMalloc(&trace,steps*sizeof(float)));
    CUDA_OK(cudaMalloc(&tile,steps*bic::waves*sizeof(float2)));
    for (int pol=0;pol<2;++pol) {
      float u=data[2*area*pol], v=data[2*area*pol+1];
      std::vector<float> samples(steps,(u+u+v+v)*.25f);
      CUDA_OK(cudaMemcpy(trace,samples.data(),steps*sizeof(float),cudaMemcpyHostToDevice));
      int blocks = (steps*bic::waves+127)/128;
      if (side == 40) bic::empty_phases<true><<<blocks,128>>>(trace,times,omega,tile,steps);
      else bic::empty_phases<false><<<blocks,128>>>(trace,times,omega,tile,steps);
      CUDA_OK(cudaGetLastError());
      bic::accumulate_empty<<<(bic::waves+31)/32,32>>>(tile,out,steps,pol);
      CUDA_OK(cudaGetLastError());
    }
    CUDA_OK(cudaFree(trace));
    CUDA_OK(cudaFree(tile));
  } else {
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t start, stop;
    CUDA_OK(cudaStreamCreate(&stream));
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    CUDA_OK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for (int t=0; t<steps; ++t) {
      if (layout == "g1") bic::grouped_sample<1>(device_e,out,times,omega,0,side,2,t,stream);
      else if (layout == "g3") bic::grouped_sample<3>(device_e,out,times,omega,0,side,2,t,stream);
      else if (layout == "g9") bic::grouped_sample<9>(device_e,out,times,omega,0,side,2,t,stream);
      else bic::sample(device_e,out,times,omega,0,side,2,t,planes,stream);
      CUDA_OK(cudaGetLastError());
    }
    CUDA_OK(cudaStreamEndCapture(stream,&graph));
    CUDA_OK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    const int repeats = steps >= 257 ? 100 : 1;
    for (int r=0; r<repeats; ++r) CUDA_OK(cudaGraphLaunch(exec,stream));
    CUDA_OK(cudaEventRecord(start,stream));
    for (int r=0; r<repeats; ++r) CUDA_OK(cudaGraphLaunch(exec,stream));
    CUDA_OK(cudaEventRecord(stop,stream));
    CUDA_OK(cudaEventSynchronize(stop));
    float ms;
    CUDA_OK(cudaEventElapsedTime(&ms,start,stop));
    std::printf("side=%d steps=%d mode=%s us_per_step=%.5f\n",side,steps,argv[5],ms*1000/(steps*repeats));
    CUDA_OK(cudaMemsetAsync(out,0,sizeof(result),stream));
    CUDA_OK(cudaGraphLaunch(exec,stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
    CUDA_OK(cudaEventDestroy(start));
    CUDA_OK(cudaEventDestroy(stop));
    CUDA_OK(cudaStreamDestroy(stream));
  }
  CUDA_OK(cudaMemcpy(result.data(),out,sizeof(result),cudaMemcpyDeviceToHost));
  CUDA_OK(cudaFree(device_e)); CUDA_OK(cudaFree(out)); CUDA_OK(cudaFree(omega)); CUDA_OK(cudaFree(times));
  std::ofstream o(prefix+".out",std::ios::binary), w(prefix+".omega",std::ios::binary);
  o.write((char*)result.data(),sizeof(result));
  w.write((const char*)freq.data(),sizeof(freq));
  return !o || !w;
}
