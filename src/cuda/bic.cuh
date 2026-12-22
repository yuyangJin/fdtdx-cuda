#pragma once

#include "pillar.cuh"
#include <stdexcept>

// HOLO quasi-BIC cell. The two bars have opposite rotations about their
// centers. Dimensions are in nm. A zero width gives the empty reference.
namespace bic {
// 2 ps at the same Courant factor as the single pillar. Moving the top
// interface down by 300 nm also moves the plane source by 30 or 60 cells.
constexpr pillar::Grid small{40,40,270,50,104900,188,96,10e-9};
constexpr pillar::Grid medium{80,80,540,100,209800,377,191,5e-9};
constexpr double wavelength = 632e-9;
struct Bars {
  double width, length, cosine, sine;
};

inline Bars make_bars(double tilt_deg = 12., double width = 140., double length = 320.) {
  if (!std::isfinite(tilt_deg) || !std::isfinite(width) || !std::isfinite(length)
      || width < 0 || length < 0)
    throw std::invalid_argument("invalid bar dimensions or tilt");
  const double angle = tilt_deg * (pillar::pi / 180.);
  return {width, length, std::cos(angle), std::sin(angle)};
}

// One thread counts the union of both bars in one pixel. A rotated
// rectangle is not separable into x and y coverage counts.
__global__ void coverage(unsigned char* counts, int side, Bars bars) {
  const int p = blockIdx.x*blockDim.x + threadIdx.x;
  if (p >= side*side) return;
  if (bars.width == 0 || bars.length == 0) {
    counts[p] = 0;
    return;
  }
  constexpr int ss = pillar::Rectangle::samples;
  constexpr double period = pillar::Rectangle::period_nm;
  const int total = side*ss;
  const double pitch = period/total;
  int count = 0;
  for (int ix = 0; ix < ss; ++ix) {
    const double x = (p/side*ss + ix + .5 - total/2.)*pitch;
    for (int iy = 0; iy < ss; ++iy) {
      const double y = (p%side*ss + iy + .5 - total/2.)*pitch;
      bool inside = false;
      for (int sign = 1; sign >= -1; sign -= 2) {
        const double dx = x + sign*period/4.;
        const double u = dx*bars.cosine + y*(sign*bars.sine);
        const double v = -dx*(sign*bars.sine) + y*bars.cosine;
        inside |= fabs(u) <= bars.width/2. && fabs(v) <= bars.length/2.;
      }
      count += inside;
    }
  }
  counts[p] = count;
}

// 500 nm PML + 700 nm substrate + 300 nm bars + 700 nm air + 500 nm PML.
// The substrate extends through the lower PML. Both orderings use the
// same material table as the pillar case.
template<bool Planes>
__global__ void material(unsigned char* ids, const unsigned char* counts, int side) {
  const int q = blockIdx.x*blockDim.x + threadIdx.x;
  const int area = side*side, nz = 27*side/4;
  if (q >= area*nz) return;
  const int z = Planes ? q/area : q%nz;
  const int p = Planes ? q%area : q/nz;
  ids[q] = z < 3*side ? pillar::Rectangle::substrate :
           z < 15*side/4 ? counts[p] : 0;
}

// The caller owns side*side bytes of workspace and side*side*(27*side/4)
// bytes of material IDs. Both launches run on the simulation stream.
inline cudaError_t build_material(unsigned char* ids, unsigned char* workspace,
                                  int side, Bars bars, bool planes, cudaStream_t stream) {
  if (!ids || !workspace || (side != 40 && side != 80)) return cudaErrorInvalidValue;
  const int area = side*side, n = area*(27*side/4);
  coverage<<<(area+127)/128,128,0,stream>>>(workspace,side,bars);
  if (auto rc = cudaGetLastError(); rc != cudaSuccess) return rc;
  if (planes) material<true><<<(n+255)/256,256,0,stream>>>(ids,workspace,side);
  else material<false><<<(n+255)/256,256,0,stream>>>(ids,workspace,side);
  return cudaGetLastError();
}
} // namespace bic
