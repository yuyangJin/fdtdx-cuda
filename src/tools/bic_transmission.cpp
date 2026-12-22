#include "fdtdx_cuda/bic_transmission.hpp"

using fdtdx_cuda::Spectrum;

namespace {
bool read_spectrum(const char* path, Spectrum& values) {
  std::ifstream in(path,std::ios::binary);
  return in.read(reinterpret_cast<char*>(values.data()),sizeof(values))
      && in.peek() == std::char_traits<char>::eof() && !in.bad();
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 5 || (std::string(argv[3]) != "x" && std::string(argv[3]) != "y")) {
    std::cerr << "usage: bic_transmission bars.phasor empty.phasor x|y output.csv\n";
    return 1;
  }
  Spectrum bars{}, empty{};
  if (!read_spectrum(argv[1],bars) || !read_spectrum(argv[2],empty)) {
    std::cerr << "expected two spectra of 351 pairs of complex64 values\n";
    return 1;
  }
  return fdtdx_cuda::write_transmission(bars,empty,argv[3][0],argv[4]);
}
