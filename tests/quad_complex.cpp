#include <openorbitaloptimizer/quad_support.hpp>
#include <openorbitaloptimizer/scfsolver.hpp>
#include "settings_api_check.hpp"

#include <complex>
#include <cstdio>
#include <sstream>
#include <string>

template class OpenOrbitalOptimizer::SCFSolver<std::complex<_Float128>, _Float128>;

int main(void) {
  // Force instantiation of the settings-facade member templates,
  // which explicit class instantiation does not cover.
  auto * p = &OpenOrbitalOptimizer::SettingsApiCheck::check<std::complex<_Float128>,_Float128>;
  (void) p;

  // Printing the scalar this instantiation is built on. Streaming a
  // std::complex<_Float128> resolves differently from streaming a bare
  // _Float128 -- libstdc++ inserts the components from inside namespace
  // std, where the global insertion operator is not visible -- so it
  // needs its own overload and its own check. This one is a compile-time
  // check above all: without that overload the insertion below is
  // ambiguous and the file does not build.
  std::ostringstream os;
  os << std::complex<_Float128>(1.5f128, -2.25f128);
  if(os.str() != "(1.5,-2.25)") {
    std::printf("FAIL: complex<_Float128> printed as %s, expected (1.5,-2.25)\n",
                os.str().c_str());
    return 1;
  }
  return 0;
}
