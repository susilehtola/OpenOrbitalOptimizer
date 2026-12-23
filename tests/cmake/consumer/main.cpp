/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// One of the small headers: enough to show that the include path, Eigen
// and the language standard reach a consumer, without compiling the solver.
#include <openorbitaloptimizer/occupation_newton.hpp>

// The consumer asks for C++20 and the library for at least C++17, so
// anything older than C++20 here means the consumer was overridden.
#ifdef _MSVC_LANG
static_assert(_MSVC_LANG >= 202002L, "the consumer's C++ standard was overridden");
#else
static_assert(__cplusplus >= 202002L, "the consumer's C++ standard was overridden");
#endif

int main() {
  using namespace OpenOrbitalOptimizer;
  Matrix<double> H = Matrix<double>::Identity(2, 2);
  const Vector<double> step = Vector<double>::Ones(2);
  return HelperRoutines::symmetric_rank_one_update(H, step, Vector<double>(2 * step)) ? 0 : 1;
}
