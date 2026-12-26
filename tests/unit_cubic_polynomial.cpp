/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Unit tests for the extrema of the cubic polynomials that the line
// searches fit to energies and slopes.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "test_common.hpp"

namespace {

using OpenOrbitalOptimizer::HelperRoutines::cubic_polynomial_zeros;

/// The derivative with the given zeros, scaled by a constant.
template <class T>
void check_zeros(const char * label, T first, T second, T scale) {
  const T a3 = scale / T(3), a2 = -scale * (first + second) / T(2),
    a1 = scale * first * second;
  auto zeros = cubic_polynomial_zeros<T>(T(1), a1, a2, a3);
  if (std::abs(zeros.first - first) > std::abs(zeros.second - first))
    std::swap(zeros.first, zeros.second);
  std::printf("  %-6s zeros %.3e and %.3e, scale %.0e: %.6e and %.6e\n",
              label, (double) first, (double) second, (double) scale,
              (double) zeros.first, (double) zeros.second);
  const T tol = T(20) * std::numeric_limits<T>::epsilon();
  REQUIRE(std::abs(zeros.first - first) <= tol * std::abs(first));
  REQUIRE(std::abs(zeros.second - second) <= tol * std::abs(second));
}

template <class T>
void check_type(const char * label) {
  for (T scale : {T(1), T(-1), T(1e-17), T(1e12)}) {
    check_zeros<T>(label, T(0.5), T(3), scale);
    check_zeros<T>(label, T(-0.5), T(0.25), scale);
    // A nearly quadratic polynomial has one zero far away
    check_zeros<T>(label, T(0.3), T(1e9), scale);
    check_zeros<T>(label, T(0.3), T(-1e9), scale);
    check_zeros<T>(label, T(5e-10), T(-6e8), scale);
  }
  // Quadratic and linear polynomials
  for (T scale : {T(1), T(1e-17)}) {
    const auto zeros =
      cubic_polynomial_zeros<T>(T(0), -scale, scale, T(0));
    REQUIRE(zeros.first == T(0.5) && zeros.second == T(0.5));
  }
  for (T a1 : {T(0), T(1)}) {
    bool thrown = false;
    try {
      cubic_polynomial_zeros<T>(T(0), a1, T(0), T(0));
    } catch (const std::logic_error &) {
      thrown = true;
    }
    REQUIRE(thrown);
  }
  // Zeros that are not real, and a double zero at the origin
  bool thrown = false;
  try {
    cubic_polynomial_zeros<T>(T(0), T(1), T(0), T(1));
  } catch (const std::logic_error &) {
    thrown = true;
  }
  REQUIRE(thrown);
  const auto zeros = cubic_polynomial_zeros<T>(T(0), T(0), T(0), T(1));
  REQUIRE(zeros.first == T(0) && zeros.second == T(0));
}

} // namespace

int main() {
  std::printf("Running cubic polynomial unit tests\n");
  check_type<double>("double");
  check_type<float>("float");
  if (ooo_test::failures) {
    std::printf("%d cubic polynomial check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All cubic polynomial checks passed\n");
  return 0;
}
