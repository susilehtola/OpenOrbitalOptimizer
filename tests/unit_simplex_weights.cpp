/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Unit tests for the A/EDIIS weight minimisation, which minimises
// 1/2 x^T A x + b^T x over the probability simplex.
//
// The solver-level test for this reads the weights back out of a
// verbosity-10 log, because the routine used to be a private method
// and a whole SCF run was the only way to reach it. These checks call
// it directly, so the simplex property is asserted on the returned
// vector rather than on a parsed line, and degenerate inputs can be
// constructed on purpose instead of waited for.

#include <openorbitaloptimizer/simplex_weights.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#include "test_common.hpp"

namespace {


using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::HelperRoutines::aediis_weights;

/// Every result has to be a probability vector, whatever the input.
template <class T>
void check_simplex(const char * what, const Vector<T> & w) {
  const T tol = T(1e3) * std::numeric_limits<T>::epsilon();
  T sum = T(0);
  T worst = T(0);
  for (Eigen::Index i = 0; i < w.size(); ++i) {
    sum += w(i);
    if (w(i) < worst) worst = w(i);
  }
  if (worst < -tol) {
    std::printf("FAIL %s: most negative weight %.17g\n", what,
                (double) worst);
    ++ooo_test::failures;
  }
  if (std::abs(sum - T(1)) > T(1e4) * tol) {
    std::printf("FAIL %s: weights sum to %.17g\n", what, (double) sum);
    ++ooo_test::failures;
  }
  REQUIRE(w.allFinite());
}

/// One entry gets all the weight.
template <class T>
void check_trivial(const char * label) {
  Vector<T> b(1);
  b << T(-1.5);
  Matrix<T> A(1, 1);
  A << T(2);
  const auto r = aediis_weights<T>(b, A);
  std::printf("  %-16s trivial: w = %.6f\n", label, (double) r(0));
  REQUIRE(r.size() == 1);
  REQUIRE(std::abs(r(0) - T(1)) <= T(1e-6));
}

/// A positive-definite form whose minimum is interior: the weights
/// should be the stationary point of the simplex-restricted problem,
/// which here is strictly inside.
template <class T>
void check_interior(const char * label) {
  const Eigen::Index n = 3;
  Matrix<T> A(n, n);
  A << T(2.0), T(0.3), T(0.1),
       T(0.3), T(2.5), T(0.2),
       T(0.1), T(0.2), T(3.0);
  Vector<T> b(n);
  b << T(-1.0), T(-1.1), T(-0.9);
  const auto r = aediis_weights<T>(b, A);
  check_simplex<T>("interior", r);
  std::printf("  %-16s interior: w = (%.6f, %.6f, %.6f)\n", label,
              (double) r(0), (double) r(1),
              (double) r(2));
  for (Eigen::Index i = 0; i < n; ++i) REQUIRE(r(i) > T(0));
  // Stationarity, not just positivity. With no bound active the
  // gradient A w + b has to be constant across the coordinates -- that
  // constant is the multiplier on the sum -- so its spread about its own
  // mean is what measures convergence. Checking positivity alone would
  // accept the (1/3, 1/3, 1/3) starting guess.
  const Vector<T> grad = A * r + b;
  const T spread = (grad.array() - grad.mean()).matrix().norm();
  std::printf("  %-16s interior: gradient spread = %.3e\n", label,
              (double) spread);
  REQUIRE(spread <= T(100) * std::numeric_limits<T>::epsilon());
}

/// No entries at all.
template <class T>
void check_empty(const char * label) {
  Vector<T> b(0);
  Matrix<T> A(0, 0);
  const auto r = aediis_weights<T>(b, A);
  std::printf("  %-16s empty:    size = %d\n", label,
              (int) r.size());
  REQUIRE(r.size() == 0);
}

/// A form that drives the solution hard into one corner. This is the
/// shape that pushes coordinates to zero and steps past them, which is
/// what the simplex check exists for.
template <class T>
void check_corner(const char * label) {
  const Eigen::Index n = 5;
  Matrix<T> A = Matrix<T>::Identity(n, n);
  for (Eigen::Index i = 0; i < n; ++i)
    for (Eigen::Index j = 0; j < n; ++j)
      if (i != j) A(i, j) = T(0.05);
  Vector<T> b(n);
  b << T(-20), T(5), T(6), T(7), T(8);
  const auto r = aediis_weights<T>(b, A);
  check_simplex<T>("corner", r);
  std::printf("  %-16s corner:   w(0) = %.6f, rest sums to %.3e\n", label,
              (double) r(0),
              (double) (r.sum() - r(0)));
  REQUIRE(r(0) > T(0.9));
}

/// A singular quadratic form, where every point is a minimum.
template <class T>
void check_singular(const char * label) {
  const Eigen::Index n = 3;
  Matrix<T> A = Matrix<T>::Zero(n, n);
  Vector<T> b(n);
  b << T(-1), T(-1), T(-1);
  const auto r = aediis_weights<T>(b, A);
  check_simplex<T>("singular", r);
  std::printf("  %-16s singular: w = (%.6f, %.6f, %.6f)\n", label,
              (double) r(0), (double) r(1),
              (double) r(2));
  REQUIRE(r.allFinite());
}

/// The first entry is by far the worst and gets no weight.
template <class T>
void check_zero_first_weight(const char * label) {
  const Eigen::Index n = 4;
  Matrix<T> A = Matrix<T>::Identity(n, n) * T(1e-14);
  Vector<T> b(n);
  b << T(10), T(-1), T(-2), T(-3);
  const auto r = aediis_weights<T>(b, A);
  check_simplex<T>("zero-first", r);
  std::printf("  %-16s zero-first: w(0) = %.6f, sum = %.6f\n", label,
              (double) r(0), (double) r.sum());
  REQUIRE(r(3) > T(0.99));
}

template <class T>
T value(const Vector<T> & b, const Matrix<T> & A, const Vector<T> & x) {
  return x.dot(A * x) / T(2) + b.dot(x);
}

/// The minimum mixes two entries and leaves out the first one.
template <class T>
void check_first_weight_vanishes(const char * label) {
  Vector<T> b(3);
  b << T(5), T(-1), T(-0.9);
  Matrix<T> A = Matrix<T>::Zero(3, 3);
  A(1, 1) = A(2, 2) = T(2);
  const Vector<T> w = aediis_weights<T>(b, A);
  check_simplex<T>("first weight vanishes", w);
  std::printf("  %-16s no first: w = (%.6f, %.6f, %.6f)\n", label,
              (double) w(0), (double) w(1), (double) w(2));
  REQUIRE(std::abs(w(1) - T(0.525)) < T(1e-5));
  REQUIRE(std::abs(w(2) - T(0.475)) < T(1e-5));
}

/// Total energies as the linear term. Their common part does not change
/// the weights, but is much larger than the differences.
template <class T>
void check_total_energies(const char * label) {
  Vector<T> b(2);
  b << T(-5000), T(-4999.99);
  // The energies as rounded in T
  const T gap = b(1) - b(0);
  Matrix<T> A = Matrix<T>::Zero(2, 2);
  A(0, 1) = A(1, 0) = T(-0.04);
  const T expected = T(0.5) - gap / (T(4) * T(0.02));
  const Vector<T> w = aediis_weights<T>(b, A);
  std::printf("  %-16s energies: w(1) = %.6f, expected %.6f\n", label,
              (double) w(1), (double) expected);
  REQUIRE(std::abs(w(1) - expected) < T(1e-5));
}

/// Indefinite forms, as EDIIS makes them, against a fine grid.
template <class T>
void check_indefinite(const char * label) {
  double worst = 0.0;
  for (int seed = 1; seed <= 200; ++seed) {
    Vector<T> b(3);
    Matrix<T> A(3, 3);
    for (int i = 0; i < 3; ++i) {
      b(i) = T(std::sin(seed * (i + 1.0)));
      for (int j = 0; j <= i; ++j)
        A(i, j) = A(j, i) = T(4.0 * std::cos(seed * (3.0 * i + j + 1.7)));
    }
    const Vector<T> w = aediis_weights<T>(b, A);
    check_simplex<T>("indefinite", w);
    const T found = value<T>(b, A, w);
    const int n = 60;
    for (int i = 0; i <= n; ++i)
      for (int j = 0; i + j <= n; ++j) {
        Vector<T> x(3);
        x << T(i) / T(n), T(j) / T(n), T(n - i - j) / T(n);
        worst = std::max(worst, double(found - value<T>(b, A, x)));
      }
  }
  std::printf("  %-16s indefinite: at most %.3e above the grid\n", label,
              worst);
  REQUIRE(worst <= 100 * double(std::numeric_limits<T>::epsilon()));
}

template <class T>
void run_all(const char * label) {
  check_trivial<T>(label);
  check_empty<T>(label);
  check_interior<T>(label);
  check_corner<T>(label);
  check_singular<T>(label);
  check_zero_first_weight<T>(label);
  check_first_weight_vanishes<T>(label);
  check_total_energies<T>(label);
  check_indefinite<T>(label);
}

} // namespace

int main() {
  std::printf("Running A/EDIIS simplex weight unit tests\n");
  run_all<double>("double");
  run_all<float>("float");
  if (ooo_test::failures) {
    std::printf("%d simplex weight check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All A/EDIIS simplex weight checks passed\n");
  return 0;
}
