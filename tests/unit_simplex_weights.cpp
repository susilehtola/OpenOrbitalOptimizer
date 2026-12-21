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

#include <cmath>
#include <cstdio>
#include <limits>

#include "test_common.hpp"

namespace {


using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::HelperRoutines::aediis_weights;
using OpenOrbitalOptimizer::HelperRoutines::AEDIISExit;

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

/// One entry: nothing to optimise, and the routine says so rather than
/// running a minimisation over a one-dimensional simplex.
template <class T>
void check_trivial(const char * label) {
  Vector<T> b(1);
  b << T(-1.5);
  Matrix<T> A(1, 1);
  A << T(2);
  const auto r = aediis_weights<T>(b, A);
  std::printf("  %-16s trivial: w = %.6f, exit = %d\n", label,
              (double) r.weights(0), (int) r.exit);
  REQUIRE(r.exit == AEDIISExit::trivial);
  REQUIRE(r.weights.size() == 1);
  REQUIRE(std::abs(r.weights(0) - T(1)) <= T(1e-6));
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
  check_simplex<T>("interior", r.weights);
  std::printf("  %-16s interior: w = (%.6f, %.6f, %.6f), exit = %d\n", label,
              (double) r.weights(0), (double) r.weights(1),
              (double) r.weights(2), (int) r.exit);
  REQUIRE(r.exit == AEDIISExit::converged);
  for (Eigen::Index i = 0; i < n; ++i) REQUIRE(r.weights(i) > T(0));
  // Stationarity, not just positivity. With no bound active the
  // gradient A w + b has to be constant across the coordinates -- that
  // constant is the multiplier on the sum -- so its spread about its own
  // mean is what measures convergence. Checking positivity alone would
  // accept the (1/3, 1/3, 1/3) starting guess.
  const Vector<T> grad = A * r.weights + b;
  const T spread = (grad.array() - grad.mean()).matrix().norm();
  std::printf("  %-16s interior: gradient spread = %.3e\n", label,
              (double) spread);
  // The routine stops on a change in the objective below 1e-8, and near
  // a minimum that change goes as the square of the step, so a gradient
  // spread of order 1e-4 is what convergence buys -- in float as in
  // double, the criterion being absolute rather than precision-scaled.
  // The starting guess of equal weights has a spread of 0.3 here, so
  // this still tells the two apart by a factor of a few hundred.
  REQUIRE(spread <= T(1e-3) * (T(1) + grad.cwiseAbs().maxCoeff()));
}

/// No entries at all. The restart branch reads x(0), so an empty input
/// has to be turned away before it gets there.
template <class T>
void check_empty(const char * label) {
  Vector<T> b(0);
  Matrix<T> A(0, 0);
  const auto r = aediis_weights<T>(b, A);
  std::printf("  %-16s empty:    size = %d, exit = %d\n", label,
              (int) r.weights.size(), (int) r.exit);
  REQUIRE(r.weights.size() == 0);
  REQUIRE(r.exit == AEDIISExit::trivial);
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
  check_simplex<T>("corner", r.weights);
  std::printf("  %-16s corner:   w(0) = %.6f, rest sums to %.3e\n", label,
              (double) r.weights(0),
              (double) (r.weights.sum() - r.weights(0)));
  REQUIRE(r.weights(0) > T(0.9));
}

/// A singular quadratic form. The step formula divides by
/// d^T A d, so a direction in the nullspace makes it non-finite; the
/// routine has to reject that step rather than take it.
template <class T>
void check_singular(const char * label) {
  const Eigen::Index n = 3;
  Matrix<T> A = Matrix<T>::Zero(n, n);
  Vector<T> b(n);
  b << T(-1), T(-1), T(-1);
  const auto r = aediis_weights<T>(b, A);
  check_simplex<T>("singular", r.weights);
  std::printf("  %-16s singular: w = (%.6f, %.6f, %.6f)\n", label,
              (double) r.weights(0), (double) r.weights(1),
              (double) r.weights(2));
  REQUIRE(r.weights.allFinite());
}

/// The documented edge case: a zero-norm last matrix leaves the first
/// weight at zero, and the routine restarts from that corner.
template <class T>
void check_zero_first_weight(const char * label) {
  const Eigen::Index n = 4;
  Matrix<T> A = Matrix<T>::Identity(n, n) * T(1e-14);
  Vector<T> b(n);
  b << T(10), T(-1), T(-2), T(-3);
  const auto r = aediis_weights<T>(b, A);
  check_simplex<T>("zero-first", r.weights);
  std::printf("  %-16s zero-first: w(0) = %.6f, sum = %.6f\n", label,
              (double) r.weights(0), (double) r.weights.sum());
  REQUIRE(r.weights.allFinite());
}

template <class T>
void run_all(const char * label) {
  check_trivial<T>(label);
  check_empty<T>(label);
  check_interior<T>(label);
  check_corner<T>(label);
  check_singular<T>(label);
  check_zero_first_weight<T>(label);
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
