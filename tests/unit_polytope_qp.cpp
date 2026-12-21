/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Unit tests for the product-of-simplices QP, which minimises
// 1/2 lam^T H lam + g^T lam on { lam : lam_i >= 0,
// sum_{i in particle p} lam_i <= 1 }.
//
// This translation unit includes only the kernel header, not the
// solver, so it compiles in about a second and the checks below can be
// written directly against the routine instead of inferred from the
// behaviour of a whole SCF run.

#include <openorbitaloptimizer/polytope_qp.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

#define REQUIRE(cond)                                                   \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::HelperRoutines::solve_polytope_qp;

/// Feasibility and the reported model value, which every case must
/// satisfy whatever the curvature does.
template <class T>
void check_contract(const char * label, const Matrix<T> & H,
                    const Vector<T> & g, T E_orig,
                    const std::vector<size_t> & off,
                    const std::vector<size_t> & len,
                    const Vector<T> & lam, T value) {
  const T tol = T(1e3) * std::numeric_limits<T>::epsilon();
  for (Eigen::Index i = 0; i < lam.size(); ++i)
    if (lam(i) < -tol) {
      std::printf("FAIL %s: lam(%d) = %.17g is negative\n", label, (int) i,
                  (double) lam(i));
      ++failures;
    }
  for (size_t p = 0; p < off.size(); ++p) {
    T s = T(0);
    for (size_t i = off[p]; i < off[p] + len[p]; ++i)
      s += lam((Eigen::Index) i);
    if (s > T(1) + tol) {
      std::printf("FAIL %s: particle %zu sum = %.17g exceeds one\n", label, p,
                  (double) s);
      ++failures;
    }
  }
  const T expect =
      E_orig + g.dot(lam) + T(0.5) * (lam.transpose() * H * lam).value();
  if (std::abs(value - expect) > T(1e3) * tol * (T(1) + std::abs(expect))) {
    std::printf("FAIL %s: value %.17g != model %.17g\n", label, (double) value,
                (double) expect);
    ++failures;
  }
}

/// A positive-definite problem whose unconstrained minimum lies inside
/// the polytope: the solver has to find it exactly.
template <class T>
void check_interior_minimum(const char * label) {
  Matrix<T> H(2, 2);
  H << T(4), T(1), T(1), T(3);
  Vector<T> g(2);
  g << T(-0.6), T(-0.4);
  const std::vector<size_t> off{0}, len{2};
  auto [lam, value] = solve_polytope_qp<T>(H, g, T(0), off, len);
  // Solved by hand rather than through an Eigen decomposition, so the
  // reference does not depend on the same library the routine uses --
  // and so this translation unit stays cheap to compile.
  const T det = H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0);
  Vector<T> exact(2);
  exact(0) = (-g(0) * H(1, 1) + g(1) * H(0, 1)) / det;
  exact(1) = (-g(1) * H(0, 0) + g(0) * H(1, 0)) / det;
  check_contract<T>(label, H, g, T(0), off, len, lam, value);
  std::printf("  %-22s interior: lam = (%.6f, %.6f), exact = (%.6f, %.6f)\n",
              label, (double) lam(0), (double) lam(1), (double) exact(0),
              (double) exact(1));
  // Inside the polytope, so no constraint should be active.
  REQUIRE(exact(0) > T(0) && exact(1) > T(0) && exact.sum() < T(1));
  REQUIRE((lam - exact).norm() <= T(1e-5) * (T(1) + exact.norm()));
}

/// The unconstrained minimum is far outside, so the answer sits on the
/// sum-cap face and the free coordinates must satisfy stationarity
/// along that face.
template <class T>
void check_capped_minimum(const char * label) {
  Matrix<T> H(2, 2);
  H << T(2), T(0), T(0), T(2);
  Vector<T> g(2);
  g << T(-10), T(-10);
  const std::vector<size_t> off{0}, len{2};
  auto [lam, value] = solve_polytope_qp<T>(H, g, T(1.5), off, len);
  check_contract<T>(label, H, g, T(1.5), off, len, lam, value);
  std::printf("  %-22s capped:   lam = (%.6f, %.6f), sum = %.6f\n", label,
              (double) lam(0), (double) lam(1), (double) lam.sum());
  // Symmetric problem pushed hard outward: the cap binds and is shared.
  REQUIRE(std::abs(lam.sum() - T(1)) <= T(1e-5));
  REQUIRE(std::abs(lam(0) - lam(1)) <= T(1e-5));
}

/// Negative curvature. The model has no interior minimum at all, so the
/// only requirement is that the step stays in the polytope and the
/// reported value matches the model there.
template <class T>
void check_negative_curvature(const char * label) {
  Matrix<T> H(3, 3);
  H << T(-2), T(0.5), T(0), T(0.5), T(-1), T(0.25), T(0), T(0.25), T(-3);
  Vector<T> g(3);
  g << T(-0.1), T(0.2), T(-0.05);
  const std::vector<size_t> off{0}, len{3};
  auto [lam, value] = solve_polytope_qp<T>(H, g, T(-7.25), off, len);
  check_contract<T>(label, H, g, T(-7.25), off, len, lam, value);
  std::printf("  %-22s negative: lam = (%.6f, %.6f, %.6f), sum = %.6f\n", label,
              (double) lam(0), (double) lam(1), (double) lam(2),
              (double) lam.sum());
  REQUIRE(lam.allFinite());
}

/// Two particles, each with its own sum cap: the caps must bind
/// independently rather than as one joint constraint.
template <class T>
void check_two_particles(const char * label) {
  Matrix<T> H = Matrix<T>::Identity(4, 4) * T(2);
  Vector<T> g(4);
  g << T(-8), T(-8), T(-0.1), T(0);
  const std::vector<size_t> off{0, 2}, len{2, 2};
  auto [lam, value] = solve_polytope_qp<T>(H, g, T(0), off, len);
  check_contract<T>(label, H, g, T(0), off, len, lam, value);
  const T s0 = lam(0) + lam(1), s1 = lam(2) + lam(3);
  std::printf("  %-22s two parts: sums = (%.6f, %.6f)\n", label, (double) s0,
              (double) s1);
  // The first particle is driven onto its cap, the second is not: a
  // single joint cap would have starved it.
  REQUIRE(std::abs(s0 - T(1)) <= T(1e-5));
  REQUIRE(s1 < T(1) - T(1e-3));
  REQUIRE(lam(2) > T(0));
}

/// A zero-dimensional polytope: no axes at all.
template <class T>
void check_empty(const char * label) {
  Matrix<T> H(0, 0);
  Vector<T> g(0);
  auto [lam, value] = solve_polytope_qp<T>(H, g, T(3.5), {}, {});
  std::printf("  %-22s empty:    size = %d, value = %.6f\n", label,
              (int) lam.size(), (double) value);
  REQUIRE(lam.size() == 0);
  REQUIRE(std::abs(value - T(3.5)) <= T(1e-6));
}

template <class T>
void run_all(const char * label) {
  check_interior_minimum<T>(label);
  check_capped_minimum<T>(label);
  check_negative_curvature<T>(label);
  check_two_particles<T>(label);
  check_empty<T>(label);
}

} // namespace

int main() {
  std::printf("Running product-of-simplices QP unit tests\n");
  run_all<double>("double");
  run_all<float>("float");
  if (failures) {
    std::printf("%d QP check(s) failed\n", failures);
    return 1;
  }
  std::printf("All product-of-simplices QP checks passed\n");
  return 0;
}
