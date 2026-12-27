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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "test_common.hpp"

namespace {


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
      ++ooo_test::failures;
    }
  for (size_t p = 0; p < off.size(); ++p) {
    T s = T(0);
    for (size_t i = off[p]; i < off[p] + len[p]; ++i)
      s += lam((Eigen::Index) i);
    if (s > T(1) + tol) {
      std::printf("FAIL %s: particle %zu sum = %.17g exceeds one\n", label, p,
                  (double) s);
      ++ooo_test::failures;
    }
  }
  const T expect =
      E_orig + g.dot(lam) + T(0.5) * (lam.transpose() * H * lam).value();
  if (std::abs(value - expect) > T(1e3) * tol * (T(1) + std::abs(expect))) {
    std::printf("FAIL %s: value %.17g != model %.17g\n", label, (double) value,
                (double) expect);
    ++ooo_test::failures;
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

/// Zero for a point that satisfies the optimality conditions: how much
/// the linearised model could still fall over the polytope.
template <class T>
T optimality_gap(const Matrix<T> & H, const Vector<T> & g,
                 const std::vector<size_t> & off,
                 const std::vector<size_t> & len, const Vector<T> & lam) {
  const Vector<T> grad = g + H * lam;
  T gap = grad.dot(lam);
  for (size_t p = 0; p < off.size(); ++p)
    gap -= std::min(T(0), grad.segment(off[p], len[p]).minCoeff());
  return gap;
}

/// Directions without curvature: the model is linear along them, so the
/// minimum sits on the boundary and has to be reached.
template <class T>
void check_zero_curvature(const char * label) {
  const T tol = T(1e3) * std::numeric_limits<T>::epsilon();
  const auto check = [&](const Matrix<T> & H, const Vector<T> & g,
                         const std::vector<size_t> & off,
                         const std::vector<size_t> & len, T expected) {
    auto [lam, value] = solve_polytope_qp<T>(H, g, T(0), off, len);
    check_contract<T>(label, H, g, T(0), off, len, lam, value);
    REQUIRE(optimality_gap<T>(H, g, off, len, lam) <= tol);
    REQUIRE(std::abs(value - expected) <= tol);
  };

  // No curvature at all: one axis, and two particles with two axes each.
  Vector<T> g1(1);
  g1 << T(-2.5);
  check(Matrix<T>::Zero(1, 1), g1, {0}, {1}, T(-2.5));
  Vector<T> g4(4);
  g4 << T(-0.5), T(-1), T(0.25), T(-2);
  check(Matrix<T>::Zero(4, 4), g4, {0, 2}, {2, 2}, T(-3));

  // Curvature along the first axis only. The Newton step for both is
  // finite and descends, but says nothing about the second axis.
  Matrix<T> H(2, 2);
  H << T(4), T(0), T(0), T(0);
  Vector<T> g2(2);
  g2 << T(-2), T(-0.5);
  check(H, g2, {0, 1}, {1, 1}, T(-1));

  // Integer matrices of rank one or two, where the QR meets exact zeros.
  int cases = 0;
  for (int code = 0; code < 729; ++code) {
    Matrix<T> B(3, 2);
    for (int k = 0, c = code; k < 6; ++k, c /= 3)
      B(k / 2, k % 2) = T(c % 3 - 1);
    const Matrix<T> Hs = B * B.transpose();
    for (int slope = 0; slope < 27; ++slope) {
      Vector<T> g(3);
      g << T(slope % 3 - 2), T(slope / 3 % 3 - 1), T(slope / 9 - 1);
      for (const auto & len : {std::vector<size_t>{3},
                               std::vector<size_t>{1, 2}}) {
        const std::vector<size_t> off =
            len.size() == 1 ? std::vector<size_t>{0}
                            : std::vector<size_t>{0, 1};
        auto [lam, value] = solve_polytope_qp<T>(Hs, g, T(0), off, len);
        check_contract<T>(label, Hs, g, T(0), off, len, lam, value);
        if (!(optimality_gap<T>(Hs, g, off, len, lam) <= tol)) ++cases;
      }
    }
  }
  if (cases) std::printf("  %s: %d of 39366 short of the minimum\n", label, cases);
  REQUIRE(cases == 0);
}

/// The unit of energy must not matter: H and g scaled together have the
/// same minimiser, and a capped sum has to stay capped however large or
/// small H is next to it.
template <class T>
void check_energy_scale(const char * label) {
  const T tol = T(1e3) * std::numeric_limits<T>::epsilon();
  int short_of_minimum = 0, outside = 0;
  const auto check = [&](const Matrix<T> & H, const Vector<T> & g,
                         const std::vector<size_t> & off,
                         const std::vector<size_t> & len) {
    const Vector<T> lam = solve_polytope_qp<T>(H, g, T(0), off, len).first;
    T excess = -lam.minCoeff();
    for (size_t p = 0; p < off.size(); ++p)
      excess = std::max(excess, lam.segment(off[p], len[p]).sum() - T(1));
    if (!(excess <= tol)) ++outside;
    const T unit = g.cwiseAbs().maxCoeff() + H.cwiseAbs().maxCoeff();
    if (!(optimality_gap<T>(H, g, off, len, lam) <= tol * unit))
      ++short_of_minimum;
    return lam;
  };

  for (const double unit : {1e-8, 1e-4, 1.0, 1e3, 1e7, 1e12}) {
    // The cap binds, and the minimum on it is at (5/6, 1/6).
    Vector<T> g2(2);
    g2 << T(-2 * unit), T(-4 * unit / 3);
    const Vector<T> lam =
        check(T(unit) * Matrix<T>::Identity(2, 2), g2, {0}, {2});
    REQUIRE(std::abs(lam(0) - T(5) / T(6)) <= tol);
    REQUIRE(std::abs(lam(1) - T(1) / T(6)) <= tol);

    // Rank one, two and full, with no element exactly zero.
    for (int c = 0; c < 200; ++c)
      for (const int rank : {1, 2, 4}) {
        Matrix<T> B(4, rank);
        Vector<T> g(4);
        for (int i = 0; i < 4; ++i) {
          g(i) = T(unit * std::cos(1.0 + 7.0 * c + 3.0 * i));
          for (int k = 0; k < rank; ++k)
            B(i, k) = T(std::sin(1.0 + 5.0 * c + 2.0 * i + 11.0 * k + i * k));
        }
        const Matrix<T> H = T(unit) * (B * B.transpose());
        check(H, g, {0}, {4});
        check(H, g, {0, 2}, {2, 2});
      }
  }

  // Indefinite integer matrices, where the free block can be singular
  // and indefinite at once.
  for (int code = 0; code < 729; ++code) {
    Matrix<T> B(3, 2);
    for (int k = 0, c = code; k < 6; ++k, c /= 3)
      B(k / 2, k % 2) = T(c % 3 - 1);
    const Matrix<T> H = B.col(0) * B.col(0).transpose()
                      - B.col(1) * B.col(1).transpose();
    for (int slope = 0; slope < 125; ++slope) {
      Vector<T> g(3);
      g << T(slope % 5 - 4) / 2, T(slope / 5 % 5 - 4) / 2,
           T(slope / 25 - 4) / 2;
      check(H, g, {0}, {3});
    }
  }

  // No curvature along the edge where the cap binds. The elements that
  // cancel there are not round numbers, so they leave roundoff that must
  // not pass for a curvature.
  for (int c = 0; c < 1000; ++c) {
    Matrix<T> H(2, 2);
    H(0, 0) = T(std::sin(1.0 + 5.0 * c));
    H(1, 1) = T(std::sin(2.0 + 7.0 * c));
    H(0, 1) = H(1, 0) = (H(0, 0) + H(1, 1)) / 2;
    Vector<T> g(2);
    g << T(-3 + std::cos(1.0 + 3.0 * c)), T(-3 + std::cos(2.0 + 11.0 * c));
    check(H, g, {0}, {2});
  }

  std::printf("  %-16s scales:   %d outside, %d short of the minimum\n",
              label, outside, short_of_minimum);
  REQUIRE(outside == 0);
  REQUIRE(short_of_minimum == 0);
}

/// Forms that curve downward in some directions. The result has to be a
/// minimum: the gradient balanced by the active limits, and no direction
/// of negative curvature left among the others. A curvature much larger
/// than the slope puts many steps between the start and the minimum if
/// the search follows the slope.
template <class T>
void check_indefinite(const char * label) {
  const Eigen::Index n = 3;
  int saddles = 0, not_stationary = 0;
  for (T scale : {T(1), T(1000)})
    for (int seed = 1; seed <= 2000; ++seed) {
      Matrix<T> H(n, n);
      Vector<T> g(n);
      for (Eigen::Index i = 0; i < n; ++i) {
        g(i) = T(std::sin(seed * (i + 1.3)));
        for (Eigen::Index j = 0; j <= i; ++j)
          H(i, j) = H(j, i) = scale * T(3.0
            * std::cos(seed * (3.0 * i + j + 1.7)) + (i == j ? 1.5 : 0.0));
      }
      const auto result =
        solve_polytope_qp<T>(H, g, T(0), {size_t(0)}, {size_t(n)});
      const Vector<T> & lam = result.first;
      const T tol = T(1e4) * std::numeric_limits<T>::epsilon();
      const bool capped = lam.sum() > T(1) - tol;
      const Vector<T> gradient = H * lam + g;
      const T multiplier =
        capped ? std::min(T(0), lam.dot(gradient) / lam.sum()) : T(0);
      std::vector<Eigen::Index> free;
      T error = 0;
      for (Eigen::Index i = 0; i < n; ++i) {
        const bool nonzero = lam(i) > T(10) * std::numeric_limits<T>::epsilon();
        if (nonzero) free.push_back(i);
        const T excess = gradient(i) - multiplier;
        error = std::max(error, nonzero ? std::abs(excess) : -excess);
      }
      const T size = g.cwiseAbs().maxCoeff() + H.cwiseAbs().maxCoeff();
      if (!(error <= tol * size)) ++not_stationary;
      const Eigen::Index m = Eigen::Index(free.size());
      if (m == 0) continue;
      Matrix<T> projector = Matrix<T>::Identity(m, m);
      if (multiplier < T(0)) projector.array() -= T(1) / T(m);
      Matrix<T> curvature(m, m);
      for (Eigen::Index i = 0; i < m; ++i)
        for (Eigen::Index j = 0; j < m; ++j)
          curvature(i, j) = H(free[i], free[j]);
      curvature = (projector * curvature * projector).eval();
      const Eigen::SelfAdjointEigenSolver<Matrix<T>> es(curvature);
      if (es.eigenvalues()(0) < -tol * size) ++saddles;
    }
  std::printf("  %-16s indefinite: %d not stationary, %d not minima\n",
              label, not_stationary, saddles);
  REQUIRE(not_stationary == 0);
  REQUIRE(saddles == 0);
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
  check_zero_curvature<T>(label);
  check_energy_scale<T>(label);
  check_indefinite<T>(label);
  check_empty<T>(label);
}

} // namespace

int main() {
  std::printf("Running product-of-simplices QP unit tests\n");
  run_all<double>("double");
  run_all<float>("float");
  if (ooo_test::failures) {
    std::printf("%d QP check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All product-of-simplices QP checks passed\n");
  return 0;
}
