/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Unit tests for the linear algebra of the KKT occupation refinement:
// the Newton step to a common chemical potential within the bounds on
// each occupation, and the secant update of its curvature.

#include <openorbitaloptimizer/occupation_newton.hpp>

#include <cmath>
#include <cstdio>
#include <limits>

#include "test_common.hpp"

namespace {

using OpenOrbitalOptimizer::Index;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::HelperRoutines::bounded_occupation_step;
using OpenOrbitalOptimizer::HelperRoutines::symmetric_rank_one_update;

template <class T> T tolerance() {
  return T(1e3) * std::numeric_limits<T>::epsilon();
}

/// Coupled curvature, positive definite.
template <class T> Matrix<T> curvature() {
  Matrix<T> H(3, 3);
  H << T(1.0), T(0.2), T(0.1),
       T(0.2), T(1.5), T(0.3),
       T(0.1), T(0.3), T(0.8);
  return H;
}

template <class T, class Step>
void check_feasible(const Step & result, const Vector<T> & n,
                    const Vector<T> & n_max) {
  REQUIRE(result.found);
  REQUIRE(std::abs(result.step.sum()) <= tolerance<T>());
  for (Index k = 0; k < n.size(); ++k) {
    REQUIRE(n(k) + result.step(k) >= -tolerance<T>());
    REQUIRE(n(k) + result.step(k) <= n_max(k) + tolerance<T>());
  }
}

/// No bound in the way: one solve, after which the model gives every
/// orbital the same energy.
template <class T> void check_interior() {
  const Matrix<T> H = curvature<T>();
  Vector<T> eps(3), n(3), n_max(3);
  eps << T(-0.10), T(-0.12), T(-0.05);
  n << T(1), T(1), T(1);
  n_max << T(2), T(2), T(2);
  const auto result = bounded_occupation_step<T>(H, eps, n, n_max);
  check_feasible<T>(result, n, n_max);
  REQUIRE(result.pins.empty());
  const Vector<T> after = eps + H * result.step;
  REQUIRE(after.maxCoeff() - after.minCoeff() <= tolerance<T>());
  REQUIRE(result.step.cwiseAbs().maxCoeff() > T(0.01));
}

/// The third orbital wants to empty. It stops at zero, and the other two
/// share what it gave up so that they end level, below it.
template <class T> void check_lower_bound() {
  const Matrix<T> H = Matrix<T>::Identity(3, 3);
  Vector<T> eps(3), n(3), n_max(3);
  eps << T(0), T(0), T(1);
  n << T(0.5), T(0.5), T(0.1);
  n_max << T(1), T(1), T(1);
  const auto result = bounded_occupation_step<T>(H, eps, n, n_max);
  check_feasible<T>(result, n, n_max);
  REQUIRE(result.pins.size() == 1);
  if (result.pins.size() == 1) {
    REQUIRE(result.pins[0].orbital == 2);
    REQUIRE(!result.pins[0].upper);
    REQUIRE(result.pins[0].remaining == 2);
  }
  REQUIRE(std::abs(result.step(0) - T(0.05)) <= tolerance<T>());
  REQUIRE(std::abs(result.step(1) - T(0.05)) <= tolerance<T>());
  REQUIRE(std::abs(result.step(2) + T(0.1)) <= tolerance<T>());
}

/// The first orbital wants to fill beyond what it can hold, with a
/// different limit from the others.
template <class T> void check_upper_bound() {
  const Matrix<T> H = Matrix<T>::Identity(3, 3);
  Vector<T> eps(3), n(3), n_max(3);
  eps << T(-1), T(0), T(0);
  n << T(1.8), T(3), T(3);
  n_max << T(2), T(6), T(6);
  const auto result = bounded_occupation_step<T>(H, eps, n, n_max);
  check_feasible<T>(result, n, n_max);
  REQUIRE(result.pins.size() == 1);
  if (result.pins.size() == 1) {
    REQUIRE(result.pins[0].orbital == 0);
    REQUIRE(result.pins[0].upper);
  }
  REQUIRE(std::abs(result.step(0) - T(0.2)) <= tolerance<T>());
  REQUIRE(std::abs(result.step(1) + T(0.1)) <= tolerance<T>());
  REQUIRE(std::abs(result.step(2) + T(0.1)) <= tolerance<T>());
}

/// Two particle types: each conserves its own particle number and has its
/// own chemical potential, and the step accounts for the coupling.
template <class T> void check_two_types() {
  Matrix<T> H = Matrix<T>::Zero(4, 4);
  H.diagonal() << T(1.0), T(1.2), T(0.9), T(1.1);
  H(0, 2) = H(2, 0) = T(0.8);
  H(1, 3) = H(3, 1) = T(0.7);
  Vector<T> eps(4), n(4), n_max(4);
  eps << T(0.1), T(0), T(5.0), T(5.2);
  n << T(0.5), T(0.5), T(0.4), T(0.6);
  n_max << T(1), T(1), T(1), T(1);
  const std::vector<OpenOrbitalOptimizer::Index> types{0, 0, 1, 1};
  const auto result = bounded_occupation_step<T>(H, eps, n, n_max, types);
  REQUIRE(result.found);
  REQUIRE(result.pins.empty());
  REQUIRE(std::abs(result.step(0) + result.step(1)) <= tolerance<T>());
  REQUIRE(std::abs(result.step(2) + result.step(3)) <= tolerance<T>());
  const Vector<T> after = eps + H * result.step;
  REQUIRE(std::abs(after(0) - after(1)) <= T(10) * tolerance<T>());
  REQUIRE(std::abs(after(2) - after(3)) <= T(10) * tolerance<T>());

  // Once one of a pair is pinned the other has nothing to exchange with,
  // and the other type goes on alone.
  n << T(0.95), T(0.5), T(0.4), T(0.6);
  eps << T(-3), T(0), T(5.0), T(5.2);
  const auto pinned = bounded_occupation_step<T>(H, eps, n, n_max, types);
  REQUIRE(pinned.found);
  REQUIRE(!pinned.pins.empty() && pinned.pins[0].orbital == 0);
  REQUIRE(!pinned.pins.empty() && pinned.pins[0].remaining == 2);
  REQUIRE(std::abs(pinned.step(0) - T(0.05)) <= tolerance<T>());
  REQUIRE(std::abs(pinned.step(1) + T(0.05)) <= tolerance<T>());
  REQUIRE(std::abs(pinned.step(2) + pinned.step(3)) <= tolerance<T>());
  const Vector<T> rest = eps + H * pinned.step;
  REQUIRE(std::abs(rest(2) - rest(3)) <= T(10) * tolerance<T>());
}

/// An orbital that already sits at the bound it is pushed against does
/// not move, and does not keep the others from moving.
template <class T> void check_start_at_bound() {
  const Matrix<T> H = Matrix<T>::Identity(3, 3);
  Vector<T> eps(3), n(3), n_max(3);
  eps << T(0), T(0.2), T(1);
  n << T(0.5), T(0.5), T(0);
  n_max << T(1), T(1), T(1);
  const auto result = bounded_occupation_step<T>(H, eps, n, n_max);
  check_feasible<T>(result, n, n_max);
  REQUIRE(result.pins.size() == 1);
  REQUIRE(result.step(2) == T(0));
  REQUIRE(std::abs(result.step(0) - T(0.1)) <= tolerance<T>());

  // With only one other orbital nothing can move.
  const auto stuck = bounded_occupation_step<T>(
      Matrix<T>::Identity(2, 2), eps.tail(2), n.tail(2), n_max.tail(2));
  REQUIRE(!stuck.found);
  REQUIRE(stuck.step.norm() == T(0));
}

/// Orbitals that sink in energy as they fill up. At equal energies the
/// total energy has a maximum, and the step must not go there.
template <class T> void check_no_step_uphill() {
  const Matrix<T> H = T(-0.4) * Matrix<T>::Identity(2, 2);
  const Vector<T> n_max = Vector<T>::Ones(2);
  Vector<T> eps(2), n(2);
  eps << T(-0.12), T(0.12);
  n << T(0.8), T(0.2);
  REQUIRE(!bounded_occupation_step<T>(H, eps, n, n_max).found);

  // Neither a common shift of the energies nor an empty orbital far above
  // them changes that.
  for (T shift : {T(-10200), T(-500), T(500)}) {
    const Vector<T> shifted = eps.array() + shift;
    REQUIRE(!bounded_occupation_step<T>(H, shifted, n, n_max).found);
  }
  Matrix<T> H3 = Matrix<T>::Zero(3, 3);
  H3.diagonal() << T(-0.4), T(-0.4), T(2);
  Vector<T> eps3(3), n3(3);
  eps3 << T(-0.001), T(0.001), T(500);
  n3 << T(0.5025), T(0.497499), T(0.000001);
  REQUIRE(!bounded_occupation_step<T>(H3, eps3, n3, Vector<T>::Ones(3)).found);
}

/// A saddle point: the energy falls along the step as a whole, but one of
/// two particle types, or one pair of orbitals of a single type, climbs to
/// its maximum.
template <class T> void check_no_step_to_saddle_point() {
  Matrix<T> H = Matrix<T>::Zero(4, 4);
  H.diagonal() << T(1), T(1), T(-0.4), T(-0.4);
  Vector<T> eps(4), n(4);
  eps << T(-0.2236), T(0.2236), T(-0.12), T(0.12);
  n << T(0.2764), T(0.7236), T(0.8), T(0.2);
  const Vector<T> n_max = Vector<T>::Ones(4);
  REQUIRE(!bounded_occupation_step<T>(H, eps, n, n_max, {0, 0, 1, 1}).found);
  REQUIRE(!bounded_occupation_step<T>(H, eps, n, n_max).found);
}

/// Two coupled types whose energy has a minimum, although the energy of
/// the second one rises on the way there. The step has to be taken.
template <class T> void check_type_may_climb_to_minimum() {
  Matrix<T> H = Matrix<T>::Identity(4, 4);
  H(0, 2) = H(2, 0) = H(1, 3) = H(3, 1) = T(0.9);
  Vector<T> eps(4), n(4);
  eps << T(-0.1), T(0.1), T(-0.05), T(0.05);
  n << T(0.4), T(0.6), T(0.5), T(0.5);
  const auto result = bounded_occupation_step<T>(
      H, eps, n, Vector<T>::Ones(4), {0, 0, 1, 1});
  REQUIRE(result.found);
  REQUIRE(eps(2) * result.step(2) + eps(3) * result.step(3) > T(0.01));
  const T change = eps.dot(result.step)
    + result.step.dot(H * result.step) / T(2);
  REQUIRE(change < T(-0.001));
  const Vector<T> after = eps + H * result.step;
  REQUIRE(std::abs(after(0) - after(1)) <= T(10) * tolerance<T>());
  REQUIRE(std::abs(after(2) - after(3)) <= T(10) * tolerance<T>());
}

/// Nothing to transfer between, or input that is not finite. Whatever is
/// returned must not carry a NaN into the occupations.
template <class T> void check_no_step() {
  Vector<T> one = Vector<T>::Ones(1);
  Matrix<T> H1 = Matrix<T>::Identity(1, 1);
  REQUIRE(!bounded_occupation_step<T>(H1, one, one, one).found);

  Matrix<T> H = curvature<T>();
  H(1, 1) = std::numeric_limits<T>::quiet_NaN();
  const Vector<T> eps = Vector<T>::LinSpaced(3, T(0), T(1));
  const Vector<T> n = Vector<T>::Ones(3);
  const Vector<T> n_max = Vector<T>::Constant(3, T(2));
  REQUIRE(bounded_occupation_step<T>(H, eps, n, n_max).step.allFinite());

  Vector<T> bad = eps;
  bad(1) = std::numeric_limits<T>::quiet_NaN();
  const auto result = bounded_occupation_step<T>(curvature<T>(), bad, n, n_max);
  REQUIRE(!result.found);
  REQUIRE(result.step.allFinite());
}

template <class T> void check_rank_one() {
  // One update makes the curvature reproduce the pair and stay symmetric.
  Matrix<T> H = Matrix<T>::Identity(3, 3);
  Vector<T> step(3);
  step << T(0.3), T(-0.1), T(-0.2);
  const Vector<T> change = curvature<T>() * step;
  REQUIRE(symmetric_rank_one_update<T>(H, step, change));
  REQUIRE((H * step - change).cwiseAbs().maxCoeff() <= tolerance<T>());
  REQUIRE((H - H.transpose()).cwiseAbs().maxCoeff() <= tolerance<T>());

  // A pair the curvature already satisfies, and one whose correction is
  // orthogonal to the step, say nothing along it: H is left alone.
  H = Matrix<T>::Identity(2, 2);
  const Matrix<T> before = H;
  Vector<T> s(2), y(2);
  s << T(1), T(0);
  y << T(1), T(0);
  REQUIRE(!symmetric_rank_one_update<T>(H, s, y));
  REQUIRE(H == before);
  y << T(1), T(1);
  REQUIRE(!symmetric_rank_one_update<T>(H, s, y));
  REQUIRE(H == before);

  // The same with the overlap at the level of roundoff instead of zero.
  s << T(1), T(1);
  y << T(2), std::numeric_limits<T>::epsilon();
  REQUIRE(!symmetric_rank_one_update<T>(H, s, y));
  REQUIRE(H == before);
}

template <class T> void check_all(const char * label) {
  std::printf("Occupation step and curvature update, %s\n", label);
  check_interior<T>();
  check_lower_bound<T>();
  check_upper_bound<T>();
  check_start_at_bound<T>();
  check_two_types<T>();
  check_no_step<T>();
  check_no_step_uphill<T>();
  check_no_step_to_saddle_point<T>();
  check_type_may_climb_to_minimum<T>();
  check_rank_one<T>();
}

}  // namespace

int main() {
  check_all<double>("double");
  check_all<float>("float");

  if (ooo_test::failures) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All checks passed\n");
  return 0;
}
