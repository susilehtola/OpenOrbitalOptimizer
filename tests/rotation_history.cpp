/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// What the CG and L-BFGS steps remember of earlier rotations. Between two
// steps the orbitals of equal occupation are mixed among each other, which
// must not matter for the vectors kept from earlier steps.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Vector;

#include "test_common.hpp"

namespace {

template <class T>
Matrix<T> random_hermitian(int n, double scale, std::mt19937 & rng) {
  std::normal_distribution<double> normal;
  Matrix<T> A(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      if constexpr (Eigen::NumTraits<T>::IsComplex)
        A(i, j) = T(normal(rng), normal(rng));
      else
        A(i, j) = normal(rng);
    }
  return 0.5 * scale * (A + A.adjoint());
}

/// E = tr(h D) + 1/2 sum_m tr(A_m D)^2, whose orbital Hessian is far from
/// the orbital energy differences.
template <class T>
FockBuilder<T, double> coupled_model(int n, int n_occupied, int seed) {
  std::mt19937 rng(seed);
  Matrix<T> h = random_hermitian<T>(n, 0.3, rng);
  for (int i = 0; i < n; ++i)
    h(i, i) += i < n_occupied ? -2.0 + 0.2 * i : 0.5 + 0.1 * i;
  std::vector<Matrix<T>> A;
  for (int m = 0; m < 8; ++m)
    A.push_back(random_hermitian<T>(n, 0.3, rng));
  return [h, A](const DensityMatrix<T, double> & dm) {
    const Matrix<T> D = dm.first[0]
      * dm.second[0].template cast<T>().asDiagonal() * dm.first[0].adjoint();
    Matrix<T> F = h;
    double energy = std::real((h * D).trace());
    for (const auto & a : A) {
      const double t = std::real((a * D).trace());
      F += t * a;
      energy += 0.5 * t * t;
    }
    return FockBuilderReturn<T, double>(energy, {F});
  };
}

template <class T>
SCFSolver<T, double> make_solver(const FockBuilder<T, double> & builder,
                                 int n_occupied, const char * methods) {
  SCFSolver<T, double> s(IndexVector::Ones(1), 2.0 * Vector<double>::Ones(1),
                         Vector<double>::Constant(1, 2.0 * n_occupied),
                         builder, {"block"});
  s.set(std::string("verbosity"), 0);
  s.set(std::string("methods"), std::string(methods));
  s.set(std::string("frozen_occupations"), 1);
  s.set(std::string("convergence_threshold"), 1e-5);
  s.set(std::string("maximum_iterations"), 1000);
  return s;
}

template <class T>
DensityMatrix<T, double> first_orbitals_filled(int n, int n_occupied) {
  Vector<double> occupations = Vector<double>::Zero(n);
  occupations.head(n_occupied).setConstant(2.0);
  return {{Matrix<T>::Identity(n, n)}, {occupations}};
}

/// Without a usable history the steps are little better than steepest
/// descent, which takes hundreds of Fock builds here.
template <class T>
void check_convergence(const char * label, const char * methods,
                       int fewest_converged, int most_builds) {
  const int n = 6, n_occupied = 2, runs = 12;
  int converged = 0, builds = 0;
  for (int seed = 1; seed <= runs; ++seed) {
    auto s = make_solver<T>(coupled_model<T>(n, n_occupied, seed),
                            n_occupied, methods);
    const auto guess = first_orbitals_filled<T>(n, n_occupied);
    s.initialize_with_orbitals(guess.first, guess.second);
    s.run();
    if (s.converged()) ++converged;
    builds += s.get_int("number_of_fock_evaluations");
  }
  std::printf("  %s, %s: %d of %d runs converged, %.1f builds on average\n",
              label, methods, converged, runs, double(builds) / runs);
  REQUIRE(converged >= fewest_converged);
  REQUIRE(builds <= most_builds * runs);
}

/// A solver that is started again must not use what it remembers of the
/// earlier run.
void check_restart(const char * methods, int seed) {
  const int n = 6, n_occupied = 2;
  const auto first = coupled_model<double>(n, n_occupied, seed);
  const auto second = coupled_model<double>(n, n_occupied, seed + 1);
  const auto guess = first_orbitals_filled<double>(n, n_occupied);
  bool use_second = false;
  auto s = make_solver<double>(
      [&](const DensityMatrix<double, double> & dm) {
        return use_second ? second(dm) : first(dm);
      }, n_occupied, methods);
  s.initialize_with_orbitals(guess.first, guess.second);
  s.run();
  use_second = true;
  s.initialize_with_orbitals(guess.first, guess.second);
  s.run();

  auto fresh = make_solver<double>(second, n_occupied, methods);
  fresh.initialize_with_orbitals(guess.first, guess.second);
  fresh.run();
  std::printf("  %s: %d builds after another run, %d in a new solver\n",
              methods, s.get_int("number_of_fock_evaluations"),
              fresh.get_int("number_of_fock_evaluations"));
  REQUIRE(s.get_energy() == fresh.get_energy());
  REQUIRE(s.get_int("number_of_fock_evaluations")
          == fresh.get_int("number_of_fock_evaluations"));
}

/// A stiff rotation that the first step removes must not weaken the
/// mixing of the others, which the preconditioner accounts for.
void check_stiff_rotation() {
  auto builds = [](double tilt) {
    Matrix<double> h = Matrix<double>::Zero(4, 4);
    h.diagonal() << -200.0, -0.5, 0.5, 0.8;
    h(1, 2) = h(2, 1) = 0.2;
    h(1, 3) = h(3, 1) = 0.15;
    const Vector<double> c = Vector<double>{{0.0, 0.0, 1.0, 0.8}};
    SCFSolver<double, double> s(
        IndexVector::Ones(1), 2.0 * Vector<double>::Ones(1),
        3.0 * Vector<double>::Ones(1),
        [=](const DensityMatrix<double, double> & dm) {
          const Matrix<double> D = dm.first[0]
            * dm.second[0].asDiagonal() * dm.first[0].transpose();
          const double t = 2.0 * D.row(1).dot(c);
          Matrix<double> F = h;
          F.row(1) += t * c.transpose();
          F.col(1) += t * c;
          return FockBuilderReturn<double, double>(
              (h * D).trace() + 0.5 * t * t, {F});
        },
        {"block"});
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string("CG"));
    s.set(std::string("frozen_occupations"), 1);
    s.set(std::string("convergence_threshold"), 1e-5);
    Matrix<double> C = Matrix<double>::Identity(4, 4);
    C(0, 0) = C(3, 3) = std::cos(tilt);
    C(3, 0) = std::sin(tilt);
    C(0, 3) = -std::sin(tilt);
    Vector<double> occupations(4);
    occupations << 2.0, 1.0, 0.0, 0.0;
    s.initialize_with_orbitals({C}, {occupations});
    s.run();
    // The core makes the energy large, and its roundoff can end the line
    // search slightly above the convergence threshold
    REQUIRE(s.diis_error_norm() <= 1e-4);
    return s.get_int("number_of_fock_evaluations");
  };
  const int without = builds(0.0), with = builds(0.01);
  std::printf("  CG: %d builds, %d with a stiff rotation\n", without, with);
  REQUIRE(with <= 4 * without);
}

} // namespace

int main() {
  // CG can also zigzag where empty orbitals lie below occupied ones and
  // the preconditioner says little, as in one of the complex cases.
  check_convergence<double>("real", "LBFGS", 12, 60);
  check_convergence<double>("real", "CG", 11, 400);
  check_convergence<std::complex<double>>("complex", "LBFGS", 12, 60);
  check_convergence<std::complex<double>>("complex", "CG", 11, 400);
  for (int seed = 1; seed <= 6; ++seed) {
    check_restart("LBFGS", seed);
    check_restart("CG", seed);
  }
  check_stiff_rotation();
  if (ooo_test::failures > 0) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All rotation history checks passed\n");
  return 0;
}
