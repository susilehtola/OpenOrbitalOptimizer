/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Which entry of the history becomes the current iterate. The entries are
// made up, so that the energy, the orbital gradient and the occupation
// gradient can be chosen independently of each other.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::DensityMatrix;

#include "model_energies.hpp"
#include "test_common.hpp"

namespace {

using Solver = SCFSolver<double, double>;

// One full and two half-full orbitals. The orbital gradient is
// proportional to ``coupling``, which mixes orbitals of different
// occupation, and the occupation gradient to ``gap``, the energy
// difference of the half-full ones.
DensityMatrix<double, double> density() {
  Vector<double> occupations(3);
  occupations << 1.0, 0.5, 0.5;
  return {{Matrix<double>::Identity(3, 3)}, {occupations}};
}

FockBuilderReturn<double, double> fock(double energy, double coupling,
                                       double gap) {
  Matrix<double> F = Matrix<double>::Zero(3, 3);
  F(0, 0) = -1.0;
  F(2, 2) = gap;
  F(0, 1) = F(1, 0) = coupling;
  return {energy, {F}};
}

constexpr double E0 = -1.0;
constexpr double g0 = 5e-6;    // Threshold times 5
constexpr double tiny = 1e-9;  // Well inside the window of 1e-7

Solver make_solver(double coupling = g0, double gap = g0) {
  Solver s(IndexVector::Ones(1), Vector<double>::Ones(1),
           2.0 * Vector<double>::Ones(1),
           [=](const DensityMatrix<double, double> &) {
             return fock(E0, coupling, gap);
           },
           {"block"});
  s.set(std::string("verbosity"), 0);
  s.set(std::string("convergence_threshold"), 1e-6);
  s.initialize_with_orbitals(density().first, density().second);
  return s;
}

// Whether an entry with the given properties replaces the first one
bool wins(double energy_change, double coupling, double gap) {
  auto s = make_solver();
  const bool added =
    s.add_entry(density(), fock(E0 + energy_change, coupling, gap));
  REQUIRE((s.get_energy() == E0 + energy_change) == added);
  return added;
}

void check_single_entry() {
  // A lower energy always wins
  REQUIRE(wins(-tiny, g0, g0));
  REQUIRE(wins(-tiny, 10 * g0, 10 * g0));
  // An equal energy wins with one smaller gradient, whichever it is
  REQUIRE(wins(tiny, g0 / 2, g0));
  REQUIRE(wins(tiny, g0, g0 / 2));
  REQUIRE(wins(tiny, g0 / 2, g0 / 2));
  // but not if the other one is larger, or if nothing is gained
  REQUIRE(!wins(tiny, 2 * g0, g0 / 2));
  auto s = make_solver(4 * g0, g0);
  REQUIRE(!s.add_entry(density(), fock(E0 + tiny, g0, 2 * g0)));
  REQUIRE(!wins(tiny, g0, g0));
  REQUIRE(!wins(tiny, 0.95 * g0, g0));
  // An energy that is really higher never wins
  REQUIRE(!wins(1e-6, g0 / 100, g0 / 100));
}

// Relaxing the orbitals shifts the energies of the open ones. An entry
// that brings the orbital gradient below the threshold may make the
// occupations worse, as long as they would not be worth another step.
void check_converged_gradient_wins() {
  REQUIRE(wins(tiny, g0 / 2, 2 * g0));
  REQUIRE(wins(tiny, g0 / 2, 1e-4));
  REQUIRE(!wins(tiny, g0 / 2, 1e-2));
  REQUIRE(!wins(1e-6, g0 / 2, g0));
}

// A step that lowers the energy but raises the gradient has to stay, or
// the solver would take the same step again.
void check_older_entries_do_not_return() {
  auto s = make_solver();
  REQUIRE(s.add_entry(density(), fock(E0 - tiny, 2 * g0, 2 * g0)));
  REQUIRE(!s.add_entry(density(), fock(E0 + 1.0, 2 * g0, 2 * g0)));
  REQUIRE(s.get_energy() == E0 - tiny);
}

// Two entries of almost the same energy may not take turns: the lower one
// does not come back, since its gradient is larger.
void check_entries_do_not_alternate() {
  auto s = make_solver();
  REQUIRE(s.add_entry(density(), fock(E0 + tiny, g0 / 5, g0 / 5)));
  for (int i = 0; i < 5; ++i) {
    REQUIRE(!s.add_entry(density(), fock(E0, g0, g0)));
    REQUIRE(!s.add_entry(density(), fock(E0 + tiny, g0 / 5, g0 / 5)));
  }
  REQUIRE(s.get_energy() == E0 + tiny);
}

// Nor do they if one has a slightly smaller orbital gradient, which is just
// converged, and the other one better occupations.
void check_entries_do_not_alternate_at_the_threshold() {
  // The norm of the orbital gradient is this times the coupling
  const double norm = std::sqrt(2.0) / 6.0;
  const double above = 1.02e-6 / norm, below = 0.98e-6 / norm;
  auto s = make_solver(above, 2e-4);
  REQUIRE(s.diis_error_norm() > 1e-6);
  REQUIRE(s.add_entry(density(), fock(E0 + tiny, below, 3e-4)));
  REQUIRE(s.diis_error_norm() < 1e-6);
  for (int i = 0; i < 5; ++i) {
    REQUIRE(!s.add_entry(density(), fock(E0 + tiny, above, 2e-4)));
    REQUIRE(!s.add_entry(density(), fock(E0 + tiny, below, 3e-4)));
  }
  // A lower energy still wins
  REQUIRE(s.add_entry(density(), fock(E0 - tiny, above, 2e-4)));
}

// Far from convergence only the energy counts
void check_large_gradients_do_not_count() {
  auto s = make_solver();
  REQUIRE(s.add_entry(density(), fock(E0 - 1.0, 100 * g0, 100 * g0)));
  REQUIRE(!s.add_entry(density(), fock(E0 - 1.0 + tiny, 0.0, 0.0)));
}

// An entry of equal energy may not raise the orbital gradient above the
// limit, or no entry of equal energy could replace it.
void check_gradient_stays_within_the_limit() {
  auto s = make_solver(8.0 * g0, 100 * g0);
  REQUIRE(!s.add_entry(density(), fock(E0 + 2 * tiny, 8.7 * g0, 10 * g0)));
  REQUIRE(s.add_entry(density(), fock(E0 + tiny, 0.0, 0.0)));
}

// After the threshold is tightened, the iterate can be outside the new
// limits. Any lower energy then replaces it, also if it is not the lowest.
void check_tighter_threshold() {
  for (double change : {6e-6, 5e-9}) {
    auto s = make_solver(100 * g0, 100 * g0);
    s.set(std::string("convergence_threshold"), 1e-4);
    REQUIRE(s.add_entry(density(), fock(E0 + change, 10 * g0, 10 * g0)));
    s.set(std::string("convergence_threshold"), 1e-7);
    REQUIRE(!s.add_entry(density(), fock(E0 + 1.5 * change, 0.0, 0.0)));
    REQUIRE(s.add_entry(density(), fock(E0 + 0.5 * change, 0.0, 0.0)));
  }
}

// Small increases are measured from the lowest energy, also after enough
// steps to push that entry out of the history, or without one.
void check_energy_does_not_creep_up() {
  auto s = make_solver();
  REQUIRE(s.add_entry(density(), fock(E0 + 6e-8, g0 / 2, g0 / 2)));
  for (int i = 0; i < 30; ++i)
    REQUIRE(!s.add_entry(density(), fock(E0 + 1.0, g0, g0)));
  REQUIRE(s.get_energy() == E0 + 6e-8);
  REQUIRE(!s.add_entry(density(), fock(E0 + 12e-8, g0 / 4, g0 / 4)));
  REQUIRE(s.add_entry(density(), fock(E0 + 8e-8, g0 / 4, g0 / 4)));
}

void check_energy_does_not_creep_up_without_history() {
  for (bool reset : {false, true}) {
    auto s = make_solver();
    if (!reset) s.set(std::string("maximum_history_length"), 1);
    double g = g0;
    for (int i = 1; i <= 10; ++i) {
      g *= 0.8;
      s.add_entry(density(), fock(E0 + 8e-8 * i, g, g));
      if (reset) s.reset_history();
    }
    REQUIRE(s.get_energy() == E0 + 8e-8);
  }
}

// Two sites and two electrons of opposite spin that prefer to be on
// different sites. The spin-restricted solution is a saddle point, where
// the gradient vanishes, and DIIS extrapolates to it from a guess with a
// slightly broken symmetry that is lower in energy by a few nEh only.
void check_saddle_point_is_left() {
  const double gap = 0.5, repulsion = 0.8;
  for (double breaking : {1e-5, 3e-5, 6e-5, 1.2e-4}) {
    Solver s(IndexVector::Ones(2), Vector<double>::Ones(2),
             Vector<double>::Ones(2),
             [&](const DensityMatrix<double, double> & dm) {
               Matrix<double> D[2], F[2];
               double E = 0.0;
               for (int spin : {0, 1}) {
                 D[spin] = dm.first[spin] * dm.second[spin].asDiagonal()
                   * dm.first[spin].transpose();
                 E -= 0.5 * gap * (D[spin](0, 0) - D[spin](1, 1));
               }
               E += 2.0 * repulsion * D[0](0, 1) * D[1](0, 1);
               for (int spin : {0, 1}) {
                 F[spin] = Matrix<double>::Zero(2, 2);
                 F[spin](0, 0) = -0.5 * gap;
                 F[spin](1, 1) = 0.5 * gap;
                 F[spin](0, 1) = F[spin](1, 0) =
                   repulsion * D[1 - spin](0, 1);
               }
               return FockBuilderReturn<double, double>(E, {F[0], F[1]});
             },
             {"alpha", "beta"});
    s.set(std::string("verbosity"), 0);
    s.set(std::string("maximum_iterations"), 500);
    std::vector<Matrix<double>> guess(2, Matrix<double>::Zero(2, 2));
    for (int spin : {0, 1}) {
      guess[spin](0, 0) = -0.5 * gap;
      guess[spin](1, 1) = 0.5 * gap;
      guess[spin](0, 1) = guess[spin](1, 0) = spin ? breaking : -breaking;
    }
    s.initialize_with_fock(guess);
    s.run();
    std::printf("  saddle point, asymmetry %g: converged %d, energy %.10f, "
                "%d builds\n", breaking, (int) s.converged(), s.get_energy(),
                (int) s.get_int("number_of_fock_evaluations"));
    REQUIRE(s.converged());
    REQUIRE(std::abs(s.get_energy() + 0.55625) < 1e-9);
  }
}

// The occupation refinement ends 7e-8 above the energy it started from,
// which is within the window of 1e-7. The window still counts from the
// lower energy, so an entry at 1.4e-7 does not replace the result.
void check_refinement_keeps_lowest_energy() {
  const int n = 6;
  Vector<double> occ6 = Vector<double>::Zero(2 * n);
  for (int i = 0; i < n; ++i) occ6(i) = 0.5;
  DensityMatrix<double, double> dm6{
      {Matrix<double>::Identity(2 * n, 2 * n)}, {occ6}};
  Solver cal(IndexVector::Ones(1), Vector<double>::Ones(1),
             Vector<double>::Constant(1, 3.0),
             [&](const DensityMatrix<double, double> &) {
               Matrix<double> F = Matrix<double>::Zero(2 * n, 2 * n);
               for (int i = 0; i < n; ++i) {
                 F(i, i) = -0.5;
                 F(n + i, n + i) = 0.5;
               }
               F(0, n) = F(n, 0) = 1.0;
               return FockBuilderReturn<double, double>(-1.0, {F});
             },
             {"block"});
  cal.set(std::string("verbosity"), 0);
  cal.initialize_with_orbitals(dm6.first, dm6.second);
  const double scale = cal.diis_error_norm();

  Solver s(IndexVector::Ones(1), Vector<double>::Ones(1),
           Vector<double>::Constant(1, 3.0),
           [=](const DensityMatrix<double, double> & d) {
             const Matrix<double> & C = d.first[0];
             const Matrix<double> D =
                 C * d.second[0].asDiagonal() * C.transpose();
             const double t = -0.5 * (D(0, 0) - D(1, 1)) / 1e-3;
             const double E =
                 -1.0 + 7e-8 * t * t * (2.0 - t * t) + 10.0 * D(n, n);
             Matrix<double> F = Matrix<double>::Zero(2 * n, 2 * n);
             for (int i = 0; i < n; ++i) {
               F(i, i) = -0.5 + 0.01 * (D(i, i) - 0.5);
               F(n + i, n + i) = 0.5;
             }
             F(0, 0) += 1e-5;
             F(1, 1) -= 1e-5;
             F += (5e-7 / scale) * (C.col(0) * C.col(n).transpose()
                                  + C.col(n) * C.col(0).transpose());
             return FockBuilderReturn<double, double>(E, {F});
           },
           {"block"});
  s.set(std::string("verbosity"), 0);
  s.set(std::string("convergence_threshold"), 1e-6);
  s.set(std::string("methods"), std::string("ODA"));
  Vector<double> occ_start = occ6;
  occ_start(0) -= 2e-9;
  occ_start(n) += 2e-9;
  s.initialize_with_orbitals(dm6.first, {occ_start});
  s.run();

  Matrix<double> F_zero = Matrix<double>::Zero(2 * n, 2 * n);
  for (int i = 0; i < n; ++i) {
    F_zero(i, i) = -0.5;
    F_zero(n + i, n + i) = 0.5;
  }
  REQUIRE(!s.add_entry(dm6, {-1.0 + 1.4e-7, {F_zero}}));
}

// A run that stalls takes the entry with the smallest gradient, here one
// that is 8e-8 higher. The window still counts from the lower energy.
void check_stall_rescue_keeps_lowest_energy() {
  Vector<double> occ2(2);
  occ2 << 1.0, 0.0;
  DensityMatrix<double, double> dm0{{Matrix<double>::Identity(2, 2)}, {occ2}};
  Matrix<double> C_rot(2, 2);
  C_rot << std::cos(1e-2), -std::sin(1e-2), std::sin(1e-2), std::cos(1e-2);
  DensityMatrix<double, double> dm1{{C_rot}, {occ2}};
  auto mkF = [](double E, double c, const Matrix<double> & C) {
    Matrix<double> F_mo(2, 2);
    F_mo << -0.5, c, c, 0.5;
    return FockBuilderReturn<double, double>(E, {C * F_mo * C.transpose()});
  };
  Solver cal(IndexVector::Ones(1), Vector<double>::Ones(1),
             Vector<double>::Ones(1),
             [&](const DensityMatrix<double, double> & d) {
               return mkF(-1.0, 1.0, d.first[0]);
             },
             {"block"});
  cal.set(std::string("verbosity"), 0);
  cal.initialize_with_orbitals(dm0.first, dm0.second);
  const double scale = cal.diis_error_norm();

  Solver s(IndexVector::Ones(1), Vector<double>::Ones(1),
           Vector<double>::Ones(1),
           [=](const DensityMatrix<double, double> & d) {
             const Matrix<double> D =
                 d.first[0] * d.second[0].asDiagonal() * d.first[0].transpose();
             return mkF(-1.0 + D(1, 1), 1.05e-6 / scale, d.first[0]);
           },
           {"block"});
  s.set(std::string("verbosity"), 0);
  s.set(std::string("convergence_threshold"), 1e-6);
  s.set(std::string("methods"), std::string("LBFGS"));
  s.initialize_with_orbitals(dm0.first, dm0.second);
  s.add_entry(dm1, mkF(-1.0 + 8e-8, 9.8e-7 / scale, dm1.first[0]));
  s.run();
  REQUIRE(s.converged());
  REQUIRE(!s.add_entry(dm0, mkF(-1.0 + 1.5e-7, 0.0, dm0.first[0])));
}

void check_fermi_level_error_of_entries() {
  auto s = make_solver();
  s.add_entry(density(), fock(E0 + 1.0, g0, 4 * g0));
  REQUIRE(std::abs(s.fermi_level_error() - g0 / 2) < 1e-12);
  REQUIRE(std::abs(s.fermi_level_error(1) - 2 * g0) < 1e-12);
  bool threw = false;
  try {
    s.fermi_level_error(2);
  } catch (const std::logic_error &) {
    threw = true;
  }
  REQUIRE(threw);
}

// Orbital rotations on an energy with noise a hundred times larger than
// the differences to resolve near convergence. The Fock matrix is exact,
// so only the gradient can lead the line search to the minimum.
// The occupations are settled throughout, so noise must not end the
// relaxation of the orbitals after a damping step either.
void check_noisy_energies_converge() {
  const int n = 8;
  int runs = 0, converged = 0, exits = 0;
  for (int seed = 1; seed <= 10; ++seed) {
    Matrix<double> h(n, n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j)
        h(i, j) = h(j, i) = std::sin(seed + 7.0 * i + 13.0 * j)
          + (i == j ? i : 0.0);
    for (const char * methods : {"CG", "LBFGS", "ODA + CG", "ODA + LBFGS"}) {
      int calls = 0;
      Solver s(IndexVector::Ones(1), Vector<double>::Ones(1),
               3.0 * Vector<double>::Ones(1),
               [&](const DensityMatrix<double, double> & dm) {
                 const Matrix<double> D = dm.first[0]
                   * dm.second[0].asDiagonal() * dm.first[0].transpose();
                 const Vector<double> d = D.diagonal();
                 Matrix<double> F = h;
                 F.diagonal() += d;
                 const double noise = 1e-9 * std::sin(1e4 * seed * ++calls);
                 const double energy =
                   h.cwiseProduct(D).sum() + 0.5 * d.squaredNorm();
                 return FockBuilderReturn<double, double>(energy + noise, {F});
               },
               {"block"});
      s.logger([&](int, const std::string & msg) {
        if (msg.find("occupations have more to gain") != std::string::npos
            && s.fermi_level_error() < 1e-6)
          ++exits;
      });
      s.set(std::string("verbosity"), 5);
      s.set(std::string("convergence_threshold"), 1e-6);
      s.set(std::string("methods"), std::string(methods));
      s.initialize_with_fock({h});
      s.run();
      ++runs;
      if (s.converged()) ++converged;
    }
  }
  std::printf("  noisy energies: %d of %d runs converged, %d series ended by "
              "noise\n", converged, runs, exits);
  REQUIRE(converged == runs);
  REQUIRE(exits == 0);
}

/// The roundoff of a large total energy hides the last steps to a tight
/// threshold, and the density that happened to round lowest must not block
/// them. The energy is quadratic, with closed shells and a large constant.
void check_tight_threshold_with_a_large_energy() {
  const int n = 12, occupied = 4;
  for (const char * methods : {"DIIS", "DIIS + ODA + LBFGS", "ODA + LBFGS",
                               "ODA + CG", "ODA + ARH"}) {
    int converged = 0, runs = 0, builds = 0;
    for (int seed = 1; seed <= 40; ++seed) {
      ooo_models::Sequence next{(unsigned long long) seed};
      for (int i = 0; i < 10; ++i) next();
      Matrix<double> h(n, n), A(n, n);
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) A(i, j) = next();
      for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) h(i, j) = h(j, i) = 0.1 * next();
      for (int i = 0; i < n; ++i)
        h(i, i) += i < occupied ? -20.0 / (1 + 3 * i) : 0.2 * (i - occupied + 1);
      const Matrix<double> J = 0.05 * A * A.transpose() / n;
      const FockBuilder<double, double> fock =
        [&](const DensityMatrix<double, double> & dm) {
          const Matrix<double> D = dm.first[0] * dm.second[0].asDiagonal()
                                   * dm.first[0].transpose();
          const Matrix<double> JDJ = J * D * J;
          // Adding to the constant term by term rounds every time
          double E = -560.0;
          for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
              E += D(i, j) * (h(i, j) + 0.5 * JDJ(i, j));
          return FockBuilderReturn<double, double>(E, {Matrix<double>(h + JDJ)});
        };
      Solver s(IndexVector::Ones(1), Vector<double>::Constant(1, 2.0),
               Vector<double>::Constant(1, 2.0 * occupied), fock, {"a"});
      s.set(std::string("verbosity"), 0);
      s.set(std::string("methods"), std::string(methods));
      s.set(std::string("convergence_threshold"), 1e-12);
      s.initialize_with_fock({h});
      s.run();
      ++runs;
      if (s.converged()) ++converged;
      builds += s.get_int("number_of_fock_evaluations");
    }
    std::printf("  tight threshold, %s: %d of %d runs converged, %.1f builds "
                "on average\n", methods, converged, runs,
                (double) builds / runs);
    REQUIRE(converged == runs);
  }
}

// With a loose threshold, a rise in energy can be smaller than a tenth of
// it without being noise. Here the first step ends at a maximum, where the
// gradient is small, beyond a minimum.
void check_maximum_is_not_accepted() {
  const double A = 0.0035, b = 0.1, minimum = 0.3;
  for (double maximum : {0.95, 1.0, 1.05})
    for (const char * methods : {"CG", "LBFGS"}) {
      const double k = std::acos(-1.0) / (maximum - minimum);
      const double scale = A / std::sin(k * minimum);
      Solver s(IndexVector::Ones(1), Vector<double>::Ones(1),
               Vector<double>::Ones(1),
               [=](const DensityMatrix<double, double> & dm) {
                 const Matrix<double> D = dm.first[0]
                   * dm.second[0].asDiagonal() * dm.first[0].transpose();
                 // The first step goes to x = 1. The energy is a cosine
                 // of x, plus a term that makes the orbital energies differ
                 const double q = 2 * D(0, 1);
                 const double x = q * b / (2 * A);
                 const double phase = k * (minimum - x);
                 const double energy = -scale * 2 * A / (b * k)
                     * (std::cos(phase) - std::cos(k * minimum))
                   + b / 2 * (1 - D(0, 0) + D(1, 1)) - b * q * q / 4;
                 Matrix<double> F(2, 2);
                 F(0, 0) = -b / 2;
                 F(1, 1) = b / 2;
                 F(0, 1) = F(1, 0) = -scale * std::sin(phase) - b * q / 2;
                 return FockBuilderReturn<double, double>(energy, {F});
               },
               {"block"});
      s.set(std::string("verbosity"), 0);
      s.set(std::string("convergence_threshold"), 1e-3);
      s.set(std::string("methods"), std::string(methods));
      Vector<double> occupations(2);
      occupations << 1.0, 0.0;
      s.initialize_with_orbitals({Matrix<double>::Identity(2, 2)},
                                 {occupations});
      s.run();
      std::printf("  maximum at %.2f, %s: energy %.3e\n", maximum, methods,
                  s.get_energy());
      REQUIRE(s.converged());
      REQUIRE(s.get_energy() < 0.0);
    }
}

}  // namespace

int main() {
  check_single_entry();
  check_converged_gradient_wins();
  check_older_entries_do_not_return();
  check_entries_do_not_alternate();
  check_entries_do_not_alternate_at_the_threshold();
  check_large_gradients_do_not_count();
  check_gradient_stays_within_the_limit();
  check_tighter_threshold();
  check_energy_does_not_creep_up();
  check_energy_does_not_creep_up_without_history();
  check_saddle_point_is_left();
  check_refinement_keeps_lowest_energy();
  check_stall_rescue_keeps_lowest_energy();
  check_fermi_level_error_of_entries();
  check_noisy_energies_converge();
  check_maximum_is_not_accepted();
  check_tight_threshold_with_a_large_energy();
  if (ooo_test::failures > 0) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All iterate-selection checks passed\n");
  return 0;
}
