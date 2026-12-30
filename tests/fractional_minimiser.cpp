/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Runs the solver on energies whose minimum is known exactly and has
// fractional occupations; see FractionalMinimum in model_energies.hpp. A
// converged run has to end there. Smaller models check how the run ends
// when the occupations are what is left to settle.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "model_energies.hpp"
#include "test_common.hpp"

namespace {

using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Vector;

/// The orbital gradient can converge while the occupations are still on
/// their way. Taking more rotation steps after each damping step makes
/// that more likely.
void check_converged_means_minimum() {
  int converged = 0, wrong = 0, runs = 0;
  const std::vector<std::vector<double>> divisions =
    {{0.8, 0.2}, {0.4, 0.6}, {0.7, 0.6, 0.4, 0.3}};
  for (const auto & fractions : divisions)
    for (double quartic : {1.0, 3.0, 10.0})
      for (int seed : {1, 2, 3})
        for (const char * methods : {"ODA + LBFGS", "ODA + CG"})
          for (int steps : {1, 3}) {
            const ooo_models::FractionalMinimum model(
                fractions, /*coupling=*/0.1, /*curvature=*/0.4, quartic, seed);
            auto s = model.solver();
            s.set(std::string("verbosity"), 0);
            s.set(std::string("methods"), std::string(methods));
            s.set(std::string("orbital_rotation_steps_after_oda"), steps);
            s.initialize_with_fock(model.guess);
            s.run();
            ++runs;
            if (!s.converged()) continue;
            ++converged;
            if (std::abs(s.get_energy()) > 1e-6) {
              ++wrong;
              std::printf("  %s, %d steps, %zu blocks, quartic %g, seed %d: "
                          "converged %.3e above the minimum\n", methods,
                          steps, fractions.size(), quartic, seed,
                          s.get_energy());
            }
          }
  std::printf("  known minimum: %d of %d runs converged, %d of them to a "
              "wrong energy\n", converged, runs, wrong);
  REQUIRE(converged > runs / 2);
  REQUIRE(wrong == 0);
}

/// Counts the occupation refinements that stop although they are still
/// converging, read off the log: a refinement whose last residual is large
/// may not have halved the smallest one it had ``limit`` sweeps earlier.
struct RefinementWatch {
  size_t limit;
  int refinements = 0, cut_short = 0;
  std::vector<double> residuals;

  void finish() {
    if (residuals.empty()) return;
    ++refinements;
    const size_t n = residuals.size();
    if (n > 1) {
      const size_t earlier = n > limit ? n - limit : 1;
      const double smallest = *std::min_element(residuals.begin(),
                                                residuals.begin() + earlier);
      if (residuals[n - 1] > 1e-5 && residuals[n - 1] <= 0.5 * smallest)
        ++cut_short;
    }
    residuals.clear();
  }

  void run(SCFSolver<double, double> & s,
           const std::vector<Matrix<double>> & guess) {
    s.logger([this](int, const std::string & msg) {
      int sweep;
      double residual;
      if (std::sscanf(msg.c_str(), "KKT refinement: sweep %d, residual %lf",
                      &sweep, &residual) != 2)
        return;
      if (sweep == 0) finish();
      residuals.push_back(residual);
    });
    s.set(std::string("verbosity"), 5);
    s.set(std::string("kkt_occupation_refinement_steps"), (int) limit);
    s.initialize_with_fock(guess);
    s.run();
    finish();
  }

  void check(const char * what) const {
    std::printf("  occupation refinement, %s: %d of %d stopped while "
                "converging\n", what, cut_short, refinements);
    REQUIRE(refinements > 0);
    REQUIRE(cut_short == 0);
  }
};

void check_refinement_is_finished() {
  RefinementWatch watch{3};
  for (int seed : {1, 2, 3, 4})
    for (const char * methods : {"ODA + LBFGS", "ODA + CG"}) {
      const ooo_models::FractionalMinimum model(
          {0.7, 0.6, 0.4, 0.3}, /*coupling=*/0.1, /*curvature=*/0.4,
          /*quartic=*/10.0, seed);
      auto s = model.solver();
      s.set(std::string("methods"), std::string(methods));
      s.set(std::string("orbital_rotation_steps_after_oda"), 3);
      watch.run(s, model.guess);
      REQUIRE(!s.converged() || std::abs(s.get_energy()) < 1e-6);
    }
  watch.check("known minimum");
}

/// The same where halving the residual takes more than one sweep. Each of
/// the eight close-lying orbitals mixes with an empty one the more it is
/// occupied, which screens the repulsion that the refinement sees at fixed
/// orbitals.
void check_slow_refinement_is_finished() {
  const int n = 8;
  const double coupling = 0.5, repulsion = 0.2;
  RefinementWatch watch{6};
  for (double spacing : {2e-4, 1e-3})
    for (const char * methods : {"ODA + LBFGS", "ODA + ARH"}) {
      Vector<double> e(2 * n);
      for (int i = 0; i < n; ++i) {
        e(i) = -0.5 + spacing * i;
        e(n + i) = 1.0;
      }
      SCFSolver<double, double> s(
          IndexVector::Ones(1), Vector<double>::Ones(1),
          Vector<double>::Constant(1, 4.0),
          [&](const DensityMatrix<double, double> & dm) {
            const Matrix<double> D = dm.first[0]
              * dm.second[0].asDiagonal() * dm.first[0].transpose();
            Matrix<double> F = e.asDiagonal();
            double E = e.dot(D.diagonal());
            for (int i = 0; i < n; ++i) {
              const double d = D(i, i), mixing = D(i, n + i);
              const double U = repulsion * (1.0 + 0.1 * i);
              E += 0.5 * U * d * d + coupling * d * mixing;
              F(i, i) += U * d + coupling * mixing;
              F(i, n + i) += 0.5 * coupling * d;
              F(n + i, i) += 0.5 * coupling * d;
            }
            return FockBuilderReturn<double, double>(E, {F});
          },
          {"block"});
      s.set(std::string("methods"), std::string(methods));
      watch.run(s, {Matrix<double>(e.asDiagonal())});
    }
  watch.check("slow convergence");
}

/// How DIIS and optimal damping share the work when both are enabled,
/// read off the log.
void check_diis_stands_down() {
  int diis = 0, late = 0, steps = 0, returns = 0, settled = 0, runs = 0;
  for (const auto & fractions : std::vector<std::vector<double>>{
         {0.8, 0.2}, {0.7, 0.6, 0.4, 0.3}})
    for (int seed : {1, 2})
      for (const char * methods : {"DIIS + ODA + LBFGS", "DIIS + ODA"}) {
        const ooo_models::FractionalMinimum model(
            fractions, /*coupling=*/0.1, /*curvature=*/0.4, /*quartic=*/1.0,
            seed);
        auto s = model.solver();
        int iterations = 0, diis_here = 0, damping = 0, late_here = 0;
        s.logger([&](int, const std::string & msg) {
          int number;
          if (std::sscanf(msg.c_str(), " Iteration %d:", &number) == 1)
            iterations = number;
          if (msg.find("Optimal damping step") != std::string::npos) ++damping;
          if (msg.find("DIIS step") != std::string::npos) {
            ++diis_here;
            if (damping > 1) ++late_here;
          }
          if (msg.find("returned to an earlier density") != std::string::npos)
            ++returns;
        });
        s.set(std::string("verbosity"), 5);
        s.set(std::string("maximum_iterations"), 60);
        s.set(std::string("methods"), std::string(methods));
        s.initialize_with_fock(model.guess);
        s.run();
        ++runs;
        // Without rotation steps the last digits of the gradient can be
        // out of reach
        if (std::abs(s.get_energy()) < 1e-8 && s.diis_error_norm() < 1e-6)
          ++settled;
        diis += diis_here;
        late += late_here;
        steps += iterations;
      }
  std::printf("  fractional minima: %d DIIS steps in %d iterations, %d of "
              "them late, %d returns to an earlier density, %d of %d runs "
              "at the minimum\n", diis, steps, late, returns, settled, runs);
  // Off once the occupations are known to be fractional, which the second
  // damping step shows at the latest
  REQUIRE(diis > 0);
  REQUIRE(late == 0);
  REQUIRE(returns > 0);
  REQUIRE(settled == runs);
}

/// When every method has failed, the run may move to an earlier density
/// with a smaller gradient, but not to one that is higher in energy. The
/// history of a wide shell holds fillings that are.
void check_stalled_run_stays_low() {
  double worst = 0;
  int stalled = 0;
  for (int seed : {1, 2, 3}) {
    const ooo_models::DegenerateShell model(
        /*width=*/6, /*particles=*/3, ooo_models::Shell::fractional, seed);
    double energy[2];
    for (int i : {0, 1}) {
      auto s = model.solver();
      s.logger([&](int, const std::string & msg) {
        if (msg.find("All allowed SCF methods failed") != std::string::npos)
          ++stalled;
      });
      s.set(std::string("verbosity"), 1);
      s.set(std::string("methods"),
            std::string(i ? "DIIS + ODA" : "ODA + LBFGS"));
      s.initialize_with_fock(model.guess(/*start=*/1));
      s.run();
      energy[i] = s.get_energy();
    }
    worst = std::max(worst, energy[1] - energy[0]);
  }
  std::printf("  stalled runs: %d, up to %.1e above the runs with rotation "
              "steps\n", stalled, worst);
  REQUIRE(stalled > 0);
  REQUIRE(worst < 1e-3);
}

/// A shell too wide for its fillings to be searched starts out evenly
/// filled, and the occupation refinement alone has to divide it. With
/// site energies e_i and repulsions U_i the exact occupations are
/// n_i = (mu - e_i) / U_i, further from the even filling than the
/// refinement could go in steps of its initial size.
void check_wide_shell_is_divided_fully() {
  for (int n : {7, 8})
    for (const char * methods : {"ODA + ARH", "ODA + LBFGS", "ODA + CG"}) {
      Vector<double> e(n), U(n);
      e(0) = -2.0;
      U(0) = 0.1;
      double inverse = 0.0, weighted = 0.0;
      for (int i = 1; i < n; ++i) {
        e(i) = -0.5 + 2e-4 * (i - 1);
        U(i) = 0.1 * (1.0 + 0.1 * i);
        inverse += 1.0 / U(i);
        weighted += e(i) / U(i);
      }
      const double particles = n - 4.0;
      const double mu = (particles - 1.0 + weighted) / inverse;
      double exact = e(0) + 0.5 * U(0);
      for (int i = 1; i < n; ++i) {
        const double ni = (mu - e(i)) / U(i);
        exact += e(i) * ni + 0.5 * U(i) * ni * ni;
      }
      const FockBuilder<double, double> fock =
        [&](const DensityMatrix<double, double> & dm) {
          const Vector<double> d = (dm.first[0] * dm.second[0].asDiagonal()
                                    * dm.first[0].transpose()).diagonal();
          const Vector<double> levels = e + U.cwiseProduct(d);
          return FockBuilderReturn<double, double>(
              e.dot(d) + 0.5 * U.dot(d.cwiseProduct(d)),
              {Matrix<double>(levels.asDiagonal())});
        };
      Matrix<double> guess(n, n);
      for (int p = 0; p < n; ++p)
        for (int q = 0; q < n; ++q)
          guess(p, q) = std::cos(3.0 * (p + 1) * (q + 1));
      SCFSolver<double, double> s(IndexVector::Ones(1), Vector<double>::Ones(1),
                                  Vector<double>::Constant(1, particles), fock,
                                  {"block"});
      s.set(std::string("verbosity"), 0);
      s.set(std::string("methods"), std::string(methods));
      s.initialize_with_fock({guess});
      s.run();
      std::printf("  wide shell, %d orbitals, %s: %.3e above the minimum, "
                  "%d builds\n", n, methods, s.get_energy() - exact,
                  (int) s.get_int("number_of_fock_evaluations"));
      REQUIRE(s.converged());
      REQUIRE(std::abs(s.get_energy() - exact) < 1e-8);
    }
}

/// Starts from converged orbitals whose occupations can still gain, but
/// less than is worth resuming for. The check must leave them converged:
/// the step it tries changes the occupations without relaxing the
/// orbitals, which here couple to them.
void check_small_gain_keeps_convergence() {
  const double shift = 6e-5, H = 2.32, K = 2.0, coupling = 0.8;
  Vector<double> e(3);
  e << -0.5, -0.5, 0.5;
  const FockBuilder<double, double> fock =
    [&](const DensityMatrix<double, double> & dm) {
      std::vector<Matrix<double>> D(2), F(2);
      for (int l = 0; l < 2; ++l)
        D[l] = dm.first[l] * dm.second[l].asDiagonal()
               * dm.first[l].transpose();
      const double u = D[0](0, 0) - D[0](1, 1);
      const double x = 2.0 * D[0](0, 2);
      F[0] = e.asDiagonal();
      F[0](0, 0) += H * u + coupling * x;
      F[0](1, 1) -= H * u + coupling * x;
      F[0](0, 2) += K * x + coupling * (u - shift);
      F[0](2, 0) = F[0](0, 2);
      F[1] = Matrix<double>::Identity(2, 2);
      return FockBuilderReturn<double, double>(
          e.dot(D[0].diagonal()) + D[1].trace() + 0.5 * H * u * u
          + 0.5 * K * x * x + coupling * (u - shift) * x, F);
    };
  SCFSolver<double, double> s(IndexVector::Constant(1, 2),
                              Vector<double>::Ones(2),
                              Vector<double>::Constant(1, 0.5), fock,
                              {"b0", "b1"});
  s.set(std::string("verbosity"), 0);
  Vector<double> fixed(2);
  fixed << 0.5, 0.0;
  s.fixed_number_of_particles_per_block(fixed);
  Vector<double> n0(3);
  n0 << 0.25 + 0.5 * shift, 0.25 - 0.5 * shift, 0.0;
  s.initialize_with_orbitals(
      {Matrix<double>::Identity(3, 3), Matrix<double>::Identity(2, 2)},
      {n0, Vector<double>::Zero(2)});
  REQUIRE(s.converged());
  REQUIRE(s.fermi_level_error() > 1e-4);
  s.run();
  std::printf("  small gain: orbital gradient %.3e after the run\n",
              s.diis_error_norm());
  REQUIRE(s.converged());
}

/// Two particle types that do not interact. The orbitals of the first
/// repel their own particles and share them; those of the second attract
/// them, so that equal orbital energies are a maximum there. The descent of
/// the first type may not hide the climb of the second.
void check_shared_and_whole_fillings() {
  const double shared = 4.5e-3, whole = 1.5e-3;
  Vector<double> side(6);
  side << -1, -1, -1, 1, 1, 1;
  const FockBuilder<double, double> fock =
    [&](const DensityMatrix<double, double> & dm) {
      std::vector<Matrix<double>> F(2);
      double E = 0.0;
      for (int t = 0; t < 2; ++t) {
        F[t] = dm.first[t] * dm.second[t].asDiagonal()
               * dm.first[t].transpose();
        const Vector<double> d = F[t].diagonal();
        E += 0.5 * (F[t].squaredNorm() - d.squaredNorm());
        if (t == 0) {
          const Vector<double> x = d.array() - 0.5;
          E += shared * side.dot(d) + 0.05 * x.squaredNorm();
          F[t].diagonal() = shared * side + 0.1 * x;
        } else {
          E += whole * side.dot(d) - 0.2 * d.squaredNorm();
          F[t].diagonal() = whole * side - 0.4 * d;
        }
      }
      return FockBuilderReturn<double, double>(E, F);
    };
  const double exact = -30.0 * shared * shared - 3.0 * whole - 0.6;
  for (const char * methods : {"ODA + LBFGS", "ODA + CG", "ODA + ARH"}) {
    SCFSolver<double, double> s(IndexVector::Ones(2), Vector<double>::Ones(2),
                                Vector<double>::Constant(2, 3.0), fock,
                                {"shared", "whole"});
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string(methods));
    s.initialize_with_orbitals(
        {Matrix<double>::Identity(6, 6), Matrix<double>::Identity(6, 6)},
        {Vector<double>::Constant(6, 0.5), 0.5 - 0.005 * side.array()});
    s.run();
    std::printf("  shared and whole fillings, %s: %.3e above the minimum\n",
                methods, s.get_energy() - exact);
    REQUIRE(s.converged());
    REQUIRE(std::abs(s.get_energy() - exact) < 1e-8);
  }
}

/// Orbitals of one block that share particles unequally have to be rotated
/// among themselves, one rotation for each pair, before the next damping
/// step can divide the particles any better.
void check_shell_orbitals_are_relaxed() {
  int converged = 0, runs = 0;
  size_t most_rotations = 0;
  for (int width : {3, 4, 5})
    for (int particles : {1, 2})
      for (const char * methods : {"ODA + LBFGS", "ODA + CG"}) {
        const ooo_models::DegenerateShell model(
            width, particles, ooo_models::Shell::fractional, /*seed=*/1);
        auto s = model.solver();
        // The orbitals are relaxed fully while no such pair exists
        const int limit = s.get_int("maximum_iterations");
        bool relaxing = false;
        s.logger([&, limit](int, const std::string & msg) {
          if (msg.find("Optimal damping step") != std::string::npos)
            relaxing = false;
          int remaining;
          if (std::sscanf(msg.c_str(), "L-BFGS step (%d remaining", &remaining)
                != 1 || width != 5)
            return;
          if (remaining == limit) relaxing = true;
          if (!relaxing)
            most_rotations = std::max(most_rotations, (size_t) remaining);
        });
        s.set(std::string("verbosity"), 5);
        s.set(std::string("methods"), std::string(methods));
        s.initialize_with_fock(model.guess(/*start=*/1));
        s.run();
        ++runs;
        if (s.converged()) ++converged;
      }
  std::printf("  fractional shells: %d of %d runs converged, up to %zu "
              "rotations per damping step\n", converged, runs, most_rotations);
  REQUIRE(converged == runs);
  REQUIRE(most_rotations == 10);
}

/// In a shell too wide to search, the damping steps need the iterations:
/// relaxing every pair of orbitals after each would use them all up.
void check_wide_shell_keeps_damping() {
  int converged = 0, runs = 0;
  for (int seed : {1, 2, 3, 4})
    for (int start : {1, 2, 3}) {
      const ooo_models::DegenerateShell model(
          /*width=*/16, /*particles=*/3, ooo_models::Shell::fractional, seed);
      auto s = model.solver();
      s.set(std::string("verbosity"), 0);
      s.set(std::string("methods"), std::string("ODA + LBFGS"));
      s.initialize_with_fock(model.guess(start));
      s.run();
      ++runs;
      if (s.converged()) ++converged;
    }
  std::printf("  wide shells: %d of %d runs converged\n", converged, runs);
  REQUIRE(2 * converged > runs);
}

/// A pair of complex orbitals mixes with a real and an imaginary amplitude,
/// here with different curvatures.
void check_complex_shell_orbitals_are_relaxed() {
  typedef std::complex<double> Complex;
  using namespace OpenOrbitalOptimizer;
  int converged = 0, runs = 0;
  for (int seed : {1, 2, 3})
    for (int start : {1, 2, 3, 4}) {
      const ooo_models::DegenerateShell model(
          /*width=*/3, /*particles=*/2, ooo_models::Shell::fractional, seed);
      const Index n = model.h.rows();
      Matrix<Complex> h = model.h.cast<Complex>();
      ooo_models::Sequence next{(unsigned long long) (77 * seed + 3)};
      for (int i = 0; i < 9; ++i) next();
      for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < i; ++j) {
          const Complex x(0, 0.02 * next());
          h(i, j) += x;
          h(j, i) -= x;
        }
      const FockBuilder<Complex, double> fock =
          [&](const DensityMatrix<Complex, double> & dm) {
            const Matrix<Complex> D = dm.first[0]
                * dm.second[0].cast<Complex>().asDiagonal()
                * dm.first[0].adjoint();
            const Vector<double> d = D.diagonal().real(), v = model.J * d;
            Matrix<Complex> F = h;
            double E = (h * D).trace().real() + 0.5 * d.dot(v);
            for (Index i = 0; i < n; ++i)
              for (Index j = 0; j < n; ++j) {
                if (i == j) {
                  F(i, i) += v(i);
                  continue;
                }
                const double re = D(i, j).real(), im = D(i, j).imag();
                E += 0.05 * re * re + 0.25 * im * im;
                F(i, j) += Complex(0.1 * re, 0.5 * im);
              }
            return FockBuilderReturn<Complex, double>(E, {F});
          };
      SCFSolver<Complex, double> s(
          IndexVector::Ones(1), Vector<double>::Ones(1),
          Vector<double>::Constant(1, model.particles), fock, {"a"});
      s.set(std::string("verbosity"), 0);
      s.set(std::string("methods"), std::string("ODA + LBFGS"));
      s.initialize_with_fock({model.guess(start)[0].cast<Complex>()});
      s.run();
      ++runs;
      if (s.converged()) ++converged;
    }
  std::printf("  complex shells: %d of %d runs converged\n", converged, runs);
  REQUIRE(4 * converged > 3 * runs);
}

/// The energy is far from quadratic, so whole-number fillings say little
/// about it near the minimum. The damping step has to learn from the trials
/// that fail. Repeating them leaves particles in high orbitals.
void check_damping_learns_from_failed_trials() {
  struct Case {
    std::vector<double> fractions;
    double quartic;
    int seed;
    const char * methods;
  };
  int converged = 0, runs = 0, builds = 0;
  for (const auto & c : std::vector<Case>{
         {{0.8, 0.2}, 10.0, 6, "DIIS + ODA + LBFGS"},
         {{0.4, 0.6}, 1.0, 2, "DIIS + ODA + LBFGS"},
         {{0.7, 0.6, 0.4, 0.3}, 1.0, 1, "DIIS + ODA + LBFGS"},
         {{0.7, 0.6, 0.4, 0.3}, 10.0, 2, "DIIS + ODA + LBFGS"},
         // Here a shorter step often succeeds where the full one failed
         {{0.7, 0.6, 0.4, 0.3}, 30.0, 1, "DIIS + ODA + LBFGS"},
         {{0.7, 0.6, 0.4, 0.3}, 30.0, 2, "DIIS + ODA + LBFGS"},
         {{0.7, 0.6, 0.4, 0.3}, 30.0, 8, "DIIS + ODA + LBFGS"},
         {{0.7, 0.6, 0.4, 0.3}, 30.0, 13, "DIIS + ODA + LBFGS"},
         {{0.8, 0.2}, 3.0, 1, "ODA + ARH"},
         {{0.8, 0.2}, 3.0, 2, "ODA + ARH"}}) {
    const ooo_models::FractionalMinimum model(
        c.fractions, /*coupling=*/0.1, /*curvature=*/0.4, c.quartic, c.seed);
    auto s = model.solver();
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string(c.methods));
    s.initialize_with_fock(model.guess);
    s.run();
    ++runs;
    if (s.converged() && std::abs(s.get_energy()) < 1e-8) ++converged;
    builds += s.get_int("number_of_fock_evaluations");
  }
  std::printf("  far from quadratic: %d of %d runs reached the minimum, %d "
              "builds\n", converged, runs, builds);
  REQUIRE(converged == runs);
}

/// The occupation search at the end of a run leaves out the converged
/// density, which lies below everything it can find until the orbitals are
/// relaxed. Its trials have to be judged against its own starting point, or
/// all of them fail. The energy is quadratic, so the first one is right.
void check_final_search_accepts_its_steps() {
  int searches = 0, failed = 0, converged = 0;
  for (int seed : {1, 2, 3}) {
    const ooo_models::DegenerateShell model(
        /*width=*/5, /*particles=*/2, ooo_models::Shell::fractional, seed);
    auto s = model.solver();
    s.logger([&](int, const std::string & msg) {
      if (msg.find("alternating instead") != std::string::npos) ++searches;
      if (msg.find("at scale") != std::string::npos
          && msg.find("(accepted)") == std::string::npos) ++failed;
    });
    s.set(std::string("verbosity"), 10);
    s.set(std::string("methods"), std::string("ODA + LBFGS"));
    s.initialize_with_fock(model.guess(/*start=*/1));
    s.run();
    if (s.converged()) ++converged;
  }
  std::printf("  final search: %d searches, %d failed trials\n", searches,
              failed);
  REQUIRE(converged == 3);
  REQUIRE(searches > 0);
  REQUIRE(failed < 100);
}

/// With one open orbital per block no rotation competes with the damping
/// step, so the orbitals are relaxed before the occupations change again.
void check_orbitals_are_relaxed_between_damping() {
  for (const char * methods : {"ODA + ARH", "ODA + LBFGS", "ODA + CG"}) {
    int converged = 0, runs = 0, series = 0, longest = 0, builds = 0;
    for (int seed = 1; seed <= 6; ++seed) {
      const ooo_models::FractionalMinimum model(
          {0.7, 0.6, 0.4, 0.3}, /*coupling=*/0.1, /*curvature=*/0.4,
          /*quartic=*/1.0, seed);
      auto s = model.solver();
      s.logger([&](int, const std::string & msg) {
        if (msg.find("Optimal damping step") != std::string::npos) series = 0;
        if (msg.find("remaining in burst") != std::string::npos)
          longest = std::max(longest, ++series);
      });
      s.set(std::string("verbosity"), 5);
      s.set(std::string("methods"), std::string(methods));
      s.initialize_with_fock(model.guess);
      s.run();
      ++runs;
      if (s.converged() && std::abs(s.get_energy()) < 1e-8) ++converged;
      builds += s.get_int("number_of_fock_evaluations");
    }
    std::printf("  one open orbital per block, %s: %d of %d runs converged, "
                "up to %d rotations in a row, %d builds\n", methods, converged,
                runs, longest, builds);
    REQUIRE(converged == runs);
    REQUIRE(longest > 1);
  }
}

/// Wherever the iteration limit cuts a run off, a run that reports
/// convergence has to be at the minimum: the occupations are settled also
/// when the orbital gradient converges on the last iteration.
void check_convergence_on_the_last_iteration() {
  int converged = 0, high = 0, runs = 0;
  double worst = 0;
  for (const char * methods : {"ODA + CG", "ODA + LBFGS", "DIIS + ODA + LBFGS"})
    for (int seed : {1, 2, 3}) {
      const ooo_models::DegenerateShell model(
          /*width=*/5, /*particles=*/2, ooo_models::Shell::fractional, seed);
      const auto run = [&](int limit) {
        auto s = model.solver();
        s.set(std::string("verbosity"), 0);
        s.set(std::string("methods"), std::string(methods));
        s.set(std::string("maximum_iterations"), limit);
        s.initialize_with_fock(model.guess(/*start=*/1));
        s.run();
        return std::make_pair(s.converged(), s.get_energy());
      };
      const auto reference = run(1000);
      REQUIRE(reference.first);
      for (int limit = 1; limit <= 128; ++limit) {
        const auto result = run(limit);
        ++runs;
        if (!result.first) continue;
        ++converged;
        const double error = result.second - reference.second;
        worst = std::max(worst, error);
        if (error > 1e-8) ++high;
      }
    }
  std::printf("  iteration limits: %d of %d runs converged, %d of them above "
              "the minimum, by up to %.1e\n", converged, runs, high, worst);
  REQUIRE(converged > 0);
  REQUIRE(high == 0);
}

/// Orbitals alone in their blocks have no gradient, so every iteration
/// settles the occupations. The one that uses up the limit is not repeated
/// after it, and the energy reported last is the one handed back.
void check_occupations_are_settled_once() {
  // x particles in the second block have the energy
  // 0.03 x - 0.25 (x - 0.3)^2 + 5 (x - 0.3)^4
  const FockBuilder<double, double> fock =
    [](const DensityMatrix<double, double> & dm) {
      const double x = dm.second[1](0), y = x - 0.3;
      return FockBuilderReturn<double, double>(
          0.03 * x - 0.25 * y * y + 5.0 * y * y * y * y,
          {Matrix<double>::Zero(1, 1),
           Matrix<double>::Constant(1, 1, 0.03 - 0.5 * y + 20.0 * y * y * y)});
    };
  for (int limit : {1, 2}) {
    SCFSolver<double, double> s(IndexVector::Constant(1, 2),
                                Vector<double>::Ones(2), Vector<double>::Ones(1),
                                fock, {"a", "b"});
    int iterations = 0, unsettled = 0;
    double reported = 0.0;
    s.logger([&](int, const std::string & msg) {
      int n;
      if (std::sscanf(msg.c_str(), " Iteration %d:", &n) == 1) ++iterations;
      if (std::sscanf(msg.c_str(), "Out of iterations at energy %lf",
                      &reported) == 1) ++unsettled;
    });
    s.set(std::string("verbosity"), 1);
    s.set(std::string("maximum_iterations"), limit);
    s.initialize_with_fock({Matrix<double>::Zero(1, 1),
                            Matrix<double>::Ones(1, 1)});
    s.run();
    std::printf("  settling the occupations: %d iterations with a limit of "
                "%d\n", iterations, limit);
    REQUIRE(iterations == limit);
    REQUIRE(unsettled == 1);
    REQUIRE(std::abs(reported - s.get_energy()) < 1e-9);
  }
}

/// Relaxing the orbitals stops when the occupations have more to gain, so
/// that the run does not use up its iterations on tiny rotations.
void check_relaxation_leaves_iterations() {
  int converged = 0, runs = 0, worst = 0;
  for (const char * methods : {"ODA + CG", "DIIS + ODA + LBFGS"})
    for (double quartic : {3.0, 10.0})
      for (int seed = 1; seed <= 6; ++seed) {
        const ooo_models::FractionalMinimum model(
            {0.4, 0.6}, /*coupling=*/0.1, /*curvature=*/0.4, quartic, seed);
        auto s = model.solver();
        int iteration = 0;
        s.logger([&](int, const std::string & msg) {
          int n;
          if (std::sscanf(msg.c_str(), " Iteration %d:", &n) == 1) iteration = n;
        });
        s.set(std::string("verbosity"), 5);
        s.set(std::string("methods"), std::string(methods));
        s.initialize_with_fock(model.guess);
        s.run();
        ++runs;
        if (s.converged() && std::abs(s.get_energy()) < 1e-8) ++converged;
        worst = std::max(worst, iteration);
      }
  std::printf("  relaxation: %d of %d runs converged, in up to %d iterations\n",
              converged, runs, worst);
  REQUIRE(converged == runs);
}

/// A damping step that has lowered the energy a lot must not spend Fock
/// builds on a last small gain after a refinement has failed: the orbitals
/// have to be relaxed first.
void check_small_gains_are_left() {
  int failed = 0, little = 0, wasted = 0, converged = 0, runs = 0;
  for (double quartic : {3.0, 10.0})
    for (int seed = 1; seed <= 6; ++seed) {
      const ooo_models::FractionalMinimum model(
          {0.8, 0.2}, /*coupling=*/1.0, /*curvature=*/0.4, quartic, seed);
      auto s = model.solver();
      double gain = 0;
      bool finished = false;
      s.logger([&](int, const std::string & msg) {
        if (msg.find("Optimal damping step") != std::string::npos) {
          gain = 0;
          finished = false;
        }
        const bool accepted = msg.find("(accepted)") != std::string::npos;
        const size_t at = msg.find("change ");
        if (at == std::string::npos) return;
        const double change = std::atof(msg.c_str() + at + 7);
        if (msg.find("at scale") != std::string::npos && accepted)
          gain = -change;
        double step, predicted, actual;
        int refit;
        if (std::sscanf(msg.c_str(), "ODA refit %d: |dlambda|_inf = %lf, "
                        "model E = %lf, actual E = %lf", &refit, &step,
                        &predicted, &actual) != 4)
          return;
        if (finished) ++wasted;
        if (accepted) {
          gain -= change;
        } else {
          ++failed;
          // The energy before the refinement is actual - change. The factor
          // leaves room for the digits lost in printing.
          finished = actual - change - predicted < 0.009 * gain;
          if (finished) ++little;
        }
      });
      s.set(std::string("verbosity"), 10);
      s.set(std::string("methods"), std::string("ODA + LBFGS"));
      s.initialize_with_fock(model.guess);
      s.run();
      ++runs;
      if (s.converged()) ++converged;
    }
  std::printf("  small gains: %d failed refinements, %d of them with little "
              "left to gain, %d builds after those, %d of %d runs converged\n",
              failed, little, wasted, converged, runs);
  REQUIRE(little > 0);
  REQUIRE(wasted == 0);
  REQUIRE(converged == runs);
}

}  // namespace

int main() {
  check_converged_means_minimum();
  check_refinement_is_finished();
  check_slow_refinement_is_finished();
  check_diis_stands_down();
  check_stalled_run_stays_low();
  check_wide_shell_is_divided_fully();
  check_small_gain_keeps_convergence();
  check_shared_and_whole_fillings();
  check_shell_orbitals_are_relaxed();
  check_wide_shell_keeps_damping();
  check_complex_shell_orbitals_are_relaxed();
  check_damping_learns_from_failed_trials();
  check_final_search_accepts_its_steps();
  check_orbitals_are_relaxed_between_damping();
  check_relaxation_leaves_iterations();
  check_convergence_on_the_last_iteration();
  check_occupations_are_settled_once();
  check_small_gains_are_left();
  if (ooo_test::failures) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All checks passed\n");
  return 0;
}
