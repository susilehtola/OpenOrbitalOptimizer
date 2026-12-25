/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Runs the solver on energies whose minimum is known exactly and has
// fractional occupations. Choosing a density matrix D* and a Fock matrix
// F* that share their orbitals, with the fractional ones degenerate at
// the Fermi level, the energy
//
//   E(D) = tr F* d + 1/2 sum_k a_k tr(A_k d)^2 + 1/4 sum_k b_k tr(A_k d)^4,
//   d = D - D*,
//
// has the Fock matrix F* at D*, which is therefore stationary. With
// a_k, b_k >= 0 the energy is convex and D* is its global minimum, with
// E = 0. A converged run has to end there. Two smaller models check how
// the run ends when the occupations are what is left to settle.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "test_common.hpp"

namespace {

using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Vector;

/// Numbers in (-1, 1) that are the same on every platform, which the
/// distributions of the standard library are not.
struct Sequence {
  unsigned long long state;
  double operator()() {
    state = (state * 1103515245ULL + 12345ULL) % 2147483648ULL;
    return 2.0 * (state + 0.5) / 2147483648.0 - 1.0;
  }
};

/// Every block has one full orbital, one at the Fermi level and four
/// empty ones, and the blocks share the particles.
struct Model {
  std::vector<Matrix<double>> D, F, guess;
  std::vector<std::vector<Matrix<double>>> A;
  double a, b, particles = 0.0;

  Model(const std::vector<double> & fractions, double coupling,
        double curvature, double quartic, int seed) {
    Sequence next{(unsigned long long) seed};
    for (int i = 0; i < 10; ++i) next();
    const int n = 6;
    std::vector<Matrix<double>> C;
    auto symmetric = [&](auto && scale) {
      Matrix<double> X(n, n);
      for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) X(i, j) = X(j, i) = scale(i, j) * next();
      return X;
    };
    for (double fraction : fractions) {
      Eigen::SelfAdjointEigenSolver<Matrix<double>> es(
          symmetric([](int, int) { return 1.0; }));
      C.push_back(es.eigenvectors());
      Vector<double> occupation = Vector<double>::Zero(n), energy(n);
      occupation(0) = 1.0;
      occupation(1) = fraction;
      energy(0) = -0.65 + 0.25 * next();
      energy(1) = 0.0;
      for (int i = 2; i < n; ++i) energy(i) = 0.9 + 0.6 * next();
      D.push_back(C.back() * occupation.asDiagonal() * C.back().transpose());
      F.push_back(C.back() * energy.asDiagonal() * C.back().transpose());
      particles += occupation.sum();
    }
    const int terms = (int) fractions.size() * n * (n + 1) / 2;
    for (int k = 0; k < terms; ++k) {
      A.emplace_back();
      for (const auto & c : C)
        A.back().push_back(c * symmetric([&](int i, int j) {
          return 1.7 * (i == 1 && j == 1 ? 1.0 : coupling);
        }) * c.transpose());
    }
    a = curvature / terms;
    b = quartic * a;
    for (const auto & f : F)
      guess.push_back(f + symmetric([](int, int) { return 0.17; }));
  }

  FockBuilderReturn<double, double>
  operator()(const DensityMatrix<double, double> & dm) const {
    std::vector<Matrix<double>> fock = F, d;
    double energy = 0.0;
    for (size_t l = 0; l < F.size(); ++l) {
      d.push_back(dm.first[l] * dm.second[l].asDiagonal()
                  * dm.first[l].transpose() - D[l]);
      energy += F[l].cwiseProduct(d[l]).sum();
    }
    for (const auto & Ak : A) {
      double t = 0.0;
      for (size_t l = 0; l < d.size(); ++l) t += Ak[l].cwiseProduct(d[l]).sum();
      energy += 0.5 * a * t * t + 0.25 * b * t * t * t * t;
      for (size_t l = 0; l < d.size(); ++l)
        fock[l] += (a * t + b * t * t * t) * Ak[l];
    }
    return {energy, fock};
  }
};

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
            Model model(fractions, /*coupling=*/0.1, /*curvature=*/0.4,
                        quartic, seed);
            const Eigen::Index blocks = (Eigen::Index) fractions.size();
            IndexVector blocks_per_particle(1);
            blocks_per_particle(0) = blocks;
            Vector<double> number(1);
            number(0) = model.particles;
            SCFSolver<double, double> s(
                blocks_per_particle, Vector<double>::Ones(blocks), number,
                [&](const DensityMatrix<double, double> & dm) {
                  return model(dm);
                },
                std::vector<std::string>(fractions.size(), "block"));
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
      Model model({0.7, 0.6, 0.4, 0.3}, /*coupling=*/0.1, /*curvature=*/0.4,
                  /*quartic=*/10.0, seed);
      SCFSolver<double, double> s(
          IndexVector::Constant(1, 4), Vector<double>::Ones(4),
          Vector<double>::Constant(1, model.particles),
          [&](const DensityMatrix<double, double> & dm) { return model(dm); },
          std::vector<std::string>(4, "block"));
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

}  // namespace

int main() {
  check_converged_means_minimum();
  check_refinement_is_finished();
  check_slow_refinement_is_finished();
  check_wide_shell_is_divided_fully();
  check_small_gain_keeps_convergence();
  if (ooo_test::failures) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All checks passed\n");
  return 0;
}
