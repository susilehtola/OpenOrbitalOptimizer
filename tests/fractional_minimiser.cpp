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
// E = 0. A converged run has to end there.

#include <openorbitaloptimizer/scfsolver.hpp>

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

}  // namespace

int main() {
  check_converged_means_minimum();
  if (ooo_test::failures) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All checks passed\n");
  return 0;
}
