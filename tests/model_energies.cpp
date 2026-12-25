/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Checks the model energies themselves: their Fock matrices have to be the
// derivatives of their energies, FractionalMinimum has to have its minimum
// where it says, and each kind of DegenerateShell has to have the kind of
// solution it is named after.

#include "model_energies.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace ooo_models;

/// Density matrices as the solver would pass them
DensityMatrix<double, double> diagonalised(
    const std::vector<Matrix<double>> & D) {
  DensityMatrix<double, double> dm;
  for (const auto & block : D) {
    Eigen::SelfAdjointEigenSolver<Matrix<double>> es(block);
    dm.first.push_back(es.eigenvectors());
    dm.second.push_back(es.eigenvalues());
  }
  return dm;
}

template <typename Model>
void check_derivative(const Model & model, std::vector<Matrix<double>> D) {
  Sequence next{17};
  std::vector<Matrix<double>> X;
  for (auto & block : D) {
    Matrix<double> A(block.rows(), block.cols());
    for (Eigen::Index i = 0; i < A.size(); ++i) A(i) = next();
    X.push_back(A + A.transpose());
    // Away from any special point
    block += 0.05 * X.back();
  }
  const auto fock = model(diagonalised(D)).second;
  double analytic = 0.0;
  for (size_t b = 0; b < D.size(); ++b)
    analytic += fock[b].cwiseProduct(X[b]).sum();
  auto energy = [&](double step) {
    auto displaced = D;
    for (size_t b = 0; b < D.size(); ++b) displaced[b] += step * X[b];
    return model(diagonalised(displaced)).first;
  };
  const double h = 1e-4;
  const double numerical = (energy(h) - energy(-h)) / (2.0 * h);
  REQUIRE(std::abs(numerical - analytic) < 1e-6);
}

void check_fractional_minimum() {
  for (int seed : {1, 2, 3}) {
    const FractionalMinimum model({0.7, 0.6, 0.4, 0.3}, 0.1, 0.4, 3.0, seed);
    check_derivative(model, model.D);
    const auto at_minimum = model(diagonalised(model.D));
    REQUIRE(std::abs(at_minimum.first) < 1e-12);
    double particles = 0.0;
    for (size_t b = 0; b < model.D.size(); ++b) {
      REQUIRE((at_minimum.second[b] - model.F[b]).norm() < 1e-12);
      REQUIRE((model.F[b] * model.D[b] - model.D[b] * model.F[b]).norm()
              < 1e-12);
      particles += model.D[b].trace();
    }
    REQUIRE(std::abs(particles - model.particles) < 1e-12);
  }
}

void check_degenerate_shells() {
  for (Shell kind : {Shell::gapped, Shell::integer, Shell::fractional})
    for (int seed : {1, 2, 3}) {
      const DegenerateShell model(4, 2, kind, seed);
      check_derivative(model, {Matrix<double>(
          0.4 * Matrix<double>::Identity(7, 7))});

      // The most fractional orbital of the lowest solution found
      double lowest = 0.0, fractional = 0.0;
      for (int start : {1, 2, 3, 4}) {
        auto s = model.solver();
        s.set(std::string("verbosity"), 0);
        s.set(std::string("methods"), std::string("ODA + ARH"));
        s.initialize_with_fock(model.guess(start));
        s.run();
        if (!s.converged() || (start > 1 && s.get_energy() >= lowest)) continue;
        lowest = s.get_energy();
        const Vector<double> n = s.get_orbital_occupations()[0];
        fractional = (n.array() * (1.0 - n.array())).maxCoeff();
      }
      std::printf("  shell kind %d, seed %d: E = %.8f, n(1-n) up to %.1e\n",
                  (int) kind, seed, lowest, fractional);
      REQUIRE(lowest < 0.0);
      if (kind == Shell::fractional) REQUIRE(fractional > 1e-2);
      else REQUIRE(fractional < 1e-4);
    }
}

}  // namespace

int main() {
  check_fractional_minimum();
  check_degenerate_shells();
  if (ooo_test::failures) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All checks passed\n");
  return 0;
}
