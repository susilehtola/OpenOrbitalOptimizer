/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#ifndef OPENORBITALOPTIMIZER_TEST_MODEL_ENERGIES_HPP
#define OPENORBITALOPTIMIZER_TEST_MODEL_ENERGIES_HPP

// Model energies for testing and tuning the solver without a quantum
// chemistry code. They are cheap, their difficulty can be adjusted, and
// they are the same on every platform.
//
//  * FractionalMinimum: the global minimum is known exactly and has
//    fractional occupations.
//  * DegenerateShell: a shell of close-lying orbitals whose solution has
//    a gap, or is whole-numbered or fractional without one.
//
// ``solver()`` sets either one up for the solver, which is all that is
// needed for a run:
//
//   const ooo_models::DegenerateShell model(5, 2, ooo_models::Shell::gapped, 1);
//   auto s = model.solver();
//   s.set(std::string("methods"), std::string("ODA + LBFGS"));
//   s.initialize_with_fock(model.guess(1));
//   s.run();

#include <openorbitaloptimizer/scfsolver.hpp>

#include <string>
#include <vector>

namespace ooo_models {

using OpenOrbitalOptimizer::DensityMatrix;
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

/// Convex energy whose minimum is known. Choosing a density matrix D* and a
/// Fock matrix F* that share their orbitals, with the fractional ones
/// degenerate at the Fermi level, the energy
///
///   E(D) = tr F* d + 1/2 sum_k a tr(A_k d)^2 + 1/4 sum_k b tr(A_k d)^4,
///   d = D - D*,
///
/// has the Fock matrix F* at D*, which is therefore stationary. With
/// a, b >= 0 the energy is convex and D* is its global minimum, with
/// E = 0.
///
/// Every block has one full orbital, one at the Fermi level and four
/// empty ones, and the blocks share the particles.
///
/// ``fractions`` are the occupations at the Fermi level, one per block.
/// ``coupling`` sets how strongly the orbitals respond to them,
/// ``curvature`` how stiff the energy is, and ``quartic`` how far it is
/// from a quadratic one, which the damping step models exactly.
struct FractionalMinimum {
  std::vector<Matrix<double>> D, F, guess;
  std::vector<std::vector<Matrix<double>>> A;
  double a, b, particles = 0.0;

  FractionalMinimum(const std::vector<double> & fractions, double coupling,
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

  SCFSolver<double, double> solver() const {
    const Eigen::Index blocks = (Eigen::Index) F.size();
    return SCFSolver<double, double>(
        IndexVector::Constant(1, blocks), Vector<double>::Ones(blocks),
        Vector<double>::Constant(1, particles), *this,
        std::vector<std::string>(F.size(), "block"));
  }
};

/// What the solution of a DegenerateShell looks like
enum class Shell {
  gapped,    ///< the levels are spread out, and only the guess is degenerate
  integer,   ///< close-lying levels that attract their own particles, so
             ///< that whole-number fillings are lowest; many of them are
             ///< local minima
  fractional ///< close-lying levels that repel their own particles, so that
             ///< the particles are shared
};

/// One block with a full core orbital, a shell of ``width`` close-lying
/// orbitals sharing ``shell_particles``, and two empty orbitals. The energy
/// is tr(hD) + d.J.d/2 + k |D - diag(d)|^2, where d is the diagonal of D.
/// The last term is there for fractional solutions only: without it, one
/// orbital spread over the shell would share the particles just as well.
/// The minimum is not known beforehand: compare to the lowest energy of
/// several runs.
struct DegenerateShell {
  Matrix<double> h, J;
  int width;
  double particles, k;

  DegenerateShell(int width, double shell_particles, Shell kind, int seed)
      : width(width), particles(1.0 + shell_particles),
        k(kind == Shell::fractional ? 0.1 : 0.0) {
    Sequence next{(unsigned long long) (1000 * width + seed)};
    for (int i = 0; i < 10; ++i) next();
    const int n = width + 3;
    Matrix<double> A(n, n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) A(i, j) = 0.15 * next();
    J = A * A.transpose() / n;
    if (kind != Shell::gapped)
      J.diagonal().array() += kind == Shell::integer ? -0.1 : 0.1;

    h = Matrix<double>::Zero(n, n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < i; ++j) h(i, j) = h(j, i) = 0.02 * next();
    h(0, 0) = -2.0;
    for (int i = 1; i <= width; ++i)
      h(i, i) = -0.5 + (kind == Shell::gapped ? 0.15 * (i - 1) + 0.02 * next()
                                              : 2e-3 * next());
    for (int i = width + 1; i < n; ++i) h(i, i) = 0.6 + 0.1 * i;
  }

  /// Fock matrix whose shell is degenerate to within ``noise``. Different
  /// ``start``s lead the solver along different paths.
  std::vector<Matrix<double>> guess(int start, double noise = 1e-3) const {
    Sequence next{(unsigned long long) start};
    for (int i = 0; i < 10; ++i) next();
    const int n = (int) h.rows();
    Matrix<double> G(n, n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) G(i, j) = G(j, i) = noise * next();
    for (int i = 0; i < n; ++i)
      G(i, i) += i == 0 ? -2.0 : i <= width ? -0.5 : 1.0;
    return {G};
  }

  FockBuilderReturn<double, double>
  operator()(const DensityMatrix<double, double> & dm) const {
    const Matrix<double> D = dm.first[0] * dm.second[0].asDiagonal()
                             * dm.first[0].transpose();
    const Vector<double> d = D.diagonal(), v = J * d;
    Matrix<double> spread = D;
    spread.diagonal().setZero();
    Matrix<double> F = h + 2.0 * k * spread;
    F.diagonal() += v;
    return {h.cwiseProduct(D).sum() + 0.5 * d.dot(v)
            + k * spread.squaredNorm(), {F}};
  }

  SCFSolver<double, double> solver() const {
    return SCFSolver<double, double>(
        IndexVector::Ones(1), Vector<double>::Ones(1),
        Vector<double>::Constant(1, particles), *this, {"shell"});
  }
};

}  // namespace ooo_models

#endif

