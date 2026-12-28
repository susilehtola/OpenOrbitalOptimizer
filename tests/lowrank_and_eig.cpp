/*
 *                This Source Code Form is subject to the
 *                terms of the Mozilla Public License, v. 2.0.
 *                If a copy of the MPL was not distributed with this
 *                file, You can obtain one at
 *                http://mozilla.org/MPL/2.0/.
 *
 *           Copyright (c) 2025 Susi Lehtola
 */

// Unit tests for the eigensolver, spectral-norm, low-rank rotation,
// zero-GEMM DIIS norm (including verbosity 20/30 diagnostics), and large
// degenerate-cluster ODA helpers introduced in eigen_compat.hpp and
// scfsolver.hpp.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::FockMatrix;
using OpenOrbitalOptimizer::Index;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::RealOf;
using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::apply_expm_antihermitian_lowrank;
using OpenOrbitalOptimizer::expm_antihermitian;
using OpenOrbitalOptimizer::join_columns;
using OpenOrbitalOptimizer::spectral_norm_antihermitian;
using OpenOrbitalOptimizer::sym_eig;
using OpenOrbitalOptimizer::vectorise_real_imag;

#include "test_common.hpp"

namespace {


template <class T>
Matrix<T> make_random_hermitian(Index n, unsigned seed) {
  using R = RealOf<T>;
  std::mt19937 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  Matrix<T> A(n, n);
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      if constexpr (Eigen::NumTraits<T>::IsComplex)
        A(r, c) = T(R(dist(rng)), R(dist(rng)));
      else
        A(r, c) = R(dist(rng));
    }
  }
  return R(0.5) * (A + A.adjoint().eval());
}

template <class T>
Matrix<T> make_random_antihermitian(Index n, unsigned seed) {
  using R = RealOf<T>;
  std::mt19937 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  Matrix<T> A(n, n);
  for (Index c = 0; c < n; ++c) {
    for (Index r = 0; r < n; ++r) {
      if constexpr (Eigen::NumTraits<T>::IsComplex)
        A(r, c) = T(R(dist(rng)), R(dist(rng)));
      else
        A(r, c) = R(dist(rng));
    }
  }
  return R(0.5) * (A - A.adjoint().eval());
}

template <class T>
RealOf<T> exact_antihermitian_norm(const Matrix<T> & K) {
  using R = RealOf<T>;
  if (K.rows() == 0)
    return R(0);
  Matrix<std::complex<R>> KI =
      K.template cast<std::complex<R>>() * std::complex<R>(R(0), R(-1));
  KI = std::complex<R>(R(0.5)) * (KI + KI.adjoint().eval());
  Eigen::SelfAdjointEigenSolver<Matrix<std::complex<R>>> es(
      KI, Eigen::EigenvaluesOnly);
  return es.eigenvalues().cwiseAbs().maxCoeff();
}

template <class T>
void test_sym_eig_type(const char * label) {
  using R = RealOf<T>;
  const R tol = std::is_same_v<R, float> ? R(5e-4) : R(1e-11);
  for (Index n : {Index(0), Index(1), Index(2), Index(5), Index(37), Index(100)}) {
    Matrix<T> A = (n > 0) ? make_random_hermitian<T>(n, 100 + (unsigned)n)
                          : Matrix<T>(0, 0);
    Vector<R> evals_v, evals_n;
    Matrix<T> evecs, unused;
    sym_eig(A, evals_v, evecs, true);
    sym_eig(A, evals_n, unused, false);
    REQUIRE(evals_v.size() == n);
    REQUIRE(evals_n.size() == n);
    REQUIRE(evecs.rows() == n && evecs.cols() == n);
    if (n > 0) {
      Eigen::SelfAdjointEigenSolver<Matrix<T>> ref(A);
      const R scale = std::max(R(1), A.norm());
      REQUIRE((evals_v - ref.eigenvalues()).norm() <= tol * scale);
      REQUIRE((evals_n - ref.eigenvalues()).norm() <= tol * scale);
      Matrix<T> id = Matrix<T>::Identity(n, n);
      REQUIRE((evecs.adjoint() * evecs - id).norm() <= tol * R(n));
      REQUIRE((A * evecs - evecs * evals_v.asDiagonal()).norm() <=
              tol * scale * R(std::sqrt(double(n))));
    }
  }
  std::printf("  sym_eig<%s>: ok\n", label);
}

template <class T>
void test_spectral_norm_type(const char * label) {
  using R = RealOf<T>;
  const R eps = std::numeric_limits<R>::epsilon();
  const R rel_tol = R(1000) * eps;

  // Zero and small/medium/large matrices (both full-rank and low-rank)
  REQUIRE(spectral_norm_antihermitian(Matrix<T>(0, 0)) == R(0));
  Matrix<T> Z = Matrix<T>::Zero(12, 12);
  REQUIRE(spectral_norm_antihermitian(Z) == R(0));

  for (Index n : {Index(1), Index(2), Index(5), Index(40), Index(90)}) {
    Matrix<T> K = make_random_antihermitian<T>(n, 200 + (unsigned)n);
    const R exact = exact_antihermitian_norm(K);
    const R est = spectral_norm_antihermitian(K);
    if (exact > R(0)) {
      REQUIRE(std::abs(est - exact) / exact <= rel_tol);
      REQUIRE(est >= exact * (R(1) - rel_tol));
    }

    if (n >= 40) {
      Matrix<T> K_lr = Matrix<T>::Zero(n, n);
      const Index k = 6;
      K_lr.topLeftCorner(k, k) = K.topLeftCorner(k, k);
      K_lr.bottomLeftCorner(n - k, k) = K.bottomLeftCorner(n - k, k);
      K_lr.topRightCorner(k, n - k) = -K_lr.bottomLeftCorner(n - k, k).adjoint();
      const R exact_lr = exact_antihermitian_norm(K_lr);
      const R est_lr = spectral_norm_antihermitian(K_lr);
      REQUIRE(std::abs(est_lr - exact_lr) / exact_lr <= rel_tol);
    }
  }

  // Top-clustered spectrum with 50 distinct singular values (50 > 32-step
  // Lanczos cap, since K^dag K has doubly-degenerate eigenvalues): binds the
  // iteration cap across all four scalar types and exercises the exact
  // sym_eig(-i K) fallback.
  {
    const Index n = 100;
    Matrix<T> B = Matrix<T>::Zero(n, n);
    for (Index i = 0; i + 1 < n; i += 2) {
      const R t = R(i / 2) / R(n / 2 - 1);
      const R s = R(1) - R(0.9) * t * t * t;
      B(i, i + 1) = T(s);
      B(i + 1, i) = T(-s);
    }
    Matrix<T> H = make_random_hermitian<T>(n, 777);
    Vector<R> ev;
    Matrix<T> Q;
    sym_eig(H, ev, Q, true);
    Matrix<T> K_clust = Q * B * Q.adjoint();
    K_clust = R(0.5) * (K_clust - K_clust.adjoint().eval());
    const R exact = exact_antihermitian_norm(K_clust);
    const R est = spectral_norm_antihermitian(K_clust);
    REQUIRE(std::abs(est - exact) / exact <= rel_tol);
  }

  std::printf("  spectral_norm_antihermitian<%s>: ok\n", label);
}

// The seed spectral_norm_antihermitian starts from, reproduced here so a
// reducible matrix can be built around it. Asserting that the seed really
// does miss a block is what keeps the test below from going vacuous if
// this formula ever changes.
template <class T>
Vector<T> spectral_norm_seed(Index n) {
  using R = RealOf<T>;
  Vector<T> u(n);
  for (Index i = 0; i < n; ++i) {
    const double x = static_cast<double>(i + 1);
    if constexpr (Eigen::NumTraits<T>::IsComplex) {
      u(i) = T(R(std::cos(1.37 * x)), R(std::sin(2.71 * x)));
    } else {
      u(i) = R(std::cos(1.37 * x) + 0.5 * std::sin(2.71 * x));
    }
  }
  return u;
}

// A spectral norm must see the whole matrix, survive the scales a norm
// can legitimately take, and refuse to answer for a matrix that has no
// norm.
//
//  - A reducible K splits into blocks no Krylov iteration can cross. The
//    seed is pushed through K to land it in the range, so a block that
//    annihilates its own part of the seed drops out, and a norm taken
//    from the surviving blocks alone is as far below the true one as the
//    missing block is above them -- unbounded, and on the unsafe side:
//    the norm is consumed as a step length pi / (2 ||K||).
//  - K^dagger K squares the singular values, so the representable range
//    of K is the square root of the type's range. A norm of 1e-200 in
//    double squares to exactly zero and is reported as zero; one of
//    1e200 squares to infinity.
//  - A non-finite entry leaves no norm to report, and zero is the one
//    answer indistinguishable from the K = 0 that has norm zero for real.
template <class T>
void test_spectral_norm_edge_cases(const char * label) {
  using R = RealOf<T>;
  const R rel_tol = R(1000) * std::numeric_limits<R>::epsilon();

  // Reducible: a 2x2 block of norm 1 that the seed reaches, plus a 5x5
  // block of norm 100 that it does not. The second block is built as
  // sigma (w z^dag - z w^dag) with w and z orthonormal and both
  // orthogonal to the seed's restriction to that block, so the block has
  // norm sigma, is anti-Hermitian, and annihilates exactly the part of
  // the seed that could have reached it.
  {
    const Index n1 = 2, n2 = 5, n = n1 + n2;
    const R sigma2 = R(100);
    const Vector<T> u = spectral_norm_seed<T>(n);
    const Vector<T> u2 = u.segment(n1, n2);
    const Vector<T> uh = u2 / u2.norm();

    Matrix<T> W(n2, 2);
    Index got = 0;
    for (Index c = 0; c < n2 && got < 2; ++c) {
      Vector<T> t = Vector<T>::Zero(n2);
      t(c) = T(R(1));
      t -= uh * uh.dot(t);
      for (Index g = 0; g < got; ++g)
        t -= W.col(g) * W.col(g).dot(t);
      const R tn = t.norm();
      if (tn > R(0.1)) {
        W.col(got) = t / tn;
        ++got;
      }
    }
    REQUIRE(got == 2);

    Matrix<T> K = Matrix<T>::Zero(n, n);
    K(0, 1) = T(R(1));
    K(1, 0) = T(R(-1));
    K.bottomRightCorner(n2, n2) =
        sigma2 * (W.col(0) * W.col(1).adjoint() - W.col(1) * W.col(0).adjoint());

    // The premise: the seed really does miss the dominant block.
    const Vector<T> v0 = K * u;
    REQUIRE(v0.segment(n1, n2).norm() <= rel_tol * v0.norm());

    const R exact = exact_antihermitian_norm(K);
    REQUIRE(std::abs(exact - sigma2) <= rel_tol * sigma2);
    const R est = spectral_norm_antihermitian(K);
    REQUIRE(std::abs(est - exact) <= rel_tol * exact);
  }

  // Scales whose squares leave the type's range in either direction.
  {
    const R tiny = std::sqrt(std::numeric_limits<R>::denorm_min()) / R(100);
    const R huge = std::sqrt(std::numeric_limits<R>::max()) * R(10);
    for (R s : {tiny, huge}) {
      Matrix<T> K = Matrix<T>::Zero(4, 4);
      K(0, 1) = T(s);
      K(1, 0) = T(-s);
      const R est = spectral_norm_antihermitian(K);
      REQUIRE(std::abs(est - s) <= rel_tol * s);
    }
  }

  // No norm to report.
  {
    Matrix<T> K = Matrix<T>::Zero(8, 8);
    K(0, 1) = T(std::numeric_limits<R>::quiet_NaN());
    K(1, 0) = T(-std::numeric_limits<R>::quiet_NaN());
    REQUIRE(std::isnan(spectral_norm_antihermitian(K)));

    // The low-rank rotation reads its off-diagonal block the same way:
    // a non-finite block must not be taken for an absent one and return
    // an unchanged C that looks like a rotation which did nothing.
    Matrix<T> C = Matrix<T>::Identity(8, 8);
    Matrix<T> tK = Matrix<T>::Zero(8, 8);
    tK(2, 0) = T(std::numeric_limits<R>::quiet_NaN());
    tK(0, 2) = T(-std::numeric_limits<R>::quiet_NaN());
    const Matrix<T> Cout =
        apply_expm_antihermitian_lowrank(C, tK, {0}, {1, 2, 3, 4, 5, 6, 7});
    REQUIRE(!Cout.allFinite());
  }

  std::printf("  spectral_norm_antihermitian edge cases<%s>: ok\n", label);
}

// What "negligible" has to mean for the off-diagonal that decides the
// Krylov space is exhausted: small next to the eigenvalue being sought,
// not next to the sum of all of them. The two differ by up to a factor of
// the dimension, so this is a plain spectrum at a size where that factor
// matters -- 499 singular values at 1.0 and one at 1.05, in float, where
// the seed's support on the dominant pair is sqrt(2/1000) and the
// residual that support leaves behind is smaller than a threshold built
// from the Frobenius norm squared.
void test_spectral_norm_breakdown_scale() {
  const Index N = 1000;
  Matrix<float> K = Matrix<float>::Zero(N, N);
  for (Index i = 0; i + 2 < N; i += 2) {
    K(i, i + 1) = 1.0f;
    K(i + 1, i) = -1.0f;
  }
  K(N - 2, N - 1) = 1.05f;
  K(N - 1, N - 2) = -1.05f;

  const float est = spectral_norm_antihermitian(K);
  std::printf("  breakdown scale: est = %.6f, exact = 1.050000\n",
              (double) est);
  // Loose enough that no platform's floating-point contraction can flip
  // it, tight enough that the dimension-scaled threshold -- which lands
  // near 1.0002, five percent low -- cannot pass.
  REQUIRE(std::abs(est - 1.05f) <= 1e-3f);
}

// A second block whose largest singular value is above the first
// block's, reached only after the first block has closed.
//
// The restart leaves the tridiagonal matrix block diagonal. A Ritz
// vector supported on a block that has already closed has a zero last
// component, so a residual bound taken across the whole matrix reads as
// zero the moment that block holds the largest Ritz value -- which it
// does, until the still-growing block overtakes it. Judged over the
// whole matrix the iteration therefore stops on the closed block's
// eigenvalue and never reaches the larger one in the open block.
void test_spectral_norm_restart_not_truncated() {
  const Index n1 = 10, n2 = 15, N = n1 + n2;

  // The seed the solver builds, so the second block can be made to
  // annihilate its own part of it and force the restart.
  Vector<double> u = spectral_norm_seed<double>(N);

  // Block two: 100 once, then 50s, with the seed direction projected out
  // so the Krylov space cannot find it from the seed alone.
  Matrix<double> A(n2, n2);
  A.col(0) = u.segment(n1, n2).normalized();
  for (Index c = 1; c < n2; ++c)
    for (Index r = 0; r < n2; ++r)
      A(r, c) = std::sin(double((r + 1) * (c + 2)) * 1.13 + double(c));
  Eigen::HouseholderQR<Matrix<double>> qr(A);
  const Matrix<double> Q =
      qr.householderQ() * Matrix<double>::Identity(n2, n2);
  Matrix<double> B = Matrix<double>::Zero(n2, n2);
  B(1, 2) = 100.0;
  B(2, 1) = -100.0;
  for (Index i = 3; i + 1 < n2; i += 2) {
    B(i, i + 1) = 50.0;
    B(i + 1, i) = -50.0;
  }
  Matrix<double> K2 = Q * B * Q.transpose();
  const Vector<double> q0 = u.segment(n1, n2).normalized();
  const Matrix<double> P =
      Matrix<double>::Identity(n2, n2) - q0 * q0.transpose();
  K2 = P * K2 * P;
  K2 = 0.5 * (K2 - K2.transpose());

  // Block one: five distinct singular values, all below 100, so it
  // closes after five steps holding the largest Ritz value so far.
  Matrix<double> K = Matrix<double>::Zero(N, N);
  const double sigma[5] = {95.0, 80.0, 65.0, 50.0, 35.0};
  for (int i = 0; i < 5; ++i) {
    K(2 * i, 2 * i + 1) = sigma[i];
    K(2 * i + 1, 2 * i) = -sigma[i];
  }
  K.block(n1, n1, n2, n2) = K2;

  // The premise: the seed really is blind to the second block, so the
  // first block is what the iteration starts in.
  const Vector<double> v0 = K * u;
  REQUIRE(v0.segment(n1, n2).norm() <= 1e-10 * v0.norm());

  const double est = spectral_norm_antihermitian(K);
  // Against the dense eigenvalues rather than the constant 100, so the
  // reference cannot drift from the matrix actually built.
  Matrix<std::complex<double>> KI =
      K.cast<std::complex<double>>() * std::complex<double>(0.0, -1.0);
  KI = 0.5 * (KI + KI.adjoint().eval());
  Vector<double> ev;
  Matrix<std::complex<double>> vecs;
  sym_eig(KI, ev, vecs, false);
  const double exact = ev.cwiseAbs().maxCoeff();
  std::printf("  restart not truncated: est = %.6f, exact = %.6f\n", est,
              exact);
  REQUIRE(std::abs(est - exact) <= 1e-10 * exact);
  // The defect returns the first block's 95 exactly, so pin that it is
  // not any of the first block's singular values being reported.
  REQUIRE(est > sigma[0] + 1.0);
}

template <class T>
void test_lowrank_expm_type(const char * label) {
  using R = RealOf<T>;
  const R tol = std::is_same_v<R, float> ? R(5e-4) : R(1e-12);
  const Index N = 64;
  Matrix<T> H = make_random_hermitian<T>(N, 301);
  Vector<R> ev;
  Matrix<T> C;
  sym_eig(H, ev, C, true);

  // Contiguous active sets exercising the k == 0 and 0 < k < N/4 low-rank paths
  for (Index k : {Index(0), Index(1), Index(8), Index(15)}) {
    std::vector<Index> act, pas;
    for (Index i = 0; i < N; ++i) (i < k ? act : pas).push_back(i);
    Matrix<T> K_full = make_random_antihermitian<T>(N, 400 + (unsigned)k) * R(0.05);
    Matrix<T> tK = Matrix<T>::Zero(N, N);
    for (Index i : act) {
      for (Index j = 0; j < N; ++j) {
        tK(i, j) = K_full(i, j);
        tK(j, i) = K_full(j, i);
      }
    }
    Matrix<T> C_lr = apply_expm_antihermitian_lowrank(C, tK, act, pas);
    Matrix<T> C_ref = C * expm_antihermitian(tK);
    REQUIRE((C_lr - C_ref).norm() / C_ref.norm() <= tol);
    REQUIRE((C_lr.adjoint() * C_lr - Matrix<T>::Identity(N, N)).norm() <=
            tol * R(N));
  }

  // Non-contiguous active set
  {
    std::vector<Index> act = {2, 7, 15, 33, 48, 63};
    std::vector<Index> pas;
    for (Index i = 0; i < N; ++i)
      if (std::find(act.begin(), act.end(), i) == act.end())
        pas.push_back(i);
    Matrix<T> K_full = make_random_antihermitian<T>(N, 501) * R(0.05);
    Matrix<T> tK = Matrix<T>::Zero(N, N);
    for (Index i : act) {
      for (Index j = 0; j < N; ++j) {
        tK(i, j) = K_full(i, j);
        tK(j, i) = K_full(j, i);
      }
    }
    Matrix<T> C_lr = apply_expm_antihermitian_lowrank(C, tK, act, pas);
    Matrix<T> C_ref = C * expm_antihermitian(tK);
    REQUIRE((C_lr - C_ref).norm() / C_ref.norm() <= tol);
  }

  // Invalid / incomplete partition must fall back cleanly to dense expm
  {
    Matrix<T> tK = make_random_antihermitian<T>(N, 502) * R(0.05);
    std::vector<Index> bad_act = {0, 1};
    std::vector<Index> bad_pas = {2, 3};  // incomplete: k + m != N
    Matrix<T> C_fb = apply_expm_antihermitian_lowrank(C, tK, bad_act, bad_pas);
    Matrix<T> C_ref = C * expm_antihermitian(tK);
    REQUIRE((C_fb - C_ref).norm() / C_ref.norm() <= tol);

    std::vector<Index> empty_act, empty_pas;
    Matrix<T> C_fb2 = apply_expm_antihermitian_lowrank(C, tK, empty_act, empty_pas);
    REQUIRE((C_fb2 - C_ref).norm() / C_ref.norm() <= tol);
  }

  std::printf("  apply_expm_antihermitian_lowrank<%s>: ok\n", label);
}

template <class Torb>
void test_diis_norm_and_diagnostics(const char * label) {
  IndexVector bpp(1);
  bpp(0) = 2;
  Vector<double> maxocc(2);
  maxocc << 2.0, 2.0;
  Vector<double> npart(1);
  npart(0) = 6.0;

  std::vector<Matrix<Torb>> h(2);
  h[0] = make_random_hermitian<Torb>(8, 601);
  h[1] = make_random_hermitian<Torb>(10, 602);

  FockBuilder<Torb, double> fb = [h](const DensityMatrix<Torb, double> & dm) {
    double e = 0.0;
    FockMatrix<Torb> F(2);
    for (size_t b = 0; b < 2; ++b) {
      Matrix<Torb> D =
          dm.first[b] * dm.second[b].asDiagonal() * dm.first[b].adjoint();
      e += std::real((h[b] * D).trace());
      F[b] = h[b];
      for (Index p = 0; p < D.rows(); ++p) {
        const double dpp = std::real(D(p, p));
        e += 0.25 * dpp * dpp;
        F[b](p, p) += Torb(0.5 * dpp);
      }
    }
    return FockBuilderReturn<Torb, double>{e, F};
  };

  SCFSolver<Torb, double> s(bpp, maxocc, npart, fb, {"b0", "b1"});
  s.set(std::string("verbosity"), 0);
  FockMatrix<Torb> guess = {make_random_hermitian<Torb>(8, 611),
                            make_random_hermitian<Torb>(10, 612)};
  s.initialize_with_fock(guess);

  // Reference norm directly from C0^dag (F D - D F) C0
  const auto orbs = s.get_orbitals();
  const auto occs = s.get_orbital_occupations();
  const auto fock = s.get_fock_matrix();
  std::vector<Vector<double>> parts;
  for (size_t b = 0; b < 2; ++b) {
    Matrix<Torb> D = orbs[b] * occs[b].asDiagonal() * orbs[b].adjoint();
    Matrix<Torb> X = fock[b] * D - D * fock[b];
    Matrix<Torb> R = orbs[b].adjoint() * X * orbs[b];
    parts.push_back(vectorise_real_imag(R));
  }
  Vector<double> full_vec = join_columns(parts);
  const double ref_fro = full_vec.norm();
  const double ref_rms = ref_fro / std::sqrt(double(full_vec.size()));
  const double ref_inf = full_vec.lpNorm<Eigen::Infinity>();

  s.set(std::string("error_norm"), std::string("rms"));
  REQUIRE(std::abs(s.diis_error_norm() - ref_rms) <= 1e-12 * std::max(1.0, ref_rms));
  s.set(std::string("error_norm"), std::string("fro"));
  REQUIRE(std::abs(s.diis_error_norm() - ref_fro) <= 1e-12 * std::max(1.0, ref_fro));
  s.set(std::string("error_norm"), std::string("2"));
  REQUIRE(std::abs(s.diis_error_norm() - ref_fro) <= 1e-12 * std::max(1.0, ref_fro));
  s.set(std::string("error_norm"), std::string("inf"));
  REQUIRE(std::abs(s.diis_error_norm() - ref_inf) <= 1e-12 * std::max(1.0, ref_inf));

  // Verify verbosity 20 and 30 diagnostics still emit on the default "rms" path
  s.set(std::string("error_norm"), std::string("rms"));
  int level20_lines = 0;
  int level30_lines = 0;
  s.logger([&](int level, const std::string & msg) {
    if (level == 20 && msg.find("error vector norm") != std::string::npos)
      ++level20_lines;
    if (level == 30 && !msg.empty())
      ++level30_lines;
  });
  s.set(std::string("verbosity"), 20);
  const double v20_norm = s.diis_error_norm();
  REQUIRE(std::abs(v20_norm - ref_rms) <= 1e-12 * std::max(1.0, ref_rms));
  REQUIRE(level20_lines == 2);
  REQUIRE(level30_lines == 0);

  level20_lines = 0;
  level30_lines = 0;
  s.set(std::string("verbosity"), 30);
  const double v30_norm = s.diis_error_norm();
  REQUIRE(std::abs(v30_norm - ref_rms) <= 1e-12 * std::max(1.0, ref_rms));
  REQUIRE(level20_lines == 2);
  REQUIRE(level30_lines == 2);

  std::printf("  diis_error_norm + verbosity 20/30<%s>: ok\n", label);
}

/// The largest gradient element that the callback gets is the infinity
/// norm of the DIIS error, also with fractional occupations.
template <class T>
void test_largest_gradient(const char * name) {
  const Index n = 12;
  const Matrix<T> h = make_random_hermitian<T>(n, 5);
  const Matrix<T> A = make_random_hermitian<T>(n, 6);
  SCFSolver<T, double> s(
      IndexVector::Ones(1), Vector<double>::Constant(1, 2.0),
      Vector<double>::Constant(1, 5.0),
      [&](const DensityMatrix<T, double> & dm) {
        const Matrix<T> D = dm.first[0]
          * dm.second[0].template cast<T>().asDiagonal()
          * dm.first[0].adjoint();
        const double t = std::real((A * D).trace());
        return FockBuilderReturn<T, double>(
            std::real((h * D).trace()) + 0.05 * t * t,
            {Matrix<T>(h + 0.1 * t * A)});
      },
      {"block"});
  s.set(std::string("verbosity"), 0);
  s.set(std::string("error_norm"), std::string("inf"));
  s.set(std::string("methods"), std::string("DIIS"));
  double worst = 0.0;
  int calls = 0;
  s.callback_function([&](const std::map<std::string, std::any> & data) {
    const double norm = std::any_cast<double>(data.at("diis_error"));
    const double largest = std::any_cast<double>(data.at("diis_max_error"));
    worst = std::max(worst, std::abs(norm - largest));
    ++calls;
  });
  s.initialize_with_fock({h});
  s.run();
  std::printf("  largest gradient, %s: off by at most %.2e in %d calls\n",
              name, worst, calls);
  REQUIRE(calls > 1);
  REQUIRE(worst <= 1e-12);
}

void test_large_degenerate_oda() {
  // Regression test for a near-degenerate frontier wider than 63 orbitals:
  // 75 orbitals (5 deeply bound + 70 near-degenerate frontier orbitals) with
  // 20 particles (15 sharing the 70-orbital frontier). They have too
  // many fillings to search, so the ODA step occupies them evenly; it has
  // to descend without throwing and preserve the particle number.
  const Index N = 75;
  IndexVector bpp(1);
  bpp(0) = 1;
  Vector<double> maxocc(1);
  maxocc(0) = 1.0;
  Vector<double> npart(1);
  npart(0) = 20.0;

  Matrix<double> h = Matrix<double>::Zero(N, N);
  for (Index i = 0; i < N; ++i)
    h(i, i) = (i < 5) ? -10.0 - double(i) : 1e-5 * double(i);
  for (Index i = 0; i < N - 1; ++i) {
    h(i, i + 1) = -0.02;
    h(i + 1, i) = -0.02;
  }

  FockBuilder<double, double> fb = [h, N](const DensityMatrix<double, double> & dm) {
    Matrix<double> D = dm.first[0] * dm.second[0].asDiagonal() * dm.first[0].transpose();
    double e = (h * D).trace();
    Matrix<double> F = h;
    for (Index p = 0; p < N; ++p) {
      e += 0.25 * D(p, p) * D(p, p);
      F(p, p) += 0.5 * D(p, p);
    }
    return FockBuilderReturn<double, double>{e, {F}};
  };

  SCFSolver<double, double> s(bpp, maxocc, npart, fb, {"deg70"});
  s.set(std::string("verbosity"), 0);
  s.set(std::string("methods"), std::string("ODA"));
  s.set(std::string("maximum_iterations"), 3);
  FockMatrix<double> guess = {Matrix<double>::Identity(N, N)};
  guess[0](0, 0) = -2.0;
  s.initialize_with_fock(guess);
  const double E_initial = s.get_energy();
  s.run();
  REQUIRE(s.particle_number_error() <= 1e-10);
  REQUIRE(s.get_energy() < E_initial);
  std::printf("  large degenerate ODA (N=75, 70-orbital frontier, 15 frontier particles): ok (E=%.8f -> %.8f)\n",
              E_initial, s.get_energy());
}

/// The estimated roundoff floor of the DIIS error against the error left
/// when a constant Fock matrix has been diagonalised, which is all
/// roundoff. The spectrum reaches far above the occupied orbitals, as in
/// a basis with steep functions.
template <class T>
void test_noise_floor(const char * name) {
  using R = RealOf<T>;
  const Index n = 120, n_occupied = 10;
  Matrix<T> A = make_random_hermitian<T>(n, 7), Q;
  Vector<R> unused;
  sym_eig(A, unused, Q);
  for (double top : {1e1, 1e4, 1e6}) for (int capacity : {2, 30}) {
    Vector<R> e(n);
    for (Index i = 0; i < n; ++i)
      e(i) = i < n_occupied
        ? R(-1.0 - 0.1 * i)
        : R(0.1 * std::pow(10.0 * top, double(i - n_occupied)
                                         / (n - n_occupied - 1)));
    Matrix<T> F = Q * e.template cast<T>().asDiagonal() * Q.adjoint();
    F = (R(0.5) * (F + F.adjoint())).eval();
    for (const char * norm : {"rms", "fro", "2", "1", "inf"}) {
      SCFSolver<T, R> s(IndexVector::Ones(1), Vector<R>::Constant(1, R(capacity)),
                        Vector<R>::Constant(1, R(capacity * n_occupied)),
                        [&](const DensityMatrix<T, R> &) {
                          return FockBuilderReturn<T, R>(R(-1), {F});
                        },
                        {"block"});
      s.set("verbosity", 0);
      s.set("error_norm", std::string(norm));
      s.set("convergence_threshold", R(0));
      s.initialize_with_fock({F});
      s.run();
      const double floor = (double) s.get_real("noise_floor");
      const double error = (double) s.diis_error_norm();
      std::printf("  noise floor, %s, highest level %.0e, capacity %d, %s: "
                  "%.2e, error %.2e\n", name, top, capacity, norm, floor,
                  error);
      // Ten is the default safety factor
      REQUIRE(10 * floor >= error);
      REQUIRE(floor <= 15 * error);
      REQUIRE(s.converged());
    }
  }
}

}  // namespace

int main() {
  std::printf("Running lowrank_and_eig checks\n");

  test_sym_eig_type<float>("float");
  test_sym_eig_type<double>("double");
  test_sym_eig_type<std::complex<float>>("complex<float>");
  test_sym_eig_type<std::complex<double>>("complex<double>");

  test_spectral_norm_type<float>("float");
  test_spectral_norm_type<double>("double");
  test_spectral_norm_type<std::complex<float>>("complex<float>");
  test_spectral_norm_type<std::complex<double>>("complex<double>");

  test_spectral_norm_edge_cases<float>("float");
  test_spectral_norm_edge_cases<double>("double");
  test_spectral_norm_edge_cases<std::complex<float>>("complex<float>");
  test_spectral_norm_edge_cases<std::complex<double>>("complex<double>");
  test_spectral_norm_breakdown_scale();
  test_spectral_norm_restart_not_truncated();

  test_lowrank_expm_type<float>("float");
  test_lowrank_expm_type<double>("double");
  test_lowrank_expm_type<std::complex<float>>("complex<float>");
  test_lowrank_expm_type<std::complex<double>>("complex<double>");

  test_diis_norm_and_diagnostics<double>("double");
  test_diis_norm_and_diagnostics<std::complex<double>>("complex<double>");

  test_largest_gradient<double>("double");
  test_largest_gradient<std::complex<double>>("complex<double>");

  test_large_degenerate_oda();

  test_noise_floor<float>("float");
  test_noise_floor<double>("double");
  test_noise_floor<std::complex<double>>("complex<double>");

  if (ooo_test::failures) {
    std::printf("%d failure(s)\n", ooo_test::failures);
    return 1;
  }
  std::printf("All lowrank_and_eig checks passed\n");
  return 0;
}
