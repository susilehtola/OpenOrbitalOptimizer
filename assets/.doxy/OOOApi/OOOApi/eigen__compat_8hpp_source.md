

# File eigen\_compat.hpp

[**File List**](files.md) **>** [**openorbitaloptimizer**](dir_3072c93c56dfbbd2cb4eee0809487533.md) **>** [**eigen\_compat.hpp**](eigen__compat_8hpp.md)

[Go to the documentation of this file](eigen__compat_8hpp.md)


```C++
/*
 *                This Source Code Form is subject to the
 *                terms of the Mozilla Public License, v. 2.0.
 *                If a copy of the MPL was not distributed
 *                with this file, You can obtain one at
 *                http://mozilla.org/MPL/2.0/.
 *
 *           Copyright (c) 2025 Susi Lehtola
 */
#ifndef OPENORBITALOPTIMIZER_EIGEN_COMPAT_HPP
#define OPENORBITALOPTIMIZER_EIGEN_COMPAT_HPP

#include "types.hpp"

#include <unsupported/Eigen/MatrixFunctions>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace OpenOrbitalOptimizer {

  template <class T>
  using RealOf = typename Eigen::NumTraits<T>::Real;

  template <class T>
  Vector<T> join_columns(const std::vector<Vector<T>> & parts) {
    Index total = 0;
    for (const auto & p : parts) total += p.size();
    Vector<T> out(total);
    Index off = 0;
    for (const auto & p : parts) {
      out.segment(off, p.size()) = p;
      off += p.size();
    }
    return out;
  }

  template <class T>
  std::enable_if_t<!Eigen::NumTraits<T>::IsComplex, Vector<T>>
  vectorise_real_imag(const Matrix<T> & M) {
    return Eigen::Map<const Vector<T>>(M.data(), M.size());
  }

  template <class T>
  std::enable_if_t<Eigen::NumTraits<T>::IsComplex, Vector<RealOf<T>>>
  vectorise_real_imag(const Matrix<T> & M) {
    using R = RealOf<T>;
    Vector<R> out(2 * M.size());
    // M is column-major, so the data pointer streams down columns; this
    // matches arma's storage layout.
    auto realview = Eigen::Map<const Matrix<R>>(reinterpret_cast<const R*>(M.data()),
                                                2, M.size());
    // realview row 0 is the real parts in memory order, row 1 the imag parts.
    out.head(M.size()) = realview.row(0).transpose();
    out.tail(M.size()) = realview.row(1).transpose();
    return out;
  }

  template <class Vec, class Pred>
  IndexVector find_indices_where(const Vec & v, Pred pred) {
    std::vector<Index> hits;
    hits.reserve(v.size());
    for (Index i = 0; i < v.size(); ++i)
      if (pred(v[i]))
        hits.push_back(i);
    IndexVector out(hits.size());
    for (size_t k = 0; k < hits.size(); ++k)
      out[k] = hits[k];
    return out;
  }

  template <class T>
  IndexVector sort_index_ascending(const Vector<T> & v) {
    IndexVector idx(v.size());
    std::iota(idx.data(), idx.data() + idx.size(), Index{0});
    std::stable_sort(idx.data(), idx.data() + idx.size(),
                     [&](Index a, Index b) { return v[a] < v[b]; });
    return idx;
  }

  template <class Mat>
  bool has_nan(const Mat & M) {
    return M.array().isNaN().any();
  }

  template <class Mat>
  bool has_inf(const Mat & M) {
    return (M.array().isInf()).any();
  }

  template <class T>
  Matrix<T> expm_antihermitian_by_eigendecomposition(const Matrix<T> & K) {
    using R = RealOf<T>;
    // Build iK. For complex T this is a rotation; for real T we need to widen.
    if constexpr (Eigen::NumTraits<T>::IsComplex) {
      Matrix<T> iK = T(R{0}, R{1}) * K; // multiply by i
      Eigen::SelfAdjointEigenSolver<Matrix<T>> es(iK);
      const auto & U = es.eigenvectors();
      const auto & w = es.eigenvalues();
      Vector<T> phase(w.size());
      for (Index i = 0; i < w.size(); ++i)
        phase[i] = std::exp(T(R{0}, -w[i]));
      return U * phase.asDiagonal() * U.adjoint();
    } else {
      // Real anti-symmetric K: promote to complex so that eigenvalues are real.
      Matrix<std::complex<R>> iK(K.rows(), K.cols());
      for (Index c = 0; c < K.cols(); ++c)
        for (Index r = 0; r < K.rows(); ++r)
          iK(r, c) = std::complex<R>(R{0}, R{1}) * K(r, c);
      Eigen::SelfAdjointEigenSolver<Matrix<std::complex<R>>> es(iK);
      const auto & U = es.eigenvectors();
      const auto & w = es.eigenvalues();
      Vector<std::complex<R>> phase(w.size());
      for (Index i = 0; i < w.size(); ++i)
        phase[i] = std::exp(std::complex<R>(R{0}, -w[i]));
      Matrix<std::complex<R>> C = U * phase.asDiagonal() * U.adjoint();
      // The result is real to within round-off for real K.
      Matrix<T> out(K.rows(), K.cols());
      for (Index c = 0; c < K.cols(); ++c)
        for (Index r = 0; r < K.rows(); ++r)
          out(r, c) = static_cast<T>(C(r, c).real());
      return out;
    }
  }

  template <class T>
  Matrix<T> expm_antihermitian(const Matrix<T> & K) {
    // Eigen's exponential asserts on an empty matrix rather than
    // returning one, and the solver has blocks with no orbitals in them.
    if(K.rows() == 0)
      return Matrix<T>(0, 0);
    if constexpr (Eigen::internal::is_exp_known_type<RealOf<T>>::value)
      return K.exp();
    else
      return expm_antihermitian_by_eigendecomposition(K);
  }

  template <class T>
  void sym_eig(const Matrix<T> & A,
               Vector<RealOf<T>> & evals,
               Matrix<T> & evecs,
               bool compute_evecs = true) {
    using R = RealOf<T>;
    const Index n_idx = A.rows();
    if (n_idx == 0) {
      evals.resize(0);
      if (compute_evecs)
        evecs.resize(0, 0);
      return;
    }
    if (n_idx == 1) {
      evals.resize(1);
      evals(0) = std::real(A(0, 0));
      if (compute_evecs) {
        evecs.resize(1, 1);
        evecs(0, 0) = T(R(1));
      }
      return;
    }

    Eigen::SelfAdjointEigenSolver<Matrix<T>> es(
        A, compute_evecs ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly);
    evals = es.eigenvalues();
    if (compute_evecs)
      evecs = es.eigenvectors();
  }

  template <class T>
  RealOf<T> spectral_norm_antihermitian(const Matrix<T> & K) {
    using R = RealOf<T>;
    const Index n = K.rows();
    if (n == 0)
      return R(0);
    if (n == 1)
      return std::abs(K(0, 0));

    const R frob = K.norm();
    if (!(frob > R(0)))
      return R(0);

    // Deterministic full-support starting vector pushed through K so it lies
    // in the range of K and has support across every non-trivial block.
    Vector<T> u(n);
    for (Index i = 0; i < n; ++i) {
      const double x = static_cast<double>(i + 1);
      if constexpr (Eigen::NumTraits<T>::IsComplex) {
        u(i) = T(R(std::cos(1.37 * x)), R(std::sin(2.71 * x)));
      } else {
        u(i) = R(std::cos(1.37 * x) + 0.5 * std::sin(2.71 * x));
      }
    }
    Vector<T> v0 = K * u;
    R v0_norm = v0.norm();
    const R min_seed = R(1e-6) * frob / std::sqrt(R(n));
    if (!(v0_norm > min_seed)) {
      Index best_col = 0;
      R best_sq = R(0);
      for (Index c = 0; c < n; ++c) {
        R sq = K.col(c).squaredNorm();
        if (sq > best_sq) {
          best_sq = sq;
          best_col = c;
        }
      }
      if (!(best_sq > R(0)))
        return R(0);
      v0 = K.col(best_col);
      v0_norm = std::sqrt(best_sq);
    }
    v0 /= v0_norm;

    const Index max_steps = std::min<Index>(n, Index{32});
    Matrix<T> V(n, max_steps);
    V.col(0) = v0;
    std::vector<R> alpha(static_cast<size_t>(max_steps), R(0));
    std::vector<R> beta(static_cast<size_t>(max_steps), R(0));

    const R eps = std::numeric_limits<R>::epsilon();
    const R breakdown_tol = R(100) * eps * frob * frob;
    // Scale the convergence criterion strictly with the working precision so
    // _Float128 retains full precision and double reaches ~1e-14 relative error.
    const R rel_tol = R(100) * eps;

    for (Index m = 0; m < max_steps; ++m) {
      Vector<T> z = K * V.col(m);
      Vector<T> w = K.adjoint() * z;
      const R a = z.squaredNorm();
      alpha[static_cast<size_t>(m)] = a;
      w -= a * V.col(m);
      if (m > 0)
        w -= beta[static_cast<size_t>(m - 1)] * V.col(m - 1);

      // Two-pass classical Gram-Schmidt reorthogonalisation keeps the tiny
      // Krylov basis orthonormal to machine precision.
      for (int pass = 0; pass < 2; ++pass) {
        Vector<T> h = V.leftCols(m + 1).adjoint() * w;
        w -= V.leftCols(m + 1) * h;
      }

      const R b = w.norm();
      beta[static_cast<size_t>(m)] = b;

      const bool invariant = (b <= breakdown_tol);
      const bool last = (m + 1 == max_steps);
      if (invariant || last || (m >= 3 && (m % 2 == 1))) {
        const Index dim = m + 1;
        Matrix<R> T_mat = Matrix<R>::Zero(dim, dim);
        for (Index i = 0; i < dim; ++i) {
          T_mat(i, i) = alpha[static_cast<size_t>(i)];
          if (i + 1 < dim) {
            T_mat(i, i + 1) = beta[static_cast<size_t>(i)];
            T_mat(i + 1, i) = beta[static_cast<size_t>(i)];
          }
        }
        Eigen::SelfAdjointEigenSolver<Matrix<R>> es(T_mat);
        const R lam_max = std::max(R(0), es.eigenvalues()(dim - 1));
        const R res_bound = b * std::abs(es.eigenvectors()(dim - 1, dim - 1));
        if (invariant)
          return std::sqrt(lam_max);
        if (lam_max > R(0) && res_bound <= rel_tol * lam_max)
          return std::sqrt(lam_max + res_bound);
        if (last)
          break;
      }

      V.col(m + 1) = w / b;
    }

    // Iteration cap reached before tight convergence: fall back to the exact
    // Hermitian eigenvalues of -i K so the trust radius is exact to round-off.
    Matrix<std::complex<R>> KI =
        K.template cast<std::complex<R>>() * std::complex<R>(R(0), R(-1));
    KI = std::complex<R>(R(1) / R(2)) * (KI + KI.adjoint().eval());
    Vector<R> ev;
    Matrix<std::complex<R>> evecs_unused;
    sym_eig(KI, ev, evecs_unused, false);
    return (ev.size() > 0) ? ev.cwiseAbs().maxCoeff() : R(0);
  }

  template <class T>
  Matrix<T> apply_expm_antihermitian_lowrank(
      const Matrix<T> & C,
      const Matrix<T> & tK,
      const std::vector<Index> & active_idx,
      const std::vector<Index> & passive_idx) {
    const Index nrows = C.rows();
    const Index ncols = C.cols();
    const Index k = static_cast<Index>(active_idx.size());
    const Index m = static_cast<Index>(passive_idx.size());
    if (ncols == 0)
      return C;
    // Verify that (active_idx, passive_idx) is a valid partition of
    // {0, ..., ncols - 1} matching tK before taking any fast path; otherwise
    // fall back to the dense exponential so no column can be left uninitialised
    // or read out of bounds.
    if (k + m != ncols || tK.rows() != ncols || tK.cols() != ncols)
      return C * expm_antihermitian(tK);
    if (k == 0)
      return C;
    if (k * 4 >= ncols || k >= m)
      return C * expm_antihermitian(tK);

    bool contiguous = true;
    for (Index i = 0; i < k && contiguous; ++i)
      if (active_idx[static_cast<size_t>(i)] != i)
        contiguous = false;
    for (Index i = 0; i < m && contiguous; ++i)
      if (passive_idx[static_cast<size_t>(i)] != k + i)
        contiguous = false;

    if (!contiguous) {
      std::vector<uint8_t> seen(static_cast<size_t>(ncols), 0);
      for (Index idx : active_idx) {
        if (idx < 0 || idx >= ncols || seen[static_cast<size_t>(idx)])
          return C * expm_antihermitian(tK);
        seen[static_cast<size_t>(idx)] = 1;
      }
      for (Index idx : passive_idx) {
        if (idx < 0 || idx >= ncols || seen[static_cast<size_t>(idx)])
          return C * expm_antihermitian(tK);
        seen[static_cast<size_t>(idx)] = 1;
      }
    }

    Matrix<T> K_AA(k, k);
    Matrix<T> B(m, k);
    Matrix<T> C_A;
    Matrix<T> C_V;
    if (contiguous) {
      K_AA = tK.topLeftCorner(k, k);
      B = tK.bottomLeftCorner(m, k);
    } else {
      for (Index c = 0; c < k; ++c) {
        const Index jc = active_idx[static_cast<size_t>(c)];
        for (Index r = 0; r < k; ++r)
          K_AA(r, c) = tK(active_idx[static_cast<size_t>(r)], jc);
        for (Index r = 0; r < m; ++r)
          B(r, c) = tK(passive_idx[static_cast<size_t>(r)], jc);
      }
      C_A.resize(nrows, k);
      for (Index c = 0; c < k; ++c)
        C_A.col(c) = C.col(active_idx[static_cast<size_t>(c)]);
      C_V.resize(nrows, m);
      for (Index c = 0; c < m; ++c)
        C_V.col(c) = C.col(passive_idx[static_cast<size_t>(c)]);
    }

    // Fast path when off-diagonal block B is identically zero: only active
    // columns rotate among themselves.
    if (!(B.squaredNorm() > RealOf<T>(0))) {
      Matrix<T> E_AA = expm_antihermitian(K_AA);
      Matrix<T> C_new = C;
      if (contiguous) {
        C_new.leftCols(k).noalias() = C.leftCols(k) * E_AA;
      } else {
        Matrix<T> C_new_A = C_A * E_AA;
        for (Index c = 0; c < k; ++c)
          C_new.col(active_idx[static_cast<size_t>(c)]) = C_new_A.col(c);
      }
      return C_new;
    }

    // Thin QR: B = Q_V * R with Q_V (m x k) orthonormal, R (k x k) upper tri.
    Eigen::HouseholderQR<Matrix<T>> qr(B);
    Matrix<T> R = qr.matrixQR().topRows(k).template triangularView<Eigen::Upper>();
    Matrix<T> Q_V = qr.householderQ() * Matrix<T>::Identity(m, k);

    // 2k x 2k anti-Hermitian generator in the orthonormal subspace [A, Q_V].
    Matrix<T> S = Matrix<T>::Zero(2 * k, 2 * k);
    S.topLeftCorner(k, k) = K_AA;
    S.topRightCorner(k, k) = -R.adjoint();
    S.bottomLeftCorner(k, k) = R;

    Matrix<T> E = expm_antihermitian(S);
    const auto E11 = E.topLeftCorner(k, k);
    const auto E12 = E.topRightCorner(k, k);
    const auto E21 = E.bottomLeftCorner(k, k);
    Matrix<T> E22mI = E.bottomRightCorner(k, k) - Matrix<T>::Identity(k, k);

    Matrix<T> C_new(nrows, ncols);
    if (contiguous) {
      const auto C_A_view = C.leftCols(k);
      const auto C_V_view = C.rightCols(m);
      Matrix<T> W = C_V_view * Q_V;
      C_new.leftCols(k).noalias() = C_A_view * E11 + W * E21;
      Matrix<T> Y = C_A_view * E12 + W * E22mI;
      C_new.rightCols(m) = C_V_view;
      C_new.rightCols(m).noalias() += Y * Q_V.adjoint();
    } else {
      Matrix<T> W = C_V * Q_V;
      Matrix<T> C_new_A = C_A * E11 + W * E21;
      Matrix<T> Y = C_A * E12 + W * E22mI;
      C_V.noalias() += Y * Q_V.adjoint();
      for (Index c = 0; c < k; ++c)
        C_new.col(active_idx[static_cast<size_t>(c)]) = C_new_A.col(c);
      for (Index c = 0; c < m; ++c)
        C_new.col(passive_idx[static_cast<size_t>(c)]) = C_V.col(c);
    }
    return C_new;
  }

} // namespace OpenOrbitalOptimizer

#endif
```


