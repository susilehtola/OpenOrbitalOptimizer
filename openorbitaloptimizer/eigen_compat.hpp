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

  /// Real component type of a (possibly complex) scalar.
  template <class T>
  using RealOf = typename Eigen::NumTraits<T>::Real;

  /// Stack a vector of column vectors into one long column vector. Replaces
  /// arma::join_cols on Cols.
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

  /// Vectorise a real-valued matrix to a column vector (column-major), with no
  /// real/imag splitting.
  template <class T>
  std::enable_if_t<!Eigen::NumTraits<T>::IsComplex, Vector<T>>
  vectorise_real_imag(const Matrix<T> & M) {
    return Eigen::Map<const Vector<T>>(M.data(), M.size());
  }

  /// Vectorise a complex-valued matrix into a real column vector by stacking
  /// the real part on top of the imaginary part. Mirrors the layout the SCF
  /// solver relies on for real-valued optimisation over complex orbital
  /// rotations.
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

  /// Find every index i where pred(v[i]) is true. Stand-in for
  /// arma::find(some_predicate).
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

  /// Return the indices that sort v in ascending order (stable). Stand-in for
  /// arma::sort_index.
  template <class T>
  IndexVector sort_index_ascending(const Vector<T> & v) {
    IndexVector idx(v.size());
    std::iota(idx.data(), idx.data() + idx.size(), Index{0});
    std::stable_sort(idx.data(), idx.data() + idx.size(),
                     [&](Index a, Index b) { return v[a] < v[b]; });
    return idx;
  }

  /// True iff M contains a NaN. Eigen has allFinite() but not has_nan().
  template <class Mat>
  bool has_nan(const Mat & M) {
    return M.array().isNaN().any();
  }

  /// True iff M contains an infinity.
  template <class Mat>
  bool has_inf(const Mat & M) {
    return (M.array().isInf()).any();
  }

  /// exp(K) for an anti-Hermitian K = -K^\dagger, via the Hermitian
  /// eigendecomposition of iK: iK = U diag(w) U^\dagger with real w, so
  /// exp(K) = exp(-i * iK) = U diag(exp(-i w)) U^\dagger.
  ///
  /// This is the slower of the two routes for the scalar types Eigen
  /// exponentiates natively, and is reserved for those it does not --
  /// see expm_antihermitian.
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

  /// exp(K) for an anti-Hermitian K = -K^\dagger. Returns a matrix of the
  /// same scalar type as K, orthogonal for a real K and unitary for a
  /// complex one to round-off, which is what an orbital rotation has to be.
  ///
  /// Eigen's matrix exponential -- scaling and squaring with a diagonal
  /// Pade approximant -- is several times faster than diagonalising, and
  /// a real anti-symmetric K stays in real arithmetic throughout it: the
  /// approximant is a handful of matrix multiplications and one LU solve,
  /// so nothing has to be widened to complex to make eigenvalues real.
  ///
  /// It carries that Pade path only for the scalar types it names, though.
  /// Everything else it routes through a complex Schur decomposition,
  /// which for _Float128 is both slower than diagonalising iK directly
  /// (measured 49 s against 8.5 s at n = 150) and reintroduces the very
  /// complex promotion the Pade path avoids. So the choice is made on
  /// Eigen's own dispatch condition rather than on a copy of it: a copy
  /// would keep taking the Schur route in silence if Eigen ever dropped a
  /// type from the list, where naming the trait fails to compile if it
  /// goes away, and picks up any type Eigen adds.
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

  /// Symmetric / Hermitian eigensolver: solves A * evecs = evecs * diag(evals)
  /// with eigenvalues sorted in ascending order (referencing the lower triangle
  /// of A, matching Eigen::SelfAdjointEigenSolver). Handles 0x0 and 1x1 inputs
  /// without hitting Eigen's empty-matrix assertion; callers that want
  /// LAPACK-backed decompositions can enable Eigen's own EIGEN_USE_LAPACKE.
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

  /// Spectral norm ||K||_2 = sigma_max(K) = max |lambda(-i K)| of an
  /// anti-Hermitian matrix K = -K^\dagger.
  ///
  /// A K holding a non-finite entry has no spectral norm and is reported
  /// as NaN, which zero cannot do: zero is also the norm of K = 0.
  ///
  /// Otherwise K is scaled to unit largest magnitude and the factor is
  /// restored on the way out. The iteration runs on K^\dagger K, which
  /// squares the singular values, so unscaled it could only measure a K
  /// whose norm is within the square root of the type's range -- outside
  /// that the spectrum underflows to zero or overflows to infinity.
  ///
  /// Runs up to min(N, 32) steps of reorthogonalised Lanczos on the Hermitian
  /// positive-semidefinite operator K^\dagger K (staying in real arithmetic for
  /// real K) until the Ritz residual bound satisfies
  /// res_bound <= 100 * eps * lam_max (scaling with RealOf<T>
  /// so float, double, and _Float128 each keep full working precision). When
  /// converged via the residual criterion, returns sqrt(lam_max + res_bound)
  /// so the norm is accurate to O(eps) and never under-estimated.
  ///
  /// Reaching an invariant subspace does not end it. A reducible K has
  /// subspaces no Krylov iteration can cross, and the subspace maximum
  /// is then not the matrix maximum, so the iteration restarts from the
  /// column of K left furthest outside the span built so far. It stops
  /// only once the columns -- which span the range of K -- have nothing
  /// left outside that span, at which point every singular value has
  /// been seen. Each restart opens a new block of the tridiagonal
  /// matrix, and both the residual bound and the tolerance it is judged
  /// against are scoped to the block currently being built, so a block
  /// that is already exhausted cannot certify the one that is not.
  ///
  /// If the
  /// iteration cap is reached without converging to 100 * eps (for example, on
  /// tightly clustered spectra), or columns remain outside the span with no
  /// restart left to build from them, falls back to the exact Hermitian
  /// eigendecomposition of -i K rather than approximating with ||K||_F.
  template <class T>
  RealOf<T> spectral_norm_antihermitian(const Matrix<T> & K) {
    using R = RealOf<T>;
    const Index n = K.rows();
    if (n == 0)
      return R(0);
    if (n == 1)
      return std::abs(K(0, 0));

    // A matrix with a non-finite entry has no spectral norm, and zero is
    // the one answer that cannot be told apart from the K = 0 that
    // genuinely has norm zero: a caller testing the result learns
    // nothing, and one dividing into it to size a step gets a quotient
    // built from a matrix it never examined. Hand the non-finiteness
    // back so it stays visible.
    if (!K.allFinite())
      return std::numeric_limits<R>::quiet_NaN();

    // Past the check above every entry is finite, so a largest magnitude
    // that is not positive is a zero matrix.
    const R scale = K.cwiseAbs().maxCoeff();
    if (scale <= R(0))
      return R(0);

    // Everything below runs on K scaled to unit largest magnitude, and
    // the factor goes back on at every exit. The iteration works on
    // K^dagger K, whose eigenvalues are the squares of the singular
    // values wanted, so the squaring sets the range of K this can
    // measure at all: a K of norm 1e-200 squares to exactly zero in
    // double and the whole spectrum underflows, reporting a norm of zero
    // for a matrix that has one, and a K of norm 1e200 squares to
    // infinity at the other end. Scaled to unit magnitude nothing a
    // finite K can hold squares out of range.
    const Matrix<T> Ks = K / scale;
    const R frob = Ks.norm();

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
    Vector<T> v0 = Ks * u;
    R v0_norm = v0.norm();
    const R min_seed = R(1e-6) * frob / std::sqrt(R(n));
    if (v0_norm <= min_seed) {
      Index best_col = 0;
      R best_sq = R(0);
      for (Index c = 0; c < n; ++c) {
        R sq = Ks.col(c).squaredNorm();
        if (sq > best_sq) {
          best_sq = sq;
          best_col = c;
        }
      }
      if (best_sq <= R(0))
        return R(0);
      v0 = Ks.col(best_col);
      v0_norm = std::sqrt(best_sq);
    }
    v0 /= v0_norm;

    const Index max_steps = std::min<Index>(n, Index{32});
    Matrix<T> V(n, max_steps);
    V.col(0) = v0;
    std::vector<R> alpha(static_cast<size_t>(max_steps), R(0));
    std::vector<R> beta(static_cast<size_t>(max_steps), R(0));

    const R eps = std::numeric_limits<R>::epsilon();
    // Scale the convergence criterion strictly with the working precision so
    // _Float128 retains full precision and double reaches ~1e-14 relative error.
    const R rel_tol = R(100) * eps;

    // Largest diagonal entry of Ks^dagger Ks. Each diagonal entry is that
    // operator's Rayleigh quotient at a unit coordinate vector, so this is
    // a certified lower bound on its largest eigenvalue, and scaling puts
    // it at or above one. It is the yardstick the off-diagonal beta is
    // measured against below, and the running alpha sharpen it as they
    // come in.
    const Vector<R> col_sq = Ks.colwise().squaredNorm().transpose();
    R lam_ref = col_sq.maxCoeff();

    // The restart below leaves the tridiagonal matrix block diagonal, and
    // the residual bound only describes the block the iteration is
    // currently in: these track where that block starts and the largest
    // eigenvalue the finished blocks gave up. A finished block is an
    // exhausted Krylov space, so its Ritz values are eigenvalues of
    // Ks^dagger Ks itself rather than estimates, and carrying their
    // maximum forward loses nothing.
    Index block_start = 0;
    R lam_done = R(0);

    for (Index m = 0; m < max_steps; ++m) {
      Vector<T> z = Ks * V.col(m);
      Vector<T> w = Ks.adjoint() * z;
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

      // Judge the off-diagonal against the size of the eigenvalue being
      // sought, which is what "negligible" has to mean for it. Measuring
      // it against the Frobenius norm squared instead measures it against
      // the sum of every eigenvalue, which exceeds the largest one by up
      // to a factor of the dimension: at N = 1000 in float that puts the
      // threshold around a percent of the leading eigenvalue, so a step
      // whose residual is merely small is read as an exhausted Krylov
      // space and the norm is returned several percent low on a spectrum
      // with nothing adversarial about it.
      lam_ref = std::max(lam_ref, a);
      const R breakdown_tol = R(100) * eps * lam_ref;
      const bool invariant = (b <= breakdown_tol);
      const bool last = (m + 1 == max_steps);
      if (invariant || last || (m >= 3 && (m % 2 == 1))) {
        // Only the active block. Diagonalising the whole block-diagonal
        // matrix instead reports the residual of whichever Ritz value
        // happens to be largest across every block, and a Ritz vector
        // supported on a finished block has a zero last component: its
        // residual bound is zero, correctly, because that block is
        // converged exactly. Read as a statement about K that zero is a
        // claim the iteration has not earned -- the active block is still
        // moving, and its own eigenvalues can be the larger ones. The
        // bound has to come from the block the next step would refine.
        const Index dim = m + 1 - block_start;
        Matrix<R> T_mat = Matrix<R>::Zero(dim, dim);
        for (Index i = 0; i < dim; ++i) {
          const size_t idx = static_cast<size_t>(block_start + i);
          T_mat(i, i) = alpha[idx];
          if (i + 1 < dim) {
            T_mat(i, i + 1) = beta[idx];
            T_mat(i + 1, i) = beta[idx];
          }
        }
        Eigen::SelfAdjointEigenSolver<Matrix<R>> es(T_mat);
        const R lam_block = std::max(R(0), es.eigenvalues()(dim - 1));
        const R res_bound = b * std::abs(es.eigenvectors()(dim - 1, dim - 1));
        if (invariant) {
          // A closed Krylov space means this subspace is exhausted, not
          // that it holds the largest singular value. A reducible K
          // splits into blocks that the iteration cannot cross, and the
          // seed is pushed through K to put it in the range, so any block
          // whose part of the seed lies in that block's nullspace -- and
          // every odd-dimensional anti-Hermitian block has a nullspace --
          // drops out of the seed entirely. What comes back is then the
          // norm of the blocks that survived, which can be arbitrarily
          // far below the norm of K.
          //
          // So restart in the orthogonal complement rather than
          // returning, taking the column of Ks left furthest outside the
          // span. The columns span the range of Ks, so once none of them
          // has anything left outside it, every singular value has been
          // seen and the subspace maximum is the matrix maximum. Zeroing
          // beta uncouples the restart in the tridiagonal matrix, which
          // keeps the recurrence from reaching back across the join; the
          // eigenvalues the closed block reached are kept in lam_done
          // instead, since the convergence test below is scoped to the
          // block the iteration is working in.
          lam_done = std::max(lam_done, lam_block);

          // Restart against the whole accumulated basis, not just the
          // block that closed: the new direction has to be new to every
          // block, or the iteration walks back into one it has finished.
          const auto Vm = V.leftCols(m + 1);
          const Matrix<T> H = Vm.adjoint() * Ks;
          Index best_col = -1;
          R best_res = rel_tol * lam_ref;
          for (Index c = 0; c < n; ++c) {
            // Orthonormal Vm, so Pythagoras gives the residual without
            // forming it. The cancellation here is immaterial: this
            // only ranks the candidates, and the winner's residual is
            // formed and measured before it is used.
            const R res_sq = col_sq(c) - H.col(c).squaredNorm();
            if (res_sq > best_res) {
              best_res = res_sq;
              best_col = c;
            }
          }
          if (best_col < 0)
            // The columns span the range of Ks, so with none of them left
            // outside the basis every singular value has been seen and the
            // largest the finished blocks gave is the largest there is.
            return scale * std::sqrt(lam_done);
          if (!last) {
            Vector<T> r = Ks.col(best_col);
            for (int pass = 0; pass < 2; ++pass) {
              Vector<T> h = Vm.adjoint() * r;
              r -= Vm * h;
            }
            const R rn = r.norm();
            if (rn > R(0)) {
              beta[static_cast<size_t>(m)] = R(0);
              V.col(m + 1) = r / rn;
              block_start = m + 1;
              continue;
            }
          }
          // Columns are left over but no restart can be built from them,
          // either because this was the last step or because the winner
          // collapsed into the basis under reorthogonalisation. Anything
          // returned here would be the norm of a part of Ks, so take the
          // exact eigenvalues instead.
          break;
        }
        // Judge the residual against the active block's own Ritz value.
        // Measuring it against the maximum over the finished blocks too
        // would restore exactly the masking this scoping removes, in the
        // milder form of a threshold loosened by another block's spectrum.
        if (lam_block > R(0) && res_bound <= rel_tol * lam_block)
          return scale * std::sqrt(std::max(lam_done, lam_block + res_bound));
        if (last)
          break;
      }

      V.col(m + 1) = w / b;
    }

    // Iteration cap reached before tight convergence: fall back to the exact
    // Hermitian eigenvalues of -i K so the trust radius is exact to round-off.
    Matrix<std::complex<R>> KI =
        Ks.template cast<std::complex<R>>() * std::complex<R>(R(0), R(-1));
    KI = std::complex<R>(R(1) / R(2)) * (KI + KI.adjoint().eval());
    Vector<R> ev;
    Matrix<std::complex<R>> evecs_unused;
    sym_eig(KI, ev, evecs_unused, false);
    return (ev.size() > 0) ? scale * ev.cwiseAbs().maxCoeff() : R(0);
  }

  /// Compute C * exp(tK) for an anti-Hermitian matrix tK = -tK^\dagger whose
  /// sub-block on passive_idx x passive_idx is identically zero, with
  /// active_idx (size k) and passive_idx (size m = N - k) partitioning
  /// {0, ..., N - 1}. When 0 < k < N / 4, performs a thin QR of the m x k
  /// off-diagonal block tK(passive, active) and exponentiates only a 2k x 2k
  /// anti-Hermitian matrix, reducing cost from O(N^3) to O(N^2 k) while
  /// matching C * expm_antihermitian(tK) to machine precision.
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
    // columns rotate among themselves. A non-finite B is not a zero one,
    // and must not take this path: it would return C with the passive
    // columns untouched and every entry finite, reporting a rotation
    // that quietly did nothing where the general path below carries the
    // non-finite entry into the result for the caller to test.
    if (B.squaredNorm() <= RealOf<T>(0)) {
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
