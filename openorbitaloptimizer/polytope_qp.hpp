/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#ifndef OPENORBITALOPTIMIZER_POLYTOPE_QP_HPP
#define OPENORBITALOPTIMIZER_POLYTOPE_QP_HPP

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace OpenOrbitalOptimizer {
  namespace HelperRoutines {

  /// Minimise ½ lam^T H lam + g^T lam on the product-of-simplices
  /// polytope { lam : lam_i >= 0, sum_{i in particle p} lam_i <= 1 }
  /// via a primal active-set QP. Working set is the indices of axes
  /// pinned at zero plus the particles whose sum-cap is binding;
  /// each iteration solves for the Newton step from the current
  /// iterate among the directions that keep every binding sum
  /// unchanged, walks the longest feasible step in that direction,
  /// and either drops the most-negative Lagrange multiplier or adds
  /// the blocking constraint to the working set. The cost is
  /// polynomial in the polytope dimension, which matters because
  /// enumerating faces instead would cost 2^(n_p+1)-1 per particle --
  /// intractable for the npars in the tens that show up when several
  /// differently-occupied orbitals straddle the Aufbau Fermi level in
  /// a large degenerate group. H is symmetric but not necessarily
  /// positive-definite; the algorithm still terminates because of the
  /// iteration cap. Directions without curvature are followed to the
  /// boundary. Scaling H and g by a common factor leaves the minimiser
  /// unchanged.
  template <class Tbase>
  std::pair<Vector<Tbase>, Tbase> solve_polytope_qp(
      const Matrix<Tbase> & H,
      const Vector<Tbase> & g,
      Tbase E_orig,
      const std::vector<size_t> & particle_off,
      const std::vector<size_t> & particle_len) {
    const size_t npars = g.size();
    const size_t nparts = particle_off.size();
    const Tbase eps = std::numeric_limits<Tbase>::epsilon();
    const Tbase tol = 100 * eps;

    auto model_value = [&](const Vector<Tbase> & lam) {
      return E_orig + g.dot(lam)
                    + Tbase(1)/Tbase(2) * (lam.transpose() * H * lam).value();
    };

    // A singular system goes to the minimum-norm solver. The pivoted QR
    // divides by whatever roundoff leaves in the last pivots. That
    // roundoff is relative to the magnitude of the terms A was summed
    // from, which can cancel in all of its elements.
    auto solve_system = [tol](const Matrix<Tbase> & A, const Vector<Tbase> & b,
                              Tbase magnitude) {
      Eigen::ColPivHouseholderQR<Matrix<Tbase>> qr(A);
      const Tbase smallest_pivot = tol * Tbase(A.rows())
        * std::max(magnitude, qr.maxPivot());
      if(qr.maxPivot() <= smallest_pivot)
        return Vector<Tbase>(Vector<Tbase>::Zero(A.rows()));
      const Tbase threshold = smallest_pivot / qr.maxPivot();
      qr.setThreshold(threshold);
      if(qr.isInvertible()) return Vector<Tbase>(qr.solve(b));
      Eigen::CompleteOrthogonalDecomposition<Matrix<Tbase>> cod;
      cod.setThreshold(threshold);
      cod.compute(A);
      return Vector<Tbase>(cod.solve(b));
    };

    // What roundoff leaves of a multiplier that is zero.
    const Tbase multiplier_tol = npars == 0 ? Tbase(0)
      : tol * (g.template lpNorm<Eigen::Infinity>()
               + H.template lpNorm<Eigen::Infinity>());

    // Per-axis -> particle map.
    std::vector<size_t> particle_of(npars, nparts);
    for(size_t p = 0; p < nparts; p++)
      for(size_t i = particle_off[p]; i < particle_off[p] + particle_len[p]; i++)
        particle_of[i] = p;

    // Initial state: lam = 0, all non-neg constraints active, no
    // sum-caps active. Iteratively drop / add constraints until KKT.
    Vector<Tbase> lam = Vector<Tbase>::Zero(npars);
    std::vector<bool> at_zero(npars, true);
    std::vector<bool> sum_active(nparts, false);
    Vector<Tbase> nu = Vector<Tbase>::Zero(nparts);  // sum-cap multipliers

    const int max_iter = 8 * int(npars + nparts) + 16;
    for(int iter = 0; iter < max_iter; iter++) {
      std::vector<size_t> free_axes;
      for(size_t i = 0; i < npars; i++)
        if(!at_zero[i]) free_axes.push_back(i);
      const size_t n_free = free_axes.size();

      Vector<Tbase> p_step = Vector<Tbase>::Zero(npars);
      nu.setZero();
      bool solved = true;
      // Slope and curvature of the model along the step that is about
      // to be taken, and whether that step is the Newton step, the only
      // one that carries its own scale. Positive curvature means the
      // model has a one-dimensional minimum along the step; non-positive
      // means it falls all the way to the polytope boundary.
      Tbase step_slope = 0;
      Tbase step_curvature = 0;
      bool newton_step = true;

      if(n_free > 0) {
        Matrix<Tbase> H_red(n_free, n_free);
        for(size_t r = 0; r < n_free; r++)
          for(size_t c = 0; c < n_free; c++)
            H_red(r, c) = H(free_axes[r], free_axes[c]);
        Vector<Tbase> g_red(n_free);
        Vector<Tbase> lam_red(n_free);
        for(size_t k = 0; k < n_free; k++) {
          g_red(k) = g(free_axes[k]);
          lam_red(k) = lam(free_axes[k]);
        }
        // Gradient of objective at lam, restricted to free axes
        // (at-zero axes contribute nothing since lam_i = 0 there).
        Vector<Tbase> grad_free = H_red * lam_red + g_red;

        // Orthonormal basis of the steps that keep the active sums
        // unchanged: a unit vector for each free axis of an uncapped
        // particle, and for a capped one the contrasts between an axis
        // and the mean of those before it. Solving in this basis keeps
        // the sums to roundoff whatever the magnitude of H, which
        // solving for the multipliers alongside the step does not.
        Matrix<Tbase> basis = Matrix<Tbase>::Zero(n_free, n_free);
        Index n_dir = 0;
        for(size_t p = 0; p < nparts; p++) {
          std::vector<size_t> own;
          for(size_t k = 0; k < n_free; k++) {
            if(particle_of[free_axes[k]] != p) continue;
            if(!sum_active[p]) {
              basis(k, n_dir++) = 1;
            } else {
              if(!own.empty()) {
                const Tbase m = Tbase(own.size());
                const Tbase norm = std::sqrt(m * (m + Tbase(1)));
                for(size_t j : own) basis(j, n_dir) = Tbase(1) / norm;
                basis(k, n_dir++) = -m / norm;
              }
              own.push_back(k);
            }
          }
          // At a minimum over the free axes their gradients are all
          // equal, and minus that value is the multiplier of the cap.
          if(!own.empty()) {
            Tbase sum = 0;
            for(size_t k : own) sum += grad_free(k);
            nu(p) = -sum / Tbase(own.size());
          }
        }
        basis.conservativeResize(Eigen::NoChange, n_dir);

        // Everything below is in this basis until the step is mapped
        // back to the axes.
        const Matrix<Tbase> H_dir = basis.transpose() * H_red * basis;
        const Vector<Tbase> grad_dir = basis.transpose() * grad_free;
        Vector<Tbase> step_dir = Vector<Tbase>::Zero(n_dir);
        // Where H_dir is singular the step leaves out the slope along
        // the directions without curvature, and that slope is what it
        // fails to balance. The model falls along it at constant rate, so
        // follow it to the boundary. Scaled to unit size, so that the
        // walk there does not magnify components it regards as zero.
        bool flat_descent = false;
        // Roundoff of the gradient on the free axes, and of what the
        // step leaves unbalanced of it
        const Tbase H_max = H_red.template lpNorm<Eigen::Infinity>();
        const Tbase gradient_roundoff = tol * Tbase(n_free)
          * (g_red.template lpNorm<Eigen::Infinity>()
             + H_max * lam_red.template lpNorm<Eigen::Infinity>());
        if(n_dir > 0) {
          try {
            step_dir = solve_system(H_dir, -grad_dir, H_max);
          } catch(...) { solved = false; }
          if(solved && !step_dir.allFinite()) solved = false;
        }
        if(solved && n_dir > 0) {
          const Vector<Tbase> unbalanced = grad_dir + H_dir * step_dir;
          const Tbase roundoff = gradient_roundoff + tol * Tbase(n_free)
            * H_max * step_dir.template lpNorm<Eigen::Infinity>();
          const Tbase slope = unbalanced.template lpNorm<Eigen::Infinity>();
          if(slope > roundoff) {
            step_dir = -unbalanced / slope;
            flat_descent = true;
          }
        }
        // If the model curves downward in some direction, the Newton
        // step leads to a saddle point or uphill. The model then has no
        // minimum inside the free space, and falls without limit along
        // the direction of lowest curvature. Following that one to the
        // boundary adds a constraint, so this cannot go on for long.
        bool negative_curvature = false;
        if(n_dir > 0) {
          Eigen::SelfAdjointEigenSolver<Matrix<Tbase>> es(H_dir);
          if(es.eigenvalues()(0) < -tol * Tbase(n_free) * H_max) {
            negative_curvature = true;
            step_dir = es.eigenvectors().col(0);
            if(grad_dir.dot(step_dir) > Tbase(0)) step_dir = -step_dir;
          }
        }
        // Without curvature, roundoff can still turn the step uphill
        const bool steepest_descent = solved && !negative_curvature
          && grad_dir.dot(step_dir) >= Tbase(0);
        newton_step = !negative_curvature && !steepest_descent && !flat_descent;
        if(steepest_descent) {
          const Tbase slope = n_dir == 0 ? Tbase(0)
            : grad_dir.template lpNorm<Eigen::Infinity>();
          // At the minimum only roundoff is left, and the walk to the
          // boundary would magnify it.
          if(slope > gradient_roundoff) step_dir = -grad_dir / slope;
          else                          step_dir.setZero();
        }
        if(solved) {
          const Vector<Tbase> step_free = basis * step_dir;
          step_slope = grad_dir.dot(step_dir);
          step_curvature = step_dir.dot(H_dir * step_dir);
          for(size_t k = 0; k < n_free; k++)
            p_step(free_axes[k]) = step_free(k);
        }
      }

      if(!solved) break;  // no usable step; keep best lam so far

      if(p_step.template lpNorm<Eigen::Infinity>() < tol) {
        // Step is zero -> we're at the QP optimum on the current
        // working set. Check Lagrange multipliers; drop the most-
        // negative active inequality, or stop if all multipliers are
        // non-negative.
        Vector<Tbase> grad_at_lam = g + H * lam;
        int    worst_kind = 0;   // 0 none, 1 non-neg axis, 2 sum-cap
        size_t worst_axis = npars;
        size_t worst_p    = nparts;
        Tbase  worst_val  = -multiplier_tol;
        for(size_t i = 0; i < npars; i++) {
          if(!at_zero[i]) continue;
          Tbase mu = grad_at_lam(i)
                   + (sum_active[particle_of[i]]
                        ? nu(particle_of[i]) : Tbase(0));
          if(mu < worst_val) { worst_val = mu; worst_axis = i; worst_kind = 1; }
        }
        for(size_t p = 0; p < nparts; p++) {
          if(!sum_active[p]) continue;
          if(nu(p) < worst_val) { worst_val = nu(p); worst_p = p; worst_kind = 2; }
        }
        if(worst_kind == 0) break;  // KKT satisfied
        if(worst_kind == 1) at_zero[worst_axis] = false;
        else                sum_active[worst_p] = false;
        continue;
      }

      // Take the longest step alpha in [0, 1] that keeps lam feasible.
      Tbase alpha_max = std::numeric_limits<Tbase>::infinity();
      int    block_kind = 0;
      size_t block_axis = npars;
      size_t block_p    = nparts;
      for(size_t i = 0; i < npars; i++) {
        if(at_zero[i]) continue;
        if(p_step(i) < -tol) {
          Tbase a = -lam(i) / p_step(i);
          if(a < alpha_max) {
            alpha_max = a; block_axis = i; block_kind = 1;
          }
        }
      }
      for(size_t p = 0; p < nparts; p++) {
        if(sum_active[p]) continue;
        Tbase sum_lam = 0, sum_step = 0;
        for(size_t i = particle_off[p]; i < particle_off[p] + particle_len[p]; i++) {
          sum_lam += lam(i);
          sum_step += p_step(i);
        }
        if(sum_step > tol) {
          Tbase a = (Tbase(1) - sum_lam) / sum_step;
          if(a < alpha_max) {
            alpha_max = a; block_p = p; block_kind = 2;
          }
        }
      }

      // How far along the step the model stops falling. The Newton
      // step carries its own scale: among the directions that preserve
      // every active sum-cap it solves H p = -grad, so p'H p = -grad'p
      // identically and the one-dimensional minimum -slope/curvature
      // sits at unit length. The other steps carry no such scale, so
      // unit length means nothing along them and the minimum has to be
      // computed: on a stiff indefinite block the Rayleigh quotient
      // curvature/-slope runs well above two, and a unit step then
      // overshoots the minimum far enough to come out above where it
      // started -- an ODA step that raises the very model it is
      // minimising. Where the curvature is not positive the model falls
      // monotonically and its least value over the polytope is on the
      // boundary, so the step runs to the first constraint rather than
      // stopping at a length that means nothing here; capping it at one
      // reduces this search to steepest descent with an arbitrary
      // scale, which crawls, costing hundreds of iterations on a
      // concave model to cover what one boundary step covers.
      Tbase alpha_1d = 1;
      if(step_curvature <= Tbase(0)) alpha_1d = alpha_max;
      else if(!newton_step) alpha_1d = -step_slope / step_curvature;
      Tbase alpha = std::min(alpha_max, alpha_1d);
      // A descent ray that no constraint stops would leave the
      // polytope. It cannot arise here -- every axis is bounded below
      // and every particle's sum above -- but an unbounded alpha must
      // never reach lam.
      if(alpha >= std::numeric_limits<Tbase>::infinity()) alpha = 0;
      if(alpha < 0) alpha = 0;
      lam += alpha * p_step;
      for(size_t i = 0; i < npars; i++)
        if(lam(i) < 0 && lam(i) > -tol) lam(i) = 0;
      // Whatever stopped the step joins the working set. The test is
      // on the step having been cut short by a constraint rather than
      // on its length: a boundary step is exactly alpha_max and can
      // exceed one, and leaving its blocking constraint inactive would
      // let the next iteration propose the same direction again.
      if(block_kind != 0 && alpha_max <= alpha + tol) {
        if(block_kind == 1) at_zero[block_axis] = true;
        else                sum_active[block_p] = true;
      }
    }
    return std::make_pair(lam, model_value(lam));
  }
  } // namespace HelperRoutines
} // namespace OpenOrbitalOptimizer

#endif // OPENORBITALOPTIMIZER_POLYTOPE_QP_HPP
