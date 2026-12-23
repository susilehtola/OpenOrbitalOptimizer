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
  /// each iteration solves an equality-constrained KKT system for
  /// the step from the current iterate, walks the longest feasible
  /// step in that direction, and either drops the most-negative
  /// Lagrange multiplier or adds the blocking constraint to the
  /// working set. The cost is polynomial in the polytope dimension,
  /// which matters because enumerating faces instead would cost
  /// 2^(n_p+1)-1 per particle -- intractable for the npars in the
  /// tens that show up when several differently-occupied orbitals
  /// straddle the Aufbau Fermi level in a large degenerate group.
  /// H is symmetric but not necessarily
  /// positive-definite; the algorithm still terminates because of
  /// the iteration cap. Directions without curvature are followed to
  /// the boundary.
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
    // divides by whatever roundoff leaves in the last pivots.
    auto solve_system = [tol](const Matrix<Tbase> & A, const Vector<Tbase> & b) {
      Eigen::ColPivHouseholderQR<Matrix<Tbase>> qr(A);
      const Tbase threshold = tol * Tbase(A.rows());
      qr.setThreshold(threshold);
      if(qr.isInvertible()) return Vector<Tbase>(qr.solve(b));
      Eigen::CompleteOrthogonalDecomposition<Matrix<Tbase>> cod;
      cod.setThreshold(threshold);
      cod.compute(A);
      return Vector<Tbase>(cod.solve(b));
    };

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
      std::vector<size_t> active_sum_p;
      for(size_t p = 0; p < nparts; p++)
        if(sum_active[p]) active_sum_p.push_back(p);
      const size_t n_eq = active_sum_p.size();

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

        Vector<Tbase> step_free;
        if(n_eq == 0) {
          try {
            step_free = solve_system(H_red, -grad_free);
          } catch(...) { solved = false; }
          if(solved && !step_free.allFinite()) solved = false;
        } else {
          // Map each particle p with active sum-cap to its free-axis
          // local positions (rows of the constraint matrix).
          std::vector<std::vector<size_t>> particle_free(nparts);
          for(size_t k = 0; k < n_free; k++)
            particle_free[particle_of[free_axes[k]]].push_back(k);

          Matrix<Tbase> KKT = Matrix<Tbase>::Zero(n_free + n_eq, n_free + n_eq);
          Vector<Tbase> rhs = Vector<Tbase>::Zero(n_free + n_eq);
          KKT.block(0, 0, n_free, n_free) = H_red;
          rhs.segment(0, n_free) = -grad_free;
          for(size_t c = 0; c < n_eq; c++) {
            for(size_t local : particle_free[active_sum_p[c]]) {
              KKT(n_free + c, local) = 1;
              KKT(local, n_free + c) = 1;
            }
            // Step must preserve the active sum-cap equality, so
            // RHS for this constraint is 0 (not 1).
          }
          Vector<Tbase> sol;
          try {
            sol = solve_system(KKT, rhs);
          } catch(...) { solved = false; }
          if(solved && !sol.allFinite()) solved = false;
          if(solved) {
            step_free = sol.segment(0, n_free);
            for(size_t c = 0; c < n_eq; c++)
              nu(active_sum_p[c]) = sol(n_free + c);
          }
        }
        // Where the system is singular the step leaves out the slope
        // along the directions without curvature, and that slope is what
        // it fails to balance. The model falls along it at constant rate
        // and it preserves the active sum-caps, so follow it to the
        // boundary. Scaled to unit size, so that the walk there does not
        // magnify components it regards as zero.
        bool flat_descent = false;
        Tbase roundoff = 0;  // of a slope on the free axes
        if(solved) {
          Vector<Tbase> unbalanced = grad_free + H_red * step_free;
          for(size_t k = 0; k < n_free; k++)
            unbalanced(k) += nu(particle_of[free_axes[k]]);
          roundoff = tol * Tbase(n_free)
            * (g_red.template lpNorm<Eigen::Infinity>()
               + grad_free.template lpNorm<Eigen::Infinity>()
               + H_red.template lpNorm<Eigen::Infinity>()
               * step_free.template lpNorm<Eigen::Infinity>());
          const Tbase slope = unbalanced.template lpNorm<Eigen::Infinity>();
          if(slope > roundoff) {
            step_free = -unbalanced / slope;
            flat_descent = true;
          }
        }
        // The Newton step descends only where the free block is
        // positive definite. On negative or indefinite curvature it
        // points uphill, and since every free axis was just dropped
        // from its lower bound, lam is still zero along it: the
        // feasibility walk below then reads alpha = -lam_i/p_i = 0,
        // moves nowhere, and re-adds the axis it just dropped. The
        // working set returns to what it was an iteration earlier, so
        // the search two-cycles until max_iter and reports lam = 0 --
        // no step at all on precisely the curvature where a step
        // helps most.
        //
        // Steepest descent is always a descent direction, and on the
        // active sum-caps it stays feasible once its component along
        // each of them is removed.
        const bool steepest_descent =
          solved && grad_free.dot(step_free) >= Tbase(0);
        newton_step = !steepest_descent && !flat_descent;
        if(steepest_descent) {
          step_free = -grad_free;
          for(size_t c = 0; c < n_eq; c++) {
            const size_t p = active_sum_p[c];
            Tbase sum = 0;
            size_t count = 0;
            for(size_t k = 0; k < n_free; k++)
              if(particle_of[free_axes[k]] == p) {
                sum += step_free(k);
                count++;
              }
            if(count > 0) {
              const Tbase mean = sum / Tbase(count);
              for(size_t k = 0; k < n_free; k++)
                if(particle_of[free_axes[k]] == p) step_free(k) -= mean;
            }
          }
          // At the minimum only roundoff is left, and the walk to the
          // boundary would magnify it.
          if(step_free.template lpNorm<Eigen::Infinity>() <= roundoff)
            step_free.setZero();
        }
        if(solved) {
          step_slope = grad_free.dot(step_free);
          step_curvature = (step_free.transpose() * H_red * step_free).value();
          for(size_t k = 0; k < n_free; k++)
            p_step(free_axes[k]) = step_free(k);
        }
      }

      if(!solved) break;  // singular KKT; keep best lam so far

      if(p_step.template lpNorm<Eigen::Infinity>() < tol) {
        // Step is zero -> we're at the QP optimum on the current
        // working set. Check Lagrange multipliers; drop the most-
        // negative active inequality, or stop if all multipliers are
        // non-negative.
        Vector<Tbase> grad_at_lam = g + H * lam;
        int    worst_kind = 0;   // 0 none, 1 non-neg axis, 2 sum-cap
        size_t worst_axis = npars;
        size_t worst_p    = nparts;
        Tbase  worst_val  = -tol;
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
      // step carries its own scale: on the free block it solves
      // H_red p = -grad_free while preserving every active sum-cap,
      // so p'H_red p = -grad_free'p identically and the
      // one-dimensional minimum -slope/curvature sits at unit length.
      // The other steps carry no such scale, so unit length means
      // nothing along them and the minimum has to be computed: on a
      // stiff indefinite block the Rayleigh quotient curvature/-slope runs well above two, and a unit
      // step then overshoots the minimum far enough to come out above
      // where it started -- an ODA step that raises the very model it
      // is minimising. Where the curvature is not positive the model
      // falls monotonically and its least value over the polytope is
      // on the boundary, so the step runs to the first constraint
      // rather than stopping at a length that means nothing here;
      // capping it at one reduces this search to steepest descent
      // with an arbitrary scale, which crawls, costing hundreds of
      // iterations on a concave model to cover what one boundary step
      // covers.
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
