/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#ifndef OPENORBITALOPTIMIZER_SIMPLEX_WEIGHTS_HPP
#define OPENORBITALOPTIMIZER_SIMPLEX_WEIGHTS_HPP

#include "types.hpp"
#include "eigen_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

namespace OpenOrbitalOptimizer {
  namespace HelperRoutines {

  /// How the A/EDIIS weight minimisation finished. The caller logs this;
  /// the routine itself takes no log sink, which is what lets it live
  /// outside the solver.
  enum class AEDIISExit {
    trivial,       ///< One entry, nothing to optimise.
    converged,     ///< A macroiteration improved the target by less
                   ///< than the tolerance.
    iteration_cap  ///< Ran out of macroiterations first.
  };

  /// Minimised weights plus how the minimisation ended.
  template <class Tbase>
  struct AEDIISResult {
    Vector<Tbase> weights;
    size_t macroiterations;
    AEDIISExit exit;
    Tbase final_change;
  };

  /// Calculate ADIIS weights by minimizing quadratic form
  template <class Tbase>
  AEDIISResult<Tbase> aediis_weights(const Vector<Tbase> & b,
                                     const Matrix<Tbase> & A) {
    if(b.size()<=1) {
      // Nothing to optimize. Zero entries reaches this too: the restart
      // branch at the end reads x(0) unconditionally, which on an empty
      // vector is a read past the end that only an assertions build
      // reports. Unreachable while the solver is the only caller, since
      // it passes one term per history entry, but the routine no longer
      // gets to assume that.
      return {Vector<Tbase>::Ones(b.size()), 0,
              AEDIISExit::trivial, Tbase(0)};
    }

    // Parameters
    const size_t max_iter = 1000000;
    const Tbase df_tol = Tbase(1e-8);

    std::function<Tbase(const Vector<Tbase> & x)> fx = [b, A](const Vector<Tbase> & x) {
      return Tbase(1)/Tbase(2)*(x.transpose()*A*x).value() + b.dot(x);
    };

    std::function<Tbase(const Vector<Tbase> &, const Vector<Tbase> &)> optimal_step = [b, A](const Vector<Tbase> & current_direction, const Vector<Tbase> & x) {
      return -((current_direction.transpose()*A*x).value() + b.dot(current_direction))
             / (current_direction.transpose()*A*current_direction).value();
    };

    /// Make initial guesses for parameters
    std::vector<Vector<Tbase>> xguess;
    // Center point
    xguess.push_back(Vector<Tbase>::Constant(b.size(), Tbase(1)/b.size()));
    // "Gauss" points
    for(Index i=0;i<b.size();i++) {
      Vector<Tbase> xtr = Vector<Tbase>::Constant(b.size(), Tbase(1)/(b.size()+2));
      xtr(i) *= 3;
      xguess.push_back(xtr);
    }
    // End points
    for(Index i=0;i<b.size();i++) {
      Vector<Tbase> xtr = Vector<Tbase>::Zero(b.size());
      xtr(i) = Tbase(1);
      xguess.push_back(xtr);
    }

    // Find minimum
    Vector<Tbase> yguess(xguess.size());
    for(size_t i=0;i<xguess.size();i++)
      yguess[i] = fx(xguess[i]);

    IndexVector idx(sort_index_ascending(yguess));
    Vector<Tbase> x = xguess[idx[0]];

    /// Matrix of search directions
    Matrix<Tbase> search_directions = Matrix<Tbase>::Identity(b.size(), b.size());

    /// Evaluate initial point
    auto current_point = fx(x);
    auto old_x = x;

    // Powell algorithm
    // Recorded where the routine leaves the loop, so the caller can
    // report it without this routine needing a log sink.
    AEDIISExit exit_reason = AEDIISExit::iteration_cap;
    size_t exit_iterations = 0;
    Tbase exit_change = Tbase(0);

    for(size_t imacro=0; imacro<max_iter; imacro++) {
      Tbase curval(current_point);

      for(Index i=0; i<b.size(); i++) {
        Vector<Tbase> c_i(search_directions.col(i));
        // x -> (1-step)*x + step*c_i = x + step*(c_i-x)
        Tbase step = optimal_step(c_i-x, x);
        if(!std::isnormal(step))
          continue;
        //printf("Direction %i: optimal step %e\n",i,step);
        if(step > Tbase(0) and step <= Tbase(1)) {
          auto new_point = fx(x+step*(c_i-x));
          //printf("Direction %i: optimal step changes energy by %e\n",(int) i,new_point.first - current_point.first);
          if(new_point < current_point) {
            x += step*(c_i-x);
            current_point = new_point;
          }
        }
      }

      Tbase dE = current_point - curval;
      //printf("Macroiteration %i changed energy by %e\n", imacro, dE);

      // Update in x
      Vector<Tbase> dx = x - old_x;

      // Repeat line search along this direction
      Tbase step = optimal_step(dx, x);
      // The direction is a difference of two points of the simplex,
      // so it preserves their unit sum but not their signs: along it
      // every coordinate whose component is negative falls, and once
      // one has reached zero the next step carries it below. These
      // weights multiply densities, and a negative one asks the
      // extrapolation for a density no combination of the history can
      // produce, so the step stops at the first coordinate to reach
      // zero. ``optimal_step`` is the unconstrained minimiser of the
      // quadratic along the direction and knows nothing of the
      // bounds; the caller's own 0 < step <= 1 test bounds the
      // length, not the feasibility.
      for(Index i = 0; i < dx.size(); i++)
        if(dx(i) < Tbase(0))
          step = std::min(step, -x(i) / dx(i));
      if(std::isnormal(step) and step > Tbase(0) and step <= Tbase(1)) {
        auto new_point = fx(x+step*dx);
        if(new_point < current_point) {
          x += step*dx;
          //printf("Line search along dx changes energy by %e\n", new_point-current_point);
          current_point = new_point;
          dE = current_point - curval;
        }
      }
      old_x = x;

      if(dE > -df_tol) {
          exit_reason = AEDIISExit::converged;
          exit_iterations = imacro;
          exit_change = dE;
        break;
      } else if(imacro==max_iter-1) {
          exit_reason = AEDIISExit::iteration_cap;
          exit_iterations = imacro;
          exit_change = dE;
      }

    }

    // Handle the edge case where the last matrix has zero norm
    if(x(0)==Tbase(0)) {
      x.setZero();
      x(0)=Tbase(1);
      // Reset search directions
      search_directions.setIdentity();
      for(Index i=0; i<b.size(); i++) {
        Vector<Tbase> c_i(search_directions.col(i));
        // x -> (1-step)*x + step*c_i = x + step*(c_i-x)
        Tbase step = optimal_step(c_i-x, x);
        if(!std::isnormal(step))
          continue;
        if(step > Tbase(0) and step < Tbase(1)) {
          auto new_point = fx(x+step*(c_i-x));
          if(new_point < current_point) {
            x += step*(c_i-x);
            current_point = new_point;
          }
        }
      }
    }

    //printf("Current energy %e\n",current_point);
    //throw std::logic_error("Stop");

    return {x, exit_iterations, exit_reason, exit_change};
  }
  } // namespace HelperRoutines
} // namespace OpenOrbitalOptimizer

#endif // OPENORBITALOPTIMIZER_SIMPLEX_WEIGHTS_HPP
