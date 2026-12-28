

# File occupation\_newton.hpp

[**File List**](files.md) **>** [**openorbitaloptimizer**](dir_3072c93c56dfbbd2cb4eee0809487533.md) **>** [**occupation\_newton.hpp**](occupation__newton_8hpp.md)

[Go to the documentation of this file](occupation__newton_8hpp.md)


```C++
/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#ifndef OPENORBITALOPTIMIZER_OCCUPATION_NEWTON_HPP
#define OPENORBITALOPTIMIZER_OCCUPATION_NEWTON_HPP

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace OpenOrbitalOptimizer {
  namespace HelperRoutines {

  template <class Tbase>
  struct BoundedOccupationStep {
    struct Pin {
      Index orbital;    
      bool upper;       
      Index remaining;  
    };
    Vector<Tbase> step;
    bool found = false;
    std::vector<Pin> pins;
  };

  template <class Tbase>
  bool transfers_have_positive_curvature(const Matrix<Tbase> & H,
                                         const std::vector<Index> & types) {
    const Index n = H.rows();
    if(!H.allFinite()) return false;
    // Orthonormal basis of the transfers: the contrasts between an orbital
    // and the mean of those of its type before it.
    Matrix<Tbase> basis = Matrix<Tbase>::Zero(n, n);
    Index ntransfers = 0;
    for(Index k = 0; k < n; k++) {
      std::vector<Index> before;
      for(Index l = 0; l < k; l++)
        if(types.empty() || types[l] == types[k]) before.push_back(l);
      if(before.empty()) continue;
      const Tbase m = Tbase(before.size());
      const Tbase scale = std::sqrt(m / (m + Tbase(1)));
      for(Index l : before) basis(l, ntransfers) = -scale / m;
      basis(k, ntransfers++) = scale;
    }
    if(ntransfers == 0) return true;
    const auto transfers = basis.leftCols(ntransfers);
    const Matrix<Tbase> reduced = transfers.transpose() * H * transfers;
    const Eigen::SelfAdjointEigenSolver<Matrix<Tbase>> es(
        reduced, Eigen::EigenvaluesOnly);
    return es.info() == Eigen::Success
      && es.eigenvalues()(0) > Tbase(100)
           * std::numeric_limits<Tbase>::epsilon() * H.norm();
  }

  template <class Tbase>
  BoundedOccupationStep<Tbase> bounded_occupation_step(
      const Matrix<Tbase> & H, const Vector<Tbase> & energies,
      const Vector<Tbase> & occupations,
      const Vector<Tbase> & maximum_occupations,
      const std::vector<Index> & types = {}) {
    const Index n = energies.size();
    const auto type_of = [&](Index k) { return types.empty() ? Index(0) : types[k]; };
    Index ntypes = 0;
    for(Index k = 0; k < n; k++) ntypes = std::max(ntypes, type_of(k) + 1);
    std::vector<bool> pinned(n, false);
    BoundedOccupationStep<Tbase> result;
    result.step = Vector<Tbase>::Zero(n);
    // Pinning orbitals only takes transfers away, so once is enough.
    if(!transfers_have_positive_curvature(H, types)) return result;
    Vector<Tbase> eps_model = energies;
    for(Index round = 0; round < n; round++) {
      // An orbital with no other of its type to exchange with stays put.
      std::vector<Index> free_of_type(ntypes, 0);
      for(Index k = 0; k < n; k++)
        if(!pinned[k]) free_of_type[type_of(k)]++;
      std::vector<Index> border(ntypes, -1);
      Index nborder = 0;
      for(Index t = 0; t < ntypes; t++)
        if(free_of_type[t] >= 2) border[t] = nborder++;
      std::vector<Index> free_idx;
      for(Index k = 0; k < n; k++)
        if(!pinned[k] && border[type_of(k)] >= 0) free_idx.push_back(k);
      const Index nf = (Index) free_idx.size();
      if(nf == 0) break;

      // [ H  -1 ] [ dn ]   [ -eps ]
      // [ 1^T 0 ] [ mu ] = [   0  ]   with one border per type
      Matrix<Tbase> system = Matrix<Tbase>::Zero(nf + nborder, nf + nborder);
      Vector<Tbase> rhs = Vector<Tbase>::Zero(nf + nborder);
      for(Index a = 0; a < nf; a++) {
        for(Index b = 0; b < nf; b++)
          system(a, b) = H(free_idx[a], free_idx[b]);
        const Index t = nf + border[type_of(free_idx[a])];
        system(a, t) = Tbase(-1);
        system(t, a) = Tbase(1);
        rhs(a) = -eps_model(free_idx[a]);
      }
      const Vector<Tbase> solution = system.fullPivLu().solve(rhs);
      if(!solution.allFinite()) break;

      Vector<Tbase> direction = Vector<Tbase>::Zero(n);
      for(Index a = 0; a < nf; a++) direction(free_idx[a]) = solution(a);

      // How far along it before something hits a bound.
      Tbase alpha = 1;
      Index blocking = -1;
      for(Index a = 0; a < nf; a++) {
        const Index k = free_idx[a];
        const Tbase n_k = occupations(k) + result.step(k);
        const Tbase d_k = direction(k);
        Tbase limit = std::numeric_limits<Tbase>::infinity();
        if(d_k > 0)
          limit = (maximum_occupations(k) - n_k) / d_k;
        else if(d_k < 0)
          limit = -n_k / d_k;
        if(limit < alpha) {
          alpha = std::max(Tbase(0), limit);
          blocking = k;
        }
      }

      result.step += alpha * direction;
      eps_model += alpha * (H * direction);
      // An orbital that starts at its bound may only have been pinned.
      if(alpha > 0) result.found = true;
      if(blocking < 0) break;

      pinned[blocking] = true;
      // The last partner of a pinned orbital goes out of play with it.
      const Index lost = free_of_type[type_of(blocking)] == 2 ? 2 : 1;
      result.pins.push_back({blocking, direction(blocking) > 0, nf - lost});
    }
    return result;
  }

  template <class Tbase>
  bool symmetric_rank_one_update(Matrix<Tbase> & H, const Vector<Tbase> & step,
                                 const Vector<Tbase> & change) {
    const Vector<Tbase> residual = change - H * step;
    const Tbase denominator = residual.dot(step);
    const Tbase threshold = std::max(
        Tbase(1e-8), std::sqrt(std::numeric_limits<Tbase>::epsilon()));
    if(!(std::abs(denominator)
           > threshold * step.norm() * residual.norm()))
      return false;
    H += (residual * residual.transpose()) / denominator;
    return true;
  }

  } // namespace HelperRoutines
} // namespace OpenOrbitalOptimizer

#endif // OPENORBITALOPTIMIZER_OCCUPATION_NEWTON_HPP
```


