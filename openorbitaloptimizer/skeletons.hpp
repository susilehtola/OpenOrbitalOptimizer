/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#ifndef OPENORBITALOPTIMIZER_SKELETONS_HPP
#define OPENORBITALOPTIMIZER_SKELETONS_HPP

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

namespace OpenOrbitalOptimizer {
  namespace HelperRoutines {

  /// The Aufbau filling of one particle type, with the degenerate
  /// clusters the Fermi level lands in left open.
  ///
  /// How the particles of a cluster are shared among its orbitals is
  /// what the optimal-damping step searches over, so this records the
  /// cluster rather than a choice: ``vertex_skeletons`` lists every
  /// extremal way to fill it, ``proportional_skeleton`` spreads the
  /// particles evenly.
  template <class Tbase>
  struct AufbauFilling {
    struct Orbital {
      size_t block;     ///< position among this particle type's blocks
      Index index;      ///< position within the block
      Tbase capacity;   ///< largest occupation the orbital can take
    };
    struct Cluster {
      std::vector<Orbital> orbitals;
      Tbase particles = Tbase(0);       ///< to be shared by the orbitals
      Tbase total_capacity = Tbase(0);  ///< sum of the orbital capacities
    };
    /// Occupations of each block, zero on the orbitals of a cluster.
    /// Empty when the particle type has no particles to place.
    std::vector<Vector<Tbase>> closed;
    /// At most one cluster when the blocks share the particles; at most
    /// one per block when each block has its own particle count.
    std::vector<Cluster> clusters;
  };

  /// Enumerate the extremal vertices of a single degenerate cluster's
  /// filling polytope V = { n in R^N : 0 <= n_k <= c_k, sum_k n_k = m }
  /// via branch-and-bound DFS with O(K * N_group) compact-key
  /// deduplication (no 63-orbital bitmask ceiling, no O(K^2) full-block
  /// comparisons). Each vertex has a subset S fully filled (n_k = c_k)
  /// and at most one residual index carrying m - sum_{k in S} c_k.
  ///
  /// ``emit`` is called with the occupations of each vertex. Two
  /// occupations closer than ``tol`` count as equal.
  ///
  /// Their number grows combinatorially with the size of the cluster, so
  /// the walk gives up, returning false, once there turn out to be more
  /// than ``max_vertices`` of them. Zero means no limit.
  template <class Tbase, class Emit>
  bool enumerate_cluster_vertices(const std::vector<Tbase> & capacities,
                                  Tbase particles, Tbase total_capacity,
                                  Tbase tol, size_t max_vertices,
                                  Emit && emit) {
    const size_t N_group = capacities.size();
    const Tbase qstep = std::max(
        tol, Tbase(1e-12) * std::max(Tbase(1), total_capacity));

    struct VecLongHash {
      size_t operator()(const std::vector<long long> & v) const noexcept {
        size_t h = 1469598103934665603ULL;
        for(long long x : v)
          h ^= static_cast<size_t>(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
      }
    };
    std::unordered_set<std::vector<long long>, VecLongHash> seen_fills;
    std::vector<long long> qkey(N_group);
    bool complete = true;

    auto try_emit = [&](const std::vector<Tbase> & fills) {
      for(size_t k = 0; k < N_group; k++)
        qkey[k] = std::llround(static_cast<double>(fills[k] / qstep));
      if(!seen_fills.insert(qkey).second)
        return;
      if(max_vertices > 0 && seen_fills.size() > max_vertices) {
        complete = false;
        return;
      }
      emit(fills);
    };

    std::vector<Tbase> prefix_cap(N_group + 1, Tbase(0));
    for(size_t k = 0; k < N_group; k++)
      prefix_cap[k + 1] = prefix_cap[k] + capacities[k];

    std::vector<Tbase> fills(N_group, Tbase(0));
    std::vector<uint8_t> in_S(N_group, 0);

    auto dfs = [&](auto && self, size_t idx, Tbase filled,
                   Tbase max_excl_cap) -> void {
      if(!complete)
        return;
      if(idx == 0) {
        const Tbase residual = particles - filled;
        if(std::abs(residual) < tol) {
          try_emit(fills);
        } else if(residual >= tol) {
          // residual > 0: pick one orbital not in S to take it.
          // Within tol of c_k this is the same as flipping k into S,
          // which is visited by another branch, so skip it here. At
          // exactly tol the other branch does not count k as full.
          for(size_t k = 0; k < N_group; k++) {
            if(in_S[k]) continue;
            const Tbase cap_k = capacities[k];
            if(residual <= cap_k - tol) {
              fills[k] = residual;
              try_emit(fills);
              fills[k] = Tbase(0);
            }
          }
        }
        return;
      }
      // Lower-bound prune: remaining capacities plus the largest already-
      // excluded orbital cannot reach particles - tol.
      if(filled + prefix_cap[idx] + max_excl_cap < particles - tol)
        return;

      const size_t cur = idx - 1;
      const Tbase cap_cur = capacities[cur];

      // Branch 1: exclude cur
      self(self, cur, filled, std::max(max_excl_cap, cap_cur));

      // Branch 2: include cur (upper-bound prune if overfills)
      const Tbase next_filled = filled + cap_cur;
      if(next_filled <= particles + tol) {
        in_S[cur] = 1;
        fills[cur] = cap_cur;
        self(self, cur, next_filled, max_excl_cap);
        fills[cur] = Tbase(0);
        in_S[cur] = 0;
      }
    };
    dfs(dfs, N_group, Tbase(0), Tbase(0));
    return complete;
  }

  /// ``filling`` with the particles of each cluster spread over its
  /// orbitals in proportion to their capacities. This lies strictly
  /// inside the polytope, conserves the particle number, and coincides
  /// with the centroid of the vertices when the capacities are equal.
  template <class Tbase>
  std::vector<Vector<Tbase>> proportional_skeleton(
      const AufbauFilling<Tbase> & filling) {
    auto occupations = filling.closed;
    for(const auto & cluster : filling.clusters) {
      const Tbase fraction = cluster.particles / cluster.total_capacity;
      for(const auto & orbital : cluster.orbitals)
        occupations[orbital.block](orbital.index) = orbital.capacity * fraction;
    }
    return occupations;
  }

  /// Every way to fill the clusters of ``filling`` extremally: the
  /// product, over the clusters, of the vertices of each. A filling
  /// without clusters has one skeleton, and one without particles none.
  ///
  /// A cluster that would take the product beyond ``max_skeletons`` is
  /// not divided; its particles are spread evenly over its orbitals
  /// instead. Zero means no limit. ``evenly_filled`` receives the number
  /// of such clusters.
  template <class Tbase>
  std::vector<std::vector<Vector<Tbase>>> vertex_skeletons(
      const AufbauFilling<Tbase> & filling, Tbase tol,
      size_t max_skeletons, size_t & evenly_filled) {
    std::vector<std::vector<Vector<Tbase>>> skeletons;
    evenly_filled = 0;
    if(filling.closed.empty())
      return skeletons;
    skeletons.push_back(filling.closed);
    for(const auto & cluster : filling.clusters) {
      std::vector<Tbase> capacities;
      capacities.reserve(cluster.orbitals.size());
      for(const auto & orbital : cluster.orbitals)
        capacities.push_back(orbital.capacity);
      std::vector<std::vector<Tbase>> vertices;
      // The product so far is within the limit, so this is at least one
      const size_t max_vertices = max_skeletons / skeletons.size();
      if(!enumerate_cluster_vertices(
             capacities, cluster.particles, cluster.total_capacity, tol,
             max_vertices, [&](const std::vector<Tbase> & fills) {
               vertices.push_back(fills);
             })) {
        vertices.clear();
        evenly_filled++;
      }
      // A particle number within roundoff of ``tol`` from a full orbital
      // can fall between the partial and the full fillings. Spread the
      // particles evenly then too, rather than lose them.
      if(vertices.empty()) {
        const Tbase fraction = cluster.particles / cluster.total_capacity;
        for(Tbase & capacity : capacities)
          capacity *= fraction;
        vertices.push_back(capacities);
      }

      std::vector<std::vector<Vector<Tbase>>> extended;
      extended.reserve(skeletons.size() * vertices.size());
      for(const auto & skeleton : skeletons) {
        for(const auto & fills : vertices) {
          auto occupations = skeleton;
          for(size_t k = 0; k < fills.size(); k++) {
            const auto & orbital = cluster.orbitals[k];
            occupations[orbital.block](orbital.index) = fills[k];
          }
          extended.push_back(std::move(occupations));
        }
      }
      skeletons = std::move(extended);
    }
    return skeletons;
  }

  /// Mean of a non-empty set of skeletons.
  template <class Tbase>
  std::vector<Vector<Tbase>> mean_skeleton(
      const std::vector<std::vector<Vector<Tbase>>> & skeletons) {
    auto mean = skeletons[0];
    for(size_t s = 1; s < skeletons.size(); s++)
      for(size_t b = 0; b < mean.size(); b++)
        mean[b] += skeletons[s][b];
    for(size_t b = 0; b < mean.size(); b++)
      mean[b] /= Tbase(skeletons.size());
    return mean;
  }

  } // namespace HelperRoutines
} // namespace OpenOrbitalOptimizer

#endif // OPENORBITALOPTIMIZER_SKELETONS_HPP
