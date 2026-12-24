/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Unit tests for the skeleton occupations the optimal-damping step
// searches over: the extremal fillings of a degenerate cluster, their
// product over several clusters, and the single skeletons that stand in
// for the whole set.

#include <openorbitaloptimizer/skeletons.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

#include "test_common.hpp"

namespace {

using OpenOrbitalOptimizer::Index;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::HelperRoutines::AufbauFilling;
using OpenOrbitalOptimizer::HelperRoutines::enumerate_cluster_vertices;
using OpenOrbitalOptimizer::HelperRoutines::mean_skeleton;
using OpenOrbitalOptimizer::HelperRoutines::proportional_skeleton;
using OpenOrbitalOptimizer::HelperRoutines::vertex_skeletons;

/// Receives the number of clusters left undivided
size_t even_clusters = 0;

template <class T> using Fills = std::vector<std::vector<T>>;

template <class T>
bool same(const std::vector<T> & a, const std::vector<T> & b, T tol) {
  for (size_t k = 0; k < a.size(); ++k)
    if (std::abs(a[k] - b[k]) > tol) return false;
  return true;
}

template <class T>
Fills<T> enumerate(const std::vector<T> & capacities, T particles, T tol) {
  T total = T(0);
  for (T c : capacities) total += c;
  Fills<T> vertices;
  enumerate_cluster_vertices(
      capacities, particles, total, tol, /*max_vertices=*/0,
      [&](const std::vector<T> & fills) { vertices.push_back(fills); });
  return vertices;
}

/// The vertices from their definition, by going through every subset of
/// full orbitals and every orbital that could take the remainder.
template <class T>
Fills<T> brute_force(const std::vector<T> & capacities, T particles, T tol) {
  const size_t n = capacities.size();
  Fills<T> vertices;
  for (size_t mask = 0; mask < (size_t(1) << n); ++mask) {
    std::vector<T> fills(n, T(0));
    T left = particles;
    for (size_t k = 0; k < n; ++k)
      if (mask & (size_t(1) << k)) {
        fills[k] = capacities[k];
        left -= capacities[k];
      }
    if (left < -tol) continue;
    for (size_t k = 0; k < n; ++k) {
      if (mask & (size_t(1) << k)) continue;
      auto trial = fills;
      if (left > tol) {
        if (left > capacities[k] + tol) continue;
        trial[k] = left;
      }
      const bool seen =
          std::any_of(vertices.begin(), vertices.end(),
                      [&](const auto & v) { return same(v, trial, 2 * tol); });
      if (!seen) vertices.push_back(trial);
    }
  }
  return vertices;
}

template <class T>
void check_vertices(const char * what, const std::vector<T> & capacities,
                    T particles, size_t expected) {
  const T tol = T(1e-4);
  const auto vertices = enumerate(capacities, particles, tol);
  const auto reference = brute_force(capacities, particles, tol);
  std::printf("  %s: %zu vertices, brute force %zu, expected %zu\n", what,
              vertices.size(), reference.size(), expected);
  REQUIRE(vertices.size() == expected);
  REQUIRE(reference.size() == expected);
  for (const auto & v : vertices) {
    T sum = T(0);
    for (size_t k = 0; k < v.size(); ++k) {
      REQUIRE(v[k] >= T(0) && v[k] <= capacities[k]);
      sum += v[k];
    }
    REQUIRE(std::abs(sum - particles) <= tol);
    REQUIRE(std::count_if(reference.begin(), reference.end(),
                          [&](const auto & r) { return same(v, r, 2 * tol); }) == 1);
  }
}

template <class T>
void check_all_vertices(const char * label) {
  std::printf("Cluster vertices, %s\n", label);
  check_vertices<T>("two of five unit orbitals", {1, 1, 1, 1, 1}, T(2), 10);
  check_vertices<T>("a fractional remainder", {1, 1, 1, 1, 1}, T(2.5), 30);
  check_vertices<T>("less than one orbital holds", {2, 2, 2}, T(0.5), 3);
  check_vertices<T>("one hole", {2, 2, 2, 2}, T(6), 4);
  check_vertices<T>("unequal capacities", {2, 1, 1}, T(2), 4);
  check_vertices<T>("s, p and d shells", {2, 6, 10}, T(8), 4);
}

/// More orbitals than a 64-bit mask holds, with few enough particles
/// that the pruned search stays small.
void check_large_cluster() {
  const std::vector<double> capacities(80, 1.0);
  const auto vertices = enumerate(capacities, 2.0, 1e-6);
  std::printf("  two of eighty: %zu vertices\n", vertices.size());
  REQUIRE(vertices.size() == 80 * 79 / 2);
}

/// Two blocks of five orbitals. The first orbital of each is full and
/// the next three form a cluster of its own.
AufbauFilling<double> two_cluster_filling() {
  AufbauFilling<double> filling;
  for (size_t b = 0; b < 2; ++b) {
    Vector<double> closed = Vector<double>::Zero(5);
    closed(0) = 2.0;
    filling.closed.push_back(closed);
    AufbauFilling<double>::Cluster cluster;
    cluster.particles = b == 0 ? 2.0 : 3.0;
    cluster.total_capacity = 6.0;
    for (Index i = 1; i < 4; ++i) cluster.orbitals.push_back({b, i, 2.0});
    filling.clusters.push_back(cluster);
  }
  return filling;
}

void check_product() {
  std::printf("Product over clusters\n");
  const auto filling = two_cluster_filling();
  const auto skeletons = vertex_skeletons(filling, 1e-6, 0, even_clusters);
  // 3 ways to place a pair, times 3 * 2 ways to place a pair and a single
  REQUIRE(skeletons.size() == 18);
  for (const auto & s : skeletons) {
    REQUIRE(s.size() == 2);
    REQUIRE(std::abs(s[0].sum() - 4.0) < 1e-12);
    REQUIRE(std::abs(s[1].sum() - 5.0) < 1e-12);
    for (const auto & block : s) {
      REQUIRE(block(0) == 2.0);
      REQUIRE(block(4) == 0.0);
    }
  }
  for (size_t i = 0; i < skeletons.size(); ++i)
    for (size_t j = i + 1; j < skeletons.size(); ++j)
      REQUIRE(skeletons[i][0] != skeletons[j][0]
              || skeletons[i][1] != skeletons[j][1]);

  // With equal capacities the even filling is the mean of the vertices.
  const auto even = proportional_skeleton(filling);
  const auto mean = mean_skeleton(skeletons);
  for (size_t b = 0; b < 2; ++b)
    REQUIRE((even[b] - mean[b]).cwiseAbs().maxCoeff() < 1e-12);
}

/// A cluster with more fillings than allowed is occupied evenly, without
/// listing them first: thirty orbitals sharing ten particles have thirty
/// million.
void check_limit() {
  std::printf("Limit on the number of fillings\n");
  AufbauFilling<double> wide;
  wide.closed = {Vector<double>::Zero(30)};
  AufbauFilling<double>::Cluster cluster;
  for (Index i = 0; i < 30; ++i) cluster.orbitals.push_back({0, i, 1.0});
  cluster.particles = 10.0;
  cluster.total_capacity = 30.0;
  wide.clusters = {cluster};
  const auto even = vertex_skeletons(wide, 1e-6, 35, even_clusters);
  REQUIRE(even_clusters == 1);
  REQUIRE(even.size() == 1);
  REQUIRE((even[0][0].array() - 1.0 / 3.0).abs().maxCoeff() < 1e-12);

  // The 3 and 6 fillings of the two clusters multiply to 18
  const auto filling = two_cluster_filling();
  REQUIRE(vertex_skeletons(filling, 1e-6, 18, even_clusters).size() == 18);
  REQUIRE(even_clusters == 0);
  const auto first = vertex_skeletons(filling, 1e-6, 17, even_clusters);
  REQUIRE(even_clusters == 1);
  REQUIRE(first.size() == 3);
  for (const auto & s : first) {
    REQUIRE(std::abs(s[1](1) - 1.0) < 1e-12);
    REQUIRE(std::abs(s[1].sum() - 5.0) < 1e-12);
  }
  REQUIRE(vertex_skeletons(filling, 1e-6, 1, even_clusters).size() == 1);
  REQUIRE(even_clusters == 2);
}

void check_unequal_proportional() {
  std::printf("Even filling of unequal capacities\n");
  AufbauFilling<double> filling;
  filling.closed = {Vector<double>::Zero(1), Vector<double>::Zero(1)};
  AufbauFilling<double>::Cluster cluster;
  cluster.orbitals = {{0, 0, 2.0}, {1, 0, 6.0}};
  cluster.particles = 4.0;
  cluster.total_capacity = 8.0;
  filling.clusters = {cluster};
  const auto even = proportional_skeleton(filling);
  REQUIRE(std::abs(even[0](0) - 1.0) < 1e-12);
  REQUIRE(std::abs(even[1](0) - 3.0) < 1e-12);
}

void check_no_cluster() {
  std::printf("Fillings without a cluster or without particles\n");
  AufbauFilling<double> filling;
  REQUIRE(vertex_skeletons(filling, 1e-6, 0, even_clusters).empty());
  filling.closed = {Vector<double>::Constant(2, 1.0)};
  const auto skeletons = vertex_skeletons(filling, 1e-6, 0, even_clusters);
  REQUIRE(skeletons.size() == 1);
  REQUIRE(skeletons[0][0] == filling.closed[0]);
  REQUIRE(proportional_skeleton(filling)[0] == filling.closed[0]);
}

/// Particle numbers about ``tol`` short of a full orbital, where partial
/// and full fillings meet. No vertex and no particles may be lost.
void check_tolerance_boundary() {
  std::printf("Particle number on the tolerance boundary\n");
  const double tol = 0.25;
  AufbauFilling<double> filling;
  filling.closed = {Vector<double>::Zero(2)};
  AufbauFilling<double>::Cluster cluster;
  cluster.orbitals = {{0, 0, 1.0}, {0, 1, 1.0}};
  cluster.particles = 0.75;
  cluster.total_capacity = 2.0;
  filling.clusters = {cluster};
  const auto skeletons = vertex_skeletons(filling, tol, 0, even_clusters);
  REQUIRE(skeletons.size() == 2);
  for (const auto & s : skeletons)
    REQUIRE(std::abs(s[0].sum() - 0.75) < 1e-12);

  // Unequal capacities: only some of the orbitals are at the boundary.
  const auto unequal = enumerate<double>({1.0, 2.0, 2.0}, 1.75, tol);
  REQUIRE(unequal.size() == 4);
  for (const auto & fills : unequal)
    REQUIRE(std::abs(std::accumulate(fills.begin(), fills.end(), 0.0) - 1.75)
            < 1e-12);

  // Roundoff can still put a filling on neither side of the boundary.
  // The particles are then spread evenly.
  const std::vector<double> capacities(3, 0.1);
  REQUIRE(enumerate<double>(capacities, 0.29900000000000004, 0.001).empty());
  filling.closed = {Vector<double>::Zero(3)};
  cluster.orbitals.clear();
  for (size_t k = 0; k < 3; ++k)
    cluster.orbitals.push_back({0, OpenOrbitalOptimizer::Index(k), 0.1});
  cluster.particles = 0.29900000000000004;
  cluster.total_capacity = 3 * 0.1;
  filling.clusters = {cluster};
  const auto even = vertex_skeletons(filling, 0.001, 0, even_clusters);
  REQUIRE(even.size() == 1);
  if (!even.empty())
    REQUIRE(std::abs(even[0][0].sum() - 0.29900000000000004) < 1e-12);
}

}  // namespace

int main() {
  check_all_vertices<double>("double");
  check_all_vertices<float>("float");
  check_large_cluster();
  check_product();
  check_limit();
  check_unequal_proportional();
  check_no_cluster();
  check_tolerance_boundary();

  if (ooo_test::failures) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All checks passed\n");
  return 0;
}
