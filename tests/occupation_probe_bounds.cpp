/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Holds the solver to two contracts it can only break through the
// caller: that every occupation vector it hands the Fock builder is a
// physical one, and that the Fock-evaluation count it reports is not
// larger than the number of builds it actually asked for.
//
// Both are checked from inside the Fock builder, because that is the
// only place they are observable. The occupations the solver *reports*
// are already covered by degenerate_occupations.cpp; what the solver
// passes a builder mid-search is not the same thing, and a search that
// steps outside the simplex on the way to a converged answer still
// hands a density functional a negative density and gets a NaN back.
//
// The model is the triangle polytope of degenerate_occupations.cpp --
// three near-degenerate orbitals sharing two particles -- because the
// occupation Hessian is probed pairwise, so the off-diagonal probes
// only exist once the polytope has at least two parameters.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockMatrix;

#include "test_common.hpp"

namespace {


/// What the Fock builder saw, accumulated across a whole run.
struct BuilderWitness {
  int calls = 0;
  int out_of_range = 0;      // an occupation outside [0, max_occ]
  int particle_mismatch = 0; // deviation beyond the probe displacement
  double worst_low = 0.0;    // most negative occupation seen
  double worst_high = 0.0;   // largest excess over max_occ seen
  double worst_particle = 0.0; // largest |sum n - n_particles| seen
  double highest_seen = 0.0;   // largest occupation seen, in range or not
  // Largest particle-number deviation the solver is allowed to hand
  // over, filled in from the solver's own catalog once it exists.
  double probe_bound = 0.0;
  // Every density asked for, and how many had been asked for before
  std::vector<DensityMatrix<double, double>> requests;
  int repeats = 0;
  // Amplitude of an error in the energy that looks random but is the
  // same whenever the density is
  double noise = 0.0;
};

// Three near-degenerate orbitals above one bound level, sharing
// n_particles, with an on-site repulsion that couples the occupations
// to the orbitals. Lifted from degenerate_occupations.cpp so the two
// tests exercise the same polytope.
Matrix<double> make_core_hamiltonian(int n_orbital) {
  Matrix<double> h = Matrix<double>::Zero(n_orbital, n_orbital);
  for (int p = 0; p < n_orbital; ++p)
    for (int q = 0; q < n_orbital; ++q)
      if (p != q) h(p, q) = -1.0;
  for (int p = 1; p < n_orbital; ++p)
    h(p, p) = 1e-3 * p;
  return h;
}

/// The model's Fock builder, carrying the contract check. Built apart
/// from the solver so that the batched-builder test can serve a batch
/// by calling it once per density, rather than standing a second copy
/// of the physics next to it.
FockBuilder<double, double>
make_fock_builder(int n_orbital, const Matrix<double> & h, double u,
                  double max_occ, double n_particles,
                  BuilderWitness & witness) {
  return
    [n_orbital, h, u, max_occ, n_particles, &witness]
    (const DensityMatrix<double, double> & dm) {
      const auto & C = dm.first[0];
      const auto & n = dm.second[0];

      // The contract check. A tolerance of 1e-10 is far below any
      // occupation the search legitimately produces and far above
      // roundoff on a sum of a handful of terms.
      const double tol = 1e-10;
      ++witness.calls;
      for (const auto & seen : witness.requests)
        if (seen.first[0] == C && seen.second[0] == n) {
          ++witness.repeats;
          break;
        }
      witness.requests.push_back(dm);
      double total = 0.0;
      for (int k = 0; k < n.size(); ++k) {
        total += n(k);
        witness.highest_seen = std::max(witness.highest_seen, n(k));
        if (n(k) < -tol || n(k) > max_occ + tol) {
          ++witness.out_of_range;
          witness.worst_low = std::min(witness.worst_low, n(k));
          witness.worst_high =
            std::max(witness.worst_high, n(k) - max_occ);
        }
      }
      // Particle number is bounded rather than fixed. The KKT
      // refinement probes d(epsilon)/dn by displacing one occupation by
      // kkt_occupation_probe and reading the orbital energy back, and
      // that displacement is deliberately uncompensated -- a
      // compensating move on another orbital would put that orbital's
      // own response into the derivative being measured. So a vector
      // off by up to the probe is intended; anything larger is a step
      // that lost particles rather than a derivative being taken.
      witness.worst_particle =
        std::max(witness.worst_particle, std::abs(total - n_particles));
      if (std::abs(total - n_particles) > witness.probe_bound)
        ++witness.particle_mismatch;

      Matrix<double> D = Matrix<double>::Zero(n_orbital, n_orbital);
      for (int k = 0; k < n_orbital; ++k)
        D += n(k) * C.col(k) * C.col(k).transpose();

      double energy = (h * D).trace();
      Matrix<double> F = h;
      for (int p = 0; p < n_orbital; ++p) {
        energy += 0.5 * u * D(p, p) * D(p, p);
        F(p, p) += u * D(p, p);
      }
      if (witness.noise > 0.0)
        energy += witness.noise * std::sin(1e12 * D.row(0).sum());
      return FockBuilderReturn<double, double>{energy, {F}};
    };
}

SCFSolver<double, double> make_solver(int n_orbital, double n_particles,
                                      double u, double max_occ,
                                      BuilderWitness & witness) {
  IndexVector blocks_per_particle(1);
  blocks_per_particle(0) = 1;
  Vector<double> maxocc(1);
  maxocc(0) = max_occ;
  Vector<double> nparticles(1);
  nparticles(0) = n_particles;

  FockBuilder<double, double> fb =
    make_fock_builder(n_orbital, make_core_hamiltonian(n_orbital), u,
                      max_occ, n_particles, witness);
  return SCFSolver<double, double>(blocks_per_particle, maxocc, nparticles,
                                   fb, {"level"});
}

void check_run(int n_orbital, const std::string & methods, int refinements) {
  BuilderWitness witness;
  auto s = make_solver(n_orbital, /*n_particles=*/2.0, /*u=*/0.3,
                       /*max_occ=*/1.0, witness);
  // Read the permitted displacement off the solver rather than
  // hard-coding it, so retuning the setting cannot silently loosen or
  // break this check. The margin covers roundoff on the sum.
  witness.probe_bound = s.get_real("kkt_occupation_probe") + 1e-10;
  FockMatrix<double> guess(1);
  guess[0] = Matrix<double>::Zero(n_orbital, n_orbital);
  for (int p = 0; p < n_orbital; ++p)
    for (int q = 0; q < n_orbital; ++q)
      if (p != q) guess[0](p, q) = -1.0;
  s.set(std::string("verbosity"), 0);
  s.set(std::string("methods"), methods);
  s.set(std::string("maximum_iterations"), 200);
  // The occupation Hessian is built only when the refinement walk has
  // steps to take, so the pairwise probes exist only for a nonzero
  // count. Left at the default this test would say nothing about them.
  s.set(std::string("relaxed_occupation_refinements"), refinements);
  s.initialize_with_fock(guess);
  s.run();

  REQUIRE(s.converged());
  REQUIRE(s.particle_number_error() <= 1e-10);

  // Every occupation vector the builder was handed has to be a
  // physical one. The pairwise Hessian probe is the demanding case:
  // evaluating two unit vertices at once spends a weight of two on one
  // particle type's axes and enters the remaining skeleton with
  // 1 - 2 = -1, so the probe has to stay on the face midpoint.
  REQUIRE(witness.out_of_range == 0);
  REQUIRE(witness.particle_mismatch == 0);

  // The reported Fock count has to be the builds actually made. Each
  // build moves the counter up by one and nothing in these runs resets
  // it, so a larger value means a count nobody paid for and a smaller
  // one means builds charged to nobody.
  const int reported = s.get_int("number_of_fock_evaluations");
  REQUIRE(reported == witness.calls);

  std::printf("  %-14s n_orbital=%d "
              "refinements=%d: %d builds, reported %d, "
              "out of range %d (low %.3e, high %.3e), "
              "worst particle dev %.3e, repeats %d\n",
              methods.c_str(), n_orbital, refinements,
              witness.calls, reported,
              witness.out_of_range, witness.worst_low, witness.worst_high,
              witness.worst_particle, witness.repeats);
}

/// Without a repulsion the energy is linear in the density, so the trials
/// of the optimal-damping step sit on vertices of its polytope. The
/// vertices are built first, and trying one must not build it again.
///
/// Only the trial loop is watched, between its opening message and the
/// outcome of the trial: the checks made on convergence do go back to
/// densities already built, and whether a run gets that far depends on
/// the orbitals it starts from.
void check_vertices_are_built_once() {
  int trials = 0, repeats = 0;
  for (int n_orbital : {3, 4, 5})
    for (int start = 1; start <= 5; ++start) {
      BuilderWitness witness;
      auto s = make_solver(n_orbital, /*n_particles=*/2.0, /*u=*/0.0,
                           /*max_occ=*/1.0, witness);
      witness.probe_bound = 1e-10;
      s.set(std::string("verbosity"), 10);
      s.set(std::string("methods"), std::string("ODA"));
      int repeats_before = 0;
      s.logger([&](int, const std::string & msg) {
        if (msg.find("Trial loop:") != std::string::npos)
          repeats_before = witness.repeats;
        else if (msg.find(" at scale ") != std::string::npos) {
          ++trials;
          repeats += witness.repeats - repeats_before;
          repeats_before = witness.repeats;
        }
      });
      Matrix<double> guess(n_orbital, n_orbital);
      for (int p = 0; p < n_orbital; ++p)
        for (int q = 0; q < n_orbital; ++q)
          guess(p, q) = std::cos(start * (p + 1.0) * (q + 1.0));
      s.initialize_with_fock({guess});
      s.run();
      REQUIRE(s.get_int("number_of_fock_evaluations") == witness.calls);
    }
  std::printf("  linear model: %d optimal-damping trials, %d repeated a "
              "build\n", trials, repeats);
  REQUIRE(trials > 0);
  REQUIRE(repeats == 0);
}

/// With no refinement steps to take, the relaxed occupation search needs
/// the orbitals relaxed at its starting point and nowhere else. A corner
/// of the polytope fills every orbital completely or not at all, so a
/// build at such a filling after the starting point has been relaxed is
/// one spent on a corner.
void check_search_relaxes_only_its_start() {
  for (int n_orbital : {3, 4, 5}) {
    BuilderWitness witness;
    auto s = make_solver(n_orbital, /*n_particles=*/2.0, /*u=*/0.3,
                         /*max_occ=*/1.0, witness);
    s.set(std::string("verbosity"), 5);
    s.set(std::string("methods"), std::string("ODA + ARH"));
    int searches = 0;
    size_t first_build = 0;
    s.logger([&](int, const std::string & msg) {
      if (msg.find("Relaxed polytope: starting from") != std::string::npos) {
        ++searches;
        first_build = witness.requests.size();
      }
    });
    FockMatrix<double> guess(1, Matrix<double>::Constant(n_orbital, n_orbital,
                                                         -1.0));
    guess[0].diagonal().setZero();
    s.initialize_with_fock(guess);
    s.run();

    int corner_builds = 0;
    for (size_t i = first_build; i < witness.requests.size(); ++i) {
      const auto & n = witness.requests[i].second[0];
      if ((n.array() - n.array().round()).abs().maxCoeff() < 1e-10)
        ++corner_builds;
    }
    std::printf("  relaxed search, n_orbital=%d: %d searches, %d builds at "
                "a corner\n", n_orbital, searches, corner_builds);
    REQUIRE(s.converged());
    // The builds are counted from the last search on, so there may be
    // only one.
    REQUIRE(searches == 1);
    REQUIRE(corner_builds == 0);
  }
}

/// When the cleanup leaves the gradient above the threshold it relaxes
/// the orbitals again, in up to four passes. At the roundoff floor a pass
/// accepts no step and changes nothing, and has to be the last. It can
/// itself repeat the failed step that ended the pass before it, so no
/// build may be asked for more than twice. Noise in the energy, larger
/// than what the solver takes for equal energies, makes runs get there.
void check_recovery_passes_do_not_repeat() {
  int entered = 0, builds = 0, repeats = 0;
  for (int n_orbital : {3, 4, 5, 6})
  for (double u : {0.1, 1.0})
  for (int start = 1; start <= 6; ++start) {
    BuilderWitness witness;
    auto s = make_solver(n_orbital, /*n_particles=*/2.0, u,
                         /*max_occ=*/1.0, witness);
    s.set(std::string("verbosity"), 5);
    s.set(std::string("methods"), std::string("ODA + LBFGS"));
    s.set(std::string("convergence_threshold"), 1e-9);
    witness.noise = 3e-10;
    size_t first = 0;
    s.logger([&](int, const std::string & msg) {
      if (msg.find("occupations leave the gradient") != std::string::npos) {
        ++entered;
        first = witness.requests.size();
      } else if (msg.find("cleanup: gradient now") != std::string::npos) {
        const auto & seen = witness.requests;
        builds += (int) (seen.size() - first);
        for (size_t i = first; i < seen.size(); ++i) {
          int before = 0;
          for (size_t j = first; j < i; ++j)
            if (seen[i].first[0] == seen[j].first[0]
                && seen[i].second[0] == seen[j].second[0])
              ++before;
          if (before > 1) ++repeats;
        }
      }
    });
    Matrix<double> guess(n_orbital, n_orbital);
    for (int p = 0; p < n_orbital; ++p)
      for (int q = 0; q < n_orbital; ++q)
        guess(p, q) = std::cos(start * (p + 1.0) * (q + 1.0));
    s.initialize_with_fock({guess});
    s.run();
  }
  std::printf("  gradient recovery: entered %d times, %d builds, %d "
              "asked for more than twice\n", entered, builds, repeats);
  REQUIRE(entered > 0);
  REQUIRE(repeats == 0);
}

/// The cleanup relaxes the orbitals on energy differences that may be only
/// roundoff, which can cost a converged run its gradient. It may do so to
/// put the occupations right, or for a real gain in energy, but not when
/// it has neither to offer. Noise in the energy, larger than what the
/// solver takes for equal energies, makes this happen in some runs.
void check_cleanup_keeps_the_gradient() {
  int undone = 0, lost = 0;
  const double threshold = 1e-9;
  for (int n_orbital : {3, 4, 5, 6})
  for (double u : {0.1, 1.0})
  for (int start = 1; start <= 24; ++start) {
    BuilderWitness witness;
    auto s = make_solver(n_orbital, /*n_particles=*/2.0, u,
                         /*max_occ=*/1.0, witness);
    s.set(std::string("verbosity"), 5);
    s.set(std::string("methods"), std::string("ODA + LBFGS"));
    s.set(std::string("convergence_threshold"), threshold);
    witness.noise = 0.3 * threshold;
    bool right = false;
    double energy = 0.0;
    s.logger([&](int, const std::string & msg) {
      if (msg.find("Aufbau cleanup: choosing") != std::string::npos) {
        right = s.converged() && s.occupations_converged()
          && s.fermi_level_error() <= threshold;
        energy = s.get_energy();
      } else if (msg.find("cleanup undone") != std::string::npos) {
        ++undone;
      }
    });
    Matrix<double> guess(n_orbital, n_orbital);
    for (int p = 0; p < n_orbital; ++p)
      for (int q = 0; q < n_orbital; ++q)
        guess(p, q) = std::cos(start * (p + 1.0) * (q + 1.0));
    s.initialize_with_fock({guess});
    s.run();
    if (right && !s.converged() && s.get_energy() > energy - threshold / 10)
      ++lost;
  }
  std::printf("  cleanup of a converged run: undone %d times, gradient lost "
              "%d times\n", undone, lost);
  REQUIRE(undone > 0);
  REQUIRE(lost == 0);
}

/// The damping step has to find how the particles of a degenerate
/// cluster are divided, not stop at the even division it may try first.
/// Five orbitals leave a cluster small enough to go straight to its
/// vertices, six leave one that tries the even division. The energy is
/// convex in the density, so every run has the same minimum.
void check_damping_divides_the_cluster() {
  for (int n_orbital : {5, 6}) {
    for (const char * methods : {"ODA + LBFGS", "ODA + CG"})
      for (int start : {1, 2, 3}) {
        double energy[2];
        for (int reference : {0, 1}) {
          BuilderWitness witness;
          auto s = make_solver(n_orbital, /*n_particles=*/2.0, /*u=*/0.1,
                               /*max_occ=*/1.0, witness);
          s.set(std::string("verbosity"), 0);
          s.set(std::string("methods"),
                std::string(reference ? "ODA + ARH" : methods));
          Matrix<double> guess(n_orbital, n_orbital);
          for (int p = 0; p < n_orbital; ++p)
            for (int q = 0; q < n_orbital; ++q)
              guess(p, q) = std::cos(start * (p + 1.0) * (q + 1.0));
          s.initialize_with_fock({guess});
          s.run();
          REQUIRE(s.converged());
          energy[reference] = s.get_energy();
        }
        std::printf("  cluster division, %s n_orbital=%d start=%d: "
                    "dE = %.3e\n", methods, n_orbital, start,
                    energy[0] - energy[1]);
        REQUIRE(std::abs(energy[0] - energy[1]) < 1e-7);
      }
  }
}

/// The even division counts only if the damping step moves towards it.
/// Here a second particle type without a degenerate cluster relaxes
/// slowly enough to lower the energy step after step on its own, and the
/// cluster next to it has to be divided all the same.
void check_damping_divides_the_cluster_beside_another_type() {
  const int n_chain = 12, n_cluster = 6;
  Matrix<double> chain = Matrix<double>::Zero(n_chain, n_chain);
  for (int p = 0; p < n_chain; ++p) {
    chain(p, p) = 0.05 * p;
    if (p > 0) chain(p, p - 1) = chain(p - 1, p) = -0.03;
  }
  const int start = 4;
  auto make_guess = [](int n_orbital) {
    Matrix<double> guess(n_orbital, n_orbital);
    for (int p = 0; p < n_orbital; ++p)
      for (int q = 0; q < n_orbital; ++q)
        guess(p, q) = std::cos(start * (p + 1.0) * (q + 1.0));
    return guess;
  };

  double reference = 0.0;
  for (const char * methods : {"ODA + ARH", "ODA + LBFGS", "ODA + CG"}) {
    BuilderWitness chain_witness, cluster_witness;
    auto chain_builder =
      make_fock_builder(n_chain, chain, /*u=*/0.4, /*max_occ=*/1.0,
                        /*n_particles=*/1.0, chain_witness);
    auto cluster_builder =
      make_fock_builder(n_cluster, make_core_hamiltonian(n_cluster),
                        /*u=*/0.1, /*max_occ=*/1.0, /*n_particles=*/2.0,
                        cluster_witness);
    // The two types do not interact, so the energy is the sum
    FockBuilder<double, double> builder =
      [&](const DensityMatrix<double, double> & dm) {
        auto a = chain_builder({{dm.first[0]}, {dm.second[0]}});
        auto b = cluster_builder({{dm.first[1]}, {dm.second[1]}});
        return FockBuilderReturn<double, double>{
            a.first + b.first, {a.second[0], b.second[0]}};
      };

    IndexVector blocks_per_particle = IndexVector::Ones(2);
    Vector<double> maxocc = Vector<double>::Ones(2);
    Vector<double> nparticles(2);
    nparticles << 1.0, 2.0;
    SCFSolver<double, double> s(blocks_per_particle, maxocc, nparticles,
                                builder, {"chain", "cluster"});
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string(methods));
    s.initialize_with_fock({make_guess(n_chain), make_guess(n_cluster)});
    s.run();
    if (std::string(methods) == "ODA + ARH")
      reference = s.get_energy();
    std::printf("  cluster beside another type, %s: %d builds, "
                "dE = %.3e\n", methods, cluster_witness.calls,
                s.get_energy() - reference);
    REQUIRE(s.converged());
    REQUIRE(std::abs(s.get_energy() - reference) < 1e-7);
  }
}

}  // namespace

// The same contract from the other side: the solver refuses an
// occupation that is not a particle count, rather than passing it on.
//
// The check above watches what the solver hands a builder during its own
// searches. This one hands the solver a bad occupation directly, which
// is what a defect anywhere upstream of add_entry amounts to. Reporting
// it here names the occupation; letting it through names whatever the
// builder makes of it instead -- a DFT functional handed a negative
// density returns NaN, which arrives back as a NaN energy blamed on the
// builder, and a model without a functional stays finite and admits the
// occupation into the history unremarked.
// The curvature probe against the upper bound.
//
// kkt_occupation_refinement_ admits to its active set any orbital whose
// energy puts it on the wrong side of the chemical potential, including
// one pinned at full occupancy -- moving exactly those is what the
// refinement is for. Displacing such an orbital by +kkt_occupation_probe
// asks the Fock builder to put more particles in an orbital than it can
// hold, which a density functional answers with a NaN. The displacement
// has to be taken away from the bound instead.
void check_probe_near_full_occupancy() {
  const double max_occ = 1.0;
  IndexVector blocks_per_particle_type(1);
  blocks_per_particle_type << 3;
  Vector<double> maximum_occupation = Vector<double>::Constant(3, max_occ);
  Vector<double> number_of_particles(1);
  number_of_particles << 2.0;

  // One level just below the bound, two sharing the rest, with an on-site
  // repulsion so the orbital energies respond to the occupations and the
  // refinement has a curvature to find.
  const double level[3] = {-0.008735, 0.0, 0.0005};
  const double u = 0.01, v = 0.005;
  BuilderWitness witness;
  FockBuilder<double, double> fock_builder =
      [&](const DensityMatrix<double, double> & dm) {
        const double tol = 1e-10;
        ++witness.calls;
        double energy = 0.0, total = 0.0;
        FockMatrix<double> F(3);
        for (int b = 0; b < 3; ++b) {
          const double n = dm.second[b](0);
          total += n;
          witness.highest_seen = std::max(witness.highest_seen, n);
          if (n < -tol || n > max_occ + tol) {
            ++witness.out_of_range;
            witness.worst_low = std::min(witness.worst_low, n);
            witness.worst_high = std::max(witness.worst_high, n - max_occ);
          }
          energy += level[b] * n + 0.5 * u * n * n + (v / 3.0) * n * n * n;
          F[b] = Matrix<double>::Constant(1, 1,
                                          level[b] + u * n + v * n * n);
        }
        witness.worst_particle =
            std::max(witness.worst_particle, std::abs(total - 2.0));
        return FockBuilderReturn<double, double>{energy, F};
      };

  SCFSolver<double, double> solver(blocks_per_particle_type,
                                   maximum_occupation, number_of_particles,
                                   fock_builder, {"a0", "a1", "a2"});
  solver.set(std::string("verbosity"), 0);
  const double probe = solver.get_real("kkt_occupation_probe");
  witness.probe_bound = probe + 1e-10;

  OpenOrbitalOptimizer::Orbitals<double> C(3, Matrix<double>::Identity(1, 1));
  OpenOrbitalOptimizer::OrbitalOccupations<double> occ(3);
  // Inside one probe displacement of the bound, which is what puts the
  // forward difference over it.
  occ[0] = Vector<double>::Constant(1, max_occ - 0.5 * probe);
  occ[1] = Vector<double>::Constant(1, 0.5 + 0.5 * probe);
  occ[2] = Vector<double>::Constant(1, 0.5);
  solver.initialize_with_orbitals(C, occ);

  bool threw = false;
  try {
    solver.run();
  } catch (const std::logic_error & e) {
    threw = true;
    std::printf("  run() threw: %s\n", e.what());
  }
  std::printf("  near-full probe: threw = %d, builder calls = %d,"
              " highest occupation seen = %.17g, excess = %.3e\n",
              (int) threw, witness.calls, witness.highest_seen,
              witness.worst_high);
  REQUIRE(!threw);
  REQUIRE(witness.out_of_range == 0);
  // The premise: without an orbital this close to the bound the forward
  // difference never crosses it and the check says nothing at all.
  REQUIRE(witness.highest_seen > max_occ - probe);
  REQUIRE(witness.calls > 0);
}

void check_add_entry_rejects_unphysical_occupations() {
  IndexVector blocks_per_particle_type(1);
  blocks_per_particle_type << 1;
  Vector<double> maximum_occupation(1);
  maximum_occupation << 2.0;
  Vector<double> number_of_particles(1);
  number_of_particles << 2.0;

  int builds = 0;
  Matrix<double> h(2, 2);
  h << -1.0, 0.0, 0.0, 1.0;
  FockBuilder<double, double> fock_builder =
      [&](const DensityMatrix<double, double> & dm) {
        ++builds;
        Matrix<double> D = Matrix<double>::Zero(2, 2);
        for (int k = 0; k < 2; ++k)
          D += dm.second[0](k) * dm.first[0].col(k) * dm.first[0].col(k).transpose();
        return FockBuilderReturn<double, double>{(h * D).trace(), {h}};
      };

  SCFSolver<double, double> solver(blocks_per_particle_type, maximum_occupation,
                                   number_of_particles, fock_builder, {"s"});
  solver.set(std::string("verbosity"), 0);

  OpenOrbitalOptimizer::Orbitals<double> C(1);
  C[0] = Matrix<double>::Identity(2, 2);
  OpenOrbitalOptimizer::OrbitalOccupations<double> occ(1);
  occ[0] = Vector<double>(2);

  // A physical filling goes through, and does reach the builder.
  occ[0] << 2.0, 0.0;
  const int builds_before = builds;
  solver.add_entry(std::make_pair(C, occ));
  REQUIRE(builds == builds_before + 1);

  // Below zero and above capacity are both refused, and refused before
  // the builder is invoked -- the point of checking is to report the
  // occupation rather than its consequences. A NaN is refused for the
  // same reason and is the case a range test has to be written for
  // deliberately: it compares false against both bounds, so asking
  // whether it is outside them answers no.
  for (double bad : {-0.25, 2.5, std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity()}) {
    occ[0] << bad, 0.0;
    const int builds_at_entry = builds;
    bool threw = false;
    try {
      solver.add_entry(std::make_pair(C, occ));
    } catch (const std::logic_error &) {
      threw = true;
    }
    std::printf("  add_entry(occupation = %+.2f of max 2.00): threw = %d, "
                "builder called = %d\n",
                bad, (int) threw, (int) (builds != builds_at_entry));
    REQUIRE(threw);
    REQUIRE(builds == builds_at_entry);
  }

  // Round-off at the bounds is not a defect: occupations are summed over
  // convex combinations whose weights need not total exactly one, so an
  // exactly full orbital can arrive a few ulps over capacity.
  const double ulp = std::numeric_limits<double>::epsilon();
  for (double edge : {-20.0 * ulp, 2.0 + 40.0 * ulp}) {
    occ[0] << edge, (edge < 1.0 ? 2.0 : 0.0);
    bool threw = false;
    try {
      solver.add_entry(std::make_pair(C, occ));
    } catch (const std::logic_error &) {
      threw = true;
    }
    REQUIRE(!threw);
  }
}

/// A Fock build that is not finite is refused, and leaves the history as
/// it was. A caller that catches the exception goes on with that history.
void check_add_entry_refuses_bad_builds() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  IndexVector blocks(1);
  blocks << 1;
  Vector<double> one(1);
  one << 1.0;
  double energy = -1.0, element = 0.0;
  FockBuilder<double, double> fock_builder =
      [&](const DensityMatrix<double, double> &) {
        Matrix<double> F = Matrix<double>::Identity(2, 2);
        F(1, 1) += element;
        return FockBuilderReturn<double, double>{energy, {F}};
      };
  SCFSolver<double, double> solver(blocks, one, one, fock_builder, {"s"});
  solver.set(std::string("verbosity"), 0);

  OpenOrbitalOptimizer::Orbitals<double> C{Matrix<double>::Identity(2, 2)};
  Vector<double> filled(2);
  filled << 1.0, 0.0;
  OpenOrbitalOptimizer::OrbitalOccupations<double> occ{filled};
  solver.initialize_with_orbitals(C, occ);

  const std::pair<double, double> bad_builds[] = {
      {nan, 0.0}, {-inf, 0.0}, {-2.0, nan}, {-2.0, inf}};
  for (const auto & bad : bad_builds) {
    energy = bad.first;
    element = bad.second;
    bool threw = false;
    try {
      solver.add_entry(std::make_pair(C, occ));
    } catch (const std::logic_error &) {
      threw = true;
    }
    REQUIRE(threw);
  }

  // The next good build is the second entry, not the sixth.
  energy = -0.5;
  element = 0.0;
  solver.add_entry(std::make_pair(C, occ));
  REQUIRE(solver.get_energy(0) == -1.0);
  REQUIRE(solver.get_energy(1) == -0.5);
}

/// The batched Fock builder. evaluate_batch_ dispatches to it for the
/// damping step's skeleton axes, and nothing under tests/ ever
/// installed one -- every caller was in python/ -- so that branch of
/// evaluate_batch_ went unrun by ctest: its size check, its own
/// counter, and the occupation validation it has to perform for itself
/// because it does not pass through evaluate_fock_.
///
/// The batch is served by calling the same builder once per density, so
/// the energies match the unbatched run exactly and the two can be
/// compared.
void check_batched_builder() {
  const int n_orbital = 5;
  const double n_particles = 2.0, u = 0.3, max_occ = 1.0;

  // The same run twice: once as the solver would do it, once with every
  // batch served through the batched entry point.
  double energy[2] = {0.0, 0.0};
  int builds[2] = {0, 0};
  int batches = 0, densities_in_batches = 0;

  for (int batched = 0; batched < 2; ++batched) {
    BuilderWitness witness;
    auto s = make_solver(n_orbital, n_particles, u, max_occ, witness);
    witness.probe_bound = s.get_real("kkt_occupation_probe") + 1e-10;

    const Matrix<double> h = make_core_hamiltonian(n_orbital);
    FockBuilder<double, double> one =
      make_fock_builder(n_orbital, h, u, max_occ, n_particles, witness);
    if (batched) {
      s.set_batched_fock_builder(
        [one, &batches, &densities_in_batches]
        (const std::vector<DensityMatrix<double, double>> & dms) {
          ++batches;
          densities_in_batches += (int) dms.size();
          std::vector<FockBuilderReturn<double, double>> out;
          out.reserve(dms.size());
          for (const auto & dm : dms) out.push_back(one(dm));
          return out;
        });
      REQUIRE(s.has_batched_fock_builder());
    } else {
      REQUIRE(!s.has_batched_fock_builder());
    }

    FockMatrix<double> guess(1);
    guess[0] = Matrix<double>::Zero(n_orbital, n_orbital);
    for (int p = 0; p < n_orbital; ++p)
      for (int q = 0; q < n_orbital; ++q)
        if (p != q) guess[0](p, q) = -1.0;
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string("ODA + ARH"));
    s.set(std::string("maximum_iterations"), 200);
    s.initialize_with_fock(guess);
    s.run();

    REQUIRE(s.converged());
    REQUIRE(witness.out_of_range == 0);
    REQUIRE(witness.particle_mismatch == 0);
    // Counted per density on both paths, so the reported figure has to
    // be the number of builds either way -- the batched branch adds a
    // whole batch at once and is the easier of the two to get wrong.
    REQUIRE(s.get_int("number_of_fock_evaluations") == witness.calls);

    energy[batched] = s.get_energy();
    builds[batched] = witness.calls;
  }

  // The premise: the batched run actually went through the batched
  // branch. Without this the rest of the checks would pass on a run
  // that never left the unbatched path.
  REQUIRE(batches > 0);
  REQUIRE(densities_in_batches >= batches);

  std::printf("  batched builder: %d batches, %d densities in them, "
              "%d vs %d builds, dE = %.3e\n",
              batches, densities_in_batches, builds[0], builds[1],
              energy[1] - energy[0]);

  // Serving a batch one density at a time is the same arithmetic in the
  // same order, so this is an equality up to roundoff, not a tolerance
  // on a physical agreement.
  REQUIRE(std::abs(energy[1] - energy[0]) <= 1e-12 * std::abs(energy[0]));
  REQUIRE(builds[1] == builds[0]);
}

int main() {
  std::printf("Running occupation probe bound checks\n");
  check_add_entry_rejects_unphysical_occupations();
  check_add_entry_refuses_bad_builds();
  check_batched_builder();
  check_probe_near_full_occupancy();
  // Two and three polytope parameters, across the rotation steps. The
  // joint ARH occupation step moves occupations itself, so it is worth
  // seeing alongside the ones that leave them to the cleanup.
  for (const std::string & methods :
       {std::string("ODA + LBFGS"), std::string("ODA + CG"),
        std::string("ODA + ARH")}) {
    // Without refinements the Hessian is not built at all, which is
    // the default path and worth holding to the same contract; with
    // them the pairwise probes run and the midpoint is what keeps the
    // occupations physical.
    check_run(/*n_orbital=*/4, methods, /*refinements=*/0);
    check_run(/*n_orbital=*/5, methods, /*refinements=*/0);
    check_run(/*n_orbital=*/4, methods, /*refinements=*/2);
    check_run(/*n_orbital=*/5, methods, /*refinements=*/2);
  }

  check_vertices_are_built_once();
  check_search_relaxes_only_its_start();
  check_recovery_passes_do_not_repeat();
  check_cleanup_keeps_the_gradient();
  check_damping_divides_the_cluster();
  check_damping_divides_the_cluster_beside_another_type();

  if (ooo_test::failures) {
    std::printf("%i checks failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All occupation probe bound checks passed\n");
  return 0;
}
