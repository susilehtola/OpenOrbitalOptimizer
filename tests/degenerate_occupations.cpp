/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Exercises the Aufbau cleanup on a Fermi level that is degenerate
// across more than two orbitals, which is where the cleanup has to
// model the occupation-orbital coupling over a polytope rather than a
// line.
//
// The atomic driver cannot reach this. Its blocks hold whole l shells
// with capacities 2(2l+1), so a degenerate 4s/3d pair admits only the
// two skeleton fillings and the polytope is a line. A block of
// singly-occupiable orbitals is what produces more: three of them
// sharing two particles admit (1,1,0), (1,0,1) and (0,1,1), so the
// polytope is a triangle. Nothing about that is exotic -- it is what a
// caller gets whenever a block resolves individual orbitals rather
// than shells.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <cmath>
#include <cstdio>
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


// A model whose Fermi level is degenerate across three orbitals, with
// genuine orbital freedom underneath it.
//
//   E = tr(h D) + (u/2) sum_p D_pp^2
//
// h is the hopping matrix of the complete graph on n_orbital sites,
// which puts one level well below a cluster of n_orbital-1 that are
// degenerate by permutation symmetry, plus a small diagonal splitting
// so that cluster is only degenerate to within the solver's window
// rather than exactly. That matters: an exactly symmetric model has
// its orbitals fixed by symmetry, F commuting with h, so there would
// be nothing for the relaxation to do and the occupations and orbitals
// would not be coupled at all. Splitting the level slightly leaves the
// cluster intact -- the window is 1e-2 and the splitting 1e-3 -- while
// giving the orbitals something to relax.
//
// The on-site repulsion is what makes the energy non-linear in the
// occupations and, being written in the site basis, does not commute
// with h, so the orbitals genuinely respond to an occupation change.
SCFSolver<double, double> make_degenerate_solver(int n_orbital,
                                                 double n_particles,
                                                 double u,
                                                 double splitting = 1e-3) {
  IndexVector blocks_per_particle(1);
  blocks_per_particle(0) = 1;
  Vector<double> maxocc(1);
  maxocc(0) = 1.0;                    // one particle per orbital
  Vector<double> nparticles(1);
  nparticles(0) = n_particles;

  Matrix<double> h = Matrix<double>::Zero(n_orbital, n_orbital);
  for (int p = 0; p < n_orbital; ++p)
    for (int q = 0; q < n_orbital; ++q)
      if (p != q) h(p, q) = -1.0;
  // Split the degenerate cluster well inside the degeneracy window.
  for (int p = 1; p < n_orbital; ++p)
    h(p, p) = splitting * p;

  FockBuilder<double, double> fb =
    [n_orbital, h, u](const DensityMatrix<double, double> & dm) {
      const auto & C = dm.first[0];
      const auto & n = dm.second[0];

      Matrix<double> D = Matrix<double>::Zero(n_orbital, n_orbital);
      for (int k = 0; k < n_orbital; ++k)
        D += n(k) * C.col(k) * C.col(k).transpose();

      double energy = (h * D).trace();
      Matrix<double> F = h;
      for (int p = 0; p < n_orbital; ++p) {
        energy += 0.5 * u * D(p, p) * D(p, p);
        F(p, p) += u * D(p, p);
      }
      return FockBuilderReturn<double, double>{energy, {F}};
    };

  return SCFSolver<double, double>(blocks_per_particle, maxocc, nparticles,
                                   fb, {"level"});
}

// Largest occupation above the Fermi level or missing from below it,
// read off the solver's own diagnostic.
double aufbau_error(const SCFSolver<double, double> & s) {
  return s.get_real("aufbau_error");
}

/// Orbitals degenerate in the guess start out sharing their particles
/// evenly, across blocks and within them, unless each block has its own
/// particle count, which is then kept.
void check_degenerate_guess_is_averaged() {
  auto solver = [](const std::vector<double> & pinned) {
    IndexVector blocks(1);
    blocks(0) = 2;
    Vector<double> max_occ(2), particles(1);
    max_occ << 2.0, 6.0;
    particles << 5.0;
    SCFSolver<double, double> s(
        blocks, max_occ, particles,
        [](const DensityMatrix<double, double> & dm) {
          FockBuilderReturn<double, double> f;
          f.first = 0.0;
          for (size_t l = 0; l < 2; ++l)
            f.second.push_back(
                Matrix<double>::Zero(dm.first[l].rows(), dm.first[l].rows()));
          return f;
        },
        {"s", "p"});
    s.set(std::string("verbosity"), 0);
    if (!pinned.empty())
      s.fixed_number_of_particles_per_block(
          Eigen::Map<const Vector<double>>(pinned.data(), pinned.size()));
    // One full s level, then 3 particles in an s and a p level
    Matrix<double> fs = Matrix<double>::Zero(3, 3);
    fs.diagonal() << -2.0, -0.5, 1.0;
    Matrix<double> fp = Matrix<double>::Zero(2, 2);
    fp.diagonal() << -0.5, 1.0;
    s.initialize_with_fock({fs, fp});
    return s.get_orbital_occupations();
  };
  const auto shared = solver({});
  REQUIRE(std::abs(shared[0](0) - 2.0) < 1e-12);
  REQUIRE(std::abs(shared[0](1) - 0.75) < 1e-12);
  REQUIRE(std::abs(shared[1](0) - 2.25) < 1e-12);
  REQUIRE(shared[0](2) == 0.0 && shared[1](1) == 0.0);
  const auto pinned = solver({3.0, 2.0});
  REQUIRE(std::abs(pinned[0].sum() - 3.0) < 1e-12);
  REQUIRE(std::abs(pinned[1].sum() - 2.0) < 1e-12);
}

}  // namespace

// Twenty-nine orbitals sharing nine particles can be filled in ten
// million ways. The step must not go through them, neither on the way nor
// when it checks the converged solution, and occupies the orbitals evenly.
void check_wide_cluster() {
  const int n_orbital = 30;
  double reference = 0.0;
  for (const char * methods :
       {"ODA + ARH", "ODA + LBFGS", "ODA + CG", "DIIS + ODA + LBFGS"}) {
    auto s = make_degenerate_solver(n_orbital, /*n_particles=*/10.0,
                                    /*u=*/0.3, /*splitting=*/1e-4);
    bool even = false;
    s.logger([&](int, const std::string & msg) {
      even = even || msg.find("occupying them evenly") != std::string::npos;
    });
    s.set(std::string("verbosity"), 5);
    s.set(std::string("methods"), std::string(methods));
    Matrix<double> guess(n_orbital, n_orbital);
    for (int p = 0; p < n_orbital; ++p)
      for (int q = 0; q < n_orbital; ++q)
        guess(p, q) = std::cos((p + 1.0) * (q + 1.0));
    s.initialize_with_fock({guess});
    s.run();
    std::printf("  wide cluster, %s: %d builds, converged %d, E = %.8f\n",
                methods, s.get_int("number_of_fock_evaluations"),
                (int) s.converged(), s.get_energy());
    if (std::string(methods) == "ODA + ARH") reference = s.get_energy();
    REQUIRE(std::abs(s.get_energy() - reference) < 1e-7);
    // The cleanup still has to settle how the cluster is divided
    REQUIRE(s.fermi_level_error() < 1e-6);
    REQUIRE(even);
    REQUIRE(s.converged());
    REQUIRE(s.particle_number_error() <= 1e-10);
    REQUIRE(s.get_int("number_of_fock_evaluations") < 200);
  }
}

// Six orbitals sharing two particles have fifteen fillings, more than are
// searched by default. The run has to end where the full search does.
void check_unsearched_cluster() {
  for (int start : {1, 2, 3}) {
    double reference = 0.0;
    for (const char * methods :
         {"full search", "ODA + ARH", "ODA + LBFGS", "ODA + CG"}) {
      const bool full = std::string(methods) == "full search";
      auto s = make_degenerate_solver(/*n_orbital=*/7, /*n_particles=*/3.0,
                                      /*u=*/0.1);
      s.set(std::string("verbosity"), 0);
      s.set(std::string("methods"),
            std::string(full ? "ODA + ARH" : methods));
      if (full) s.set(std::string("optimal_damping_maximum_fillings"), 0);
      Matrix<double> guess(7, 7);
      for (int p = 0; p < 7; ++p)
        for (int q = 0; q < 7; ++q)
          guess(p, q) = std::cos(start * (p + 1.0) * (q + 1.0));
      s.initialize_with_fock({guess});
      s.run();
      if (full) reference = s.get_energy();
      std::printf("  unsearched cluster, start %d, %s: %d builds, "
                  "dE = %.3e\n", start, methods,
                  s.get_int("number_of_fock_evaluations"),
                  s.get_energy() - reference);
      REQUIRE(s.converged());
      REQUIRE(std::abs(s.get_energy() - reference) < 1e-7);
    }
  }
}

/// Orbital rotations alone cannot move the occupations, so a run of
/// those must not be left at the even filling of a degenerate guess.
void check_rotations_do_not_keep_the_average() {
  for (const char * methods : {"CG", "LBFGS", "ARH", "DIIS", "ODA + CG"}) {
    IndexVector blocks(1);
    blocks(0) = 2;
    const int n = 4;
    std::vector<Matrix<double>> h(2, Matrix<double>::Zero(n, n));
    std::vector<Matrix<double>> guess(2, Matrix<double>::Zero(n, n));
    for (int b = 0; b < 2; ++b)
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
          h[b](i, j) = i == j ? -1.0 + 0.7 * i + 0.5 * b : 0.1 / (1 + i + j);
        guess[b](i, i) = i - 1.0;
      }
    SCFSolver<double, double> s(
        blocks, Vector<double>::Constant(2, 2.0),
        Vector<double>::Constant(1, 2.0),
        [&h](const DensityMatrix<double, double> & dm) {
          FockBuilderReturn<double, double> f;
          f.first = 0.0;
          for (size_t b = 0; b < 2; ++b) {
            const Matrix<double> D = dm.first[b] * dm.second[b].asDiagonal()
                                     * dm.first[b].transpose();
            const Vector<double> d = D.diagonal();
            f.first += (h[b] * D).trace() + 0.05 * d.squaredNorm();
            Matrix<double> F = h[b];
            F.diagonal() += 0.1 * d;
            f.second.push_back(F);
          }
          return f;
        },
        {"a", "b"});
    s.set(std::string("verbosity"), 0);
    s.initialize_with_fock(guess);
    REQUIRE(std::abs(s.get_orbital_occupations()[0](0) - 1.0) < 1e-12);
    s.set(std::string("methods"), std::string(methods));
    s.run();
    REQUIRE(s.converged());
    REQUIRE(std::abs(s.get_orbital_occupations()[0].sum() - 2.0) < 1e-8);
  }
}

/// Diagonal model: block b has the levels e[b] and the energy of its
/// diagonal densities is e.d + d.A.d/2, with A coupling all the levels of
/// all the blocks.
SCFSolver<double, double> make_diagonal_solver(
    const IndexVector & blocks_per_type, const Vector<double> & particles,
    double max_occ, const std::vector<Vector<double>> & e,
    const Matrix<double> & A) {
  const size_t n_blocks = e.size();
  return SCFSolver<double, double>(
      blocks_per_type, max_occ * Vector<double>::Ones(n_blocks), particles,
      [e, A, n_blocks](const DensityMatrix<double, double> & dm) {
        Vector<double> d(A.rows()), levels(A.rows());
        for (size_t b = 0, offset = 0; b < n_blocks; offset += e[b++].size()) {
          d.segment(offset, e[b].size()) =
            (dm.first[b] * dm.second[b].asDiagonal()
             * dm.first[b].transpose()).diagonal();
          levels.segment(offset, e[b].size()) = e[b];
        }
        const Vector<double> Ad = A * d;
        FockBuilderReturn<double, double> f;
        f.first = levels.dot(d) + 0.5 * d.dot(Ad);
        levels += Ad;
        for (size_t b = 0, offset = 0; b < n_blocks; offset += e[b++].size())
          f.second.push_back(
              Vector<double>(levels.segment(offset, e[b].size()))
                .asDiagonal());
        return f;
      },
      std::vector<std::string>(n_blocks, "block"));
}

void check_run(SCFSolver<double, double> & s, const char * what,
               const char * methods, double expected) {
  s.run();
  std::printf("  %s, %s: E - E0 = %.3e, %d builds\n", what, methods,
              s.get_energy() - expected,
              (int) s.get_int("number_of_fock_evaluations"));
  REQUIRE(s.converged());
  REQUIRE(std::abs(s.get_energy() - expected) < 1e-9);
}

const char * all_methods[] = {"DIIS", "DIIS + LBFGS", "CG", "LBFGS", "ARH",
                              "ODA + CG", "ODA + ARH", "DIIS + ODA + LBFGS"};

/// Two particle types, each with one particle on four nearly degenerate
/// sites. The levels of the evenly filled guess favour the first site, but
/// the last one is lowest in energy once it is occupied, so only comparing
/// the fillings tells which is right.
void check_lowest_filling_is_found() {
  const int n = 4;
  Vector<double> e(n);
  Matrix<double> A = Matrix<double>::Zero(2 * n, 2 * n);
  for (int i = 0; i < n; ++i) {
    e(i) = -0.5 + 1.5e-3 * i;
    A(i, i) = A(n + i, n + i) = -(0.1 + 4e-3 * i);
  }
  for (const char * methods : all_methods) {
    auto s = make_diagonal_solver(IndexVector::Ones(2),
                                  Vector<double>::Ones(2), 1.0, {e, e}, A);
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string(methods));
    s.initialize_with_fock({Matrix<double>::Zero(n, n),
                            Matrix<double>::Zero(n, n)});
    check_run(s, "lowest filling", methods,
              2 * (e(n - 1) + 0.5 * A(n - 1, n - 1)));
  }
}

/// Two particle types that attract each other on the same site, the last
/// one most. Moving one particle at a time never gets there.
void check_coupled_types_are_searched_together() {
  const int n = 3;
  Vector<double> e(n), V(n);
  V << 0.3, 0.0, 3.0;
  // The levels are degenerate when both types are spread evenly
  e = -0.5 * Vector<double>::Ones(n) + V / 3.0;
  Matrix<double> A = Matrix<double>::Zero(2 * n, 2 * n);
  for (int i = 0; i < n; ++i) A(i, n + i) = A(n + i, i) = -V(i);
  for (const char * methods : all_methods) {
    auto s = make_diagonal_solver(IndexVector::Ones(2),
                                  Vector<double>::Ones(2), 1.0, {e, e}, A);
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string(methods));
    s.initialize_with_fock({Matrix<double>::Zero(n, n),
                            Matrix<double>::Zero(n, n)});
    check_run(s, "coupled types", methods, 2 * e(2) - V(2));
  }
}

/// The even filling of a shell too wide to search can be stationary by
/// symmetry although every whole-number filling is lower.
void check_wide_symmetric_shell_is_left() {
  const int n = 6;
  const Vector<double> e = -0.5 * Vector<double>::Ones(n);
  const Matrix<double> A = -0.1 * Matrix<double>::Identity(n, n);
  for (const char * methods : all_methods) {
    auto s = make_diagonal_solver(IndexVector::Ones(1),
                                  3.0 * Vector<double>::Ones(1), 1.0, {e}, A);
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string(methods));
    s.initialize_with_fock({Matrix<double>::Zero(n, n)});
    check_run(s, "wide symmetric shell", methods, -1.65);
  }
}

/// Two shells in different blocks share two particles, 29/24 and 19/24.
/// The even guess has no orbital gradient, and a whole-number step from
/// it raises the energy, so only a damping step leaves it.
void check_first_step_leaves_the_average() {
  Vector<double> e0(2), e1(2);
  e0 << -1.0, 2.0;
  e1 << -0.5, 2.5;
  Matrix<double> A = Matrix<double>::Zero(4, 4);
  A(0, 0) = A(2, 2) = 1.2;
  Matrix<double> guess = Matrix<double>::Zero(2, 2);
  guess(0, 0) = -0.5;
  guess(1, 1) = 2.0;
  for (const char * methods : {"DIIS + ODA + LBFGS", "DIIS + ODA + ARH",
                               "ODA + LBFGS", "ODA + CG"}) {
    auto s = make_diagonal_solver(2 * IndexVector::Ones(1),
                                  2.0 * Vector<double>::Ones(1), 2.0,
                                  {e0, e1}, A);
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string(methods));
    s.initialize_with_fock({guess, guess});
    check_run(s, "first step", methods, -169.0 / 480.0);
  }
}

/// A run that takes no step leaves the guess as it was, so the next one
/// still has to treat it as one.
void check_second_run_leaves_the_average() {
  const Vector<double> e = Vector<double>::Zero(2);
  const Matrix<double> A = -0.1 * Matrix<double>::Identity(2, 2);
  for (const char * methods : {"CG", "LBFGS", "ARH", "DIIS"}) {
    auto s = make_diagonal_solver(IndexVector::Ones(1),
                                  Vector<double>::Ones(1), 1.0, {e}, A);
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string("ODA + LBFGS"));
    s.initialize_with_fock({Matrix<double>::Zero(2, 2)});
    s.set(std::string("maximum_iterations"), 0);
    s.run();
    s.set(std::string("maximum_iterations"), 128);
    s.set(std::string("methods"), std::string(methods));
    check_run(s, "second run", methods, -0.05);
  }
}

int main() {
  check_degenerate_guess_is_averaged();
  check_rotations_do_not_keep_the_average();
  check_lowest_filling_is_found();
  check_coupled_types_are_searched_together();
  check_wide_symmetric_shell_is_left();
  check_first_step_leaves_the_average();
  check_second_run_leaves_the_average();
  check_wide_cluster();
  check_unsearched_cluster();
  // Three degenerate orbitals sharing two particles: the skeleton set
  // is {(1,1,0), (1,0,1), (0,1,1)} and the polytope a triangle, so the
  // cleanup takes the multi-dimensional branch.
  {
    auto s = make_degenerate_solver(/*n_orbital=*/4, /*n_particles=*/2.0,
                                    /*u=*/0.3);
    FockMatrix<double> guess(1);
    guess[0] = Matrix<double>::Zero(4, 4);
    for (int p = 0; p < 4; ++p)
      for (int q = 0; q < 4; ++q)
        if (p != q) guess[0](p, q) = -1.0;
    s.initialize_with_fock(guess);
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string("ODA + LBFGS"));
    s.set(std::string("maximum_iterations"), 200);
    s.run();

    REQUIRE(s.converged());
    // Particle number is an invariant of every step; nothing may
    // discard any of it.
    REQUIRE(s.particle_number_error() <= 1e-10);
    // And the reported occupations have to be Aufbau, which is the
    // whole point of the cleanup.
    REQUIRE(aufbau_error(s) <= s.get_real("aufbau_convergence_threshold"));

    const auto occupations = s.get_orbital_occupations();
    std::printf("  converged occupations:");
    for (int k = 0; k < occupations[0].size(); ++k)
      std::printf(" %.6f", occupations[0](k));
    std::printf("   E = %.10f  aufbau_error = %.3e\n",
                s.get_energy(), aufbau_error(s));
    double total = 0.0;
    for (int k = 0; k < occupations[0].size(); ++k) {
      const double n = occupations[0](k);
      total += n;
      // Occupations must stay inside [0, max_occ]; the polytope search
      // has no business leaving the simplex.
      REQUIRE(n >= -1e-10);
      REQUIRE(n <= 1.0 + 1e-10);
    }
    REQUIRE(std::abs(total - 2.0) <= 1e-10);
  }

  // Four degenerate orbitals sharing two particles, a larger polytope
  // over the same machinery.
  {
    auto s = make_degenerate_solver(/*n_orbital=*/5, /*n_particles=*/2.0,
                                    /*u=*/0.3);
    FockMatrix<double> guess(1);
    guess[0] = Matrix<double>::Zero(5, 5);
    for (int p = 0; p < 5; ++p)
      for (int q = 0; q < 5; ++q)
        if (p != q) guess[0](p, q) = -1.0;
    s.initialize_with_fock(guess);
    s.set(std::string("verbosity"), 0);
    s.set(std::string("methods"), std::string("ODA + LBFGS"));
    s.set(std::string("maximum_iterations"), 200);
    s.run();

    REQUIRE(s.converged());
    REQUIRE(s.particle_number_error() <= 1e-10);
    REQUIRE(aufbau_error(s) <= s.get_real("aufbau_convergence_threshold"));

    const auto occupations = s.get_orbital_occupations();
    std::printf("  converged occupations:");
    for (int k = 0; k < occupations[0].size(); ++k)
      std::printf(" %.6f", occupations[0](k));
    std::printf("   E = %.10f  aufbau_error = %.3e\n",
                s.get_energy(), aufbau_error(s));
    double total = 0.0;
    for (int k = 0; k < occupations[0].size(); ++k) {
      const double n = occupations[0](k);
      total += n;
      REQUIRE(n >= -1e-10);
      REQUIRE(n <= 1.0 + 1e-10);
    }
    REQUIRE(std::abs(total - 2.0) <= 1e-10);
  }

  if (ooo_test::failures) {
    std::printf("%d failure(s)\n", ooo_test::failures);
    return 1;
  }
  std::printf("All degenerate-occupation checks passed\n");
  return 0;
}
