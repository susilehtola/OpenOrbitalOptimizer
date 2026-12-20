/*
 *                This Source Code Form is subject to the
 *                terms of the Mozilla Public License, v. 2.0.
 *                If a copy of the MPL was not distributed with this
 *                file, You can obtain one at
 *                http://mozilla.org/MPL/2.0/.
 *
 *           Copyright (c) 2025 Susi Lehtola
 */

// Checks the two places the solver decides which orbitals hold the
// particles: the Aufbau filling it builds from a set of orbital
// energies, and the search over per-block particle counts that looks
// for a lower configuration than the Aufbau one.
//
// Both are reached with orbitals the caller supplies rather than ones
// the solver just diagonalised, and that is the case they have to
// handle. A caller's columns come in whatever order the caller stored
// them, and a caller may ask for the configuration search on a particle
// type with a single block, or before there is anything to search from
// at all.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Orbitals;
using OpenOrbitalOptimizer::OrbitalOccupations;
using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Vector;

namespace {

int failures = 0;

#define REQUIRE(cond)                                                   \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

// A two-block particle type holding one particle, with the lowest
// orbital energy stored second rather than first.
//
// Nothing here is degenerate or ill-conditioned: the state below is the
// exact ground state of the model, placing its one particle on the one
// orbital of lowest energy. The only thing out of the ordinary is the
// order the columns are stored in, which a caller chooses.
//
// The solver fills a block by walking its orbitals and handing each the
// largest occupation left, which is the Aufbau filling only if the
// energies arrive ascending. Pseudo-canonicalisation does not make them
// so: it sorts within sub-blocks of equal occupation, so a block holding
// orbitals at differing occupations comes back in the caller's order.
// Filling along that order puts the particle on whichever orbital is
// stored first, and everything measured against the filling is then read
// off the wrong orbitals -- the Aufbau error takes its Fermi level from
// an orbital that should be empty, finds a lower one that is full, and
// reports an exact ground state as unconverged.
void check_aufbau_filling_order() {
  IndexVector blocks_per_particle_type(1);
  blocks_per_particle_type << 2;
  Vector<double> maximum_occupation(2);
  maximum_occupation << 1.0, 1.0;
  Vector<double> number_of_particles(1);
  number_of_particles << 1.0;

  Matrix<double> F0(2, 2);
  F0 << 1.0, 0.0, 0.0, -2.0;
  Matrix<double> F1(1, 1);
  F1 << -0.5;

  FockBuilder<double, double> fock_builder =
      [&](const DensityMatrix<double, double> & dm) {
        Matrix<double> D0 = Matrix<double>::Zero(2, 2);
        for (int k = 0; k < 2; ++k)
          D0 += dm.second[0](k) * dm.first[0].col(k) * dm.first[0].col(k).transpose();
        const Matrix<double> D1 =
            dm.second[1](0) * dm.first[1].col(0) * dm.first[1].col(0).transpose();
        return FockBuilderReturn<double, double>{
            (F0 * D0).trace() + (F1 * D1).trace(), {F0, F1}};
      };

  // Stored descending: orbital 0 at +1 Eh, orbital 1 at -2 Eh, and the
  // particle on orbital 1 where it belongs.
  SCFSolver<double, double> solver(blocks_per_particle_type, maximum_occupation,
                                   number_of_particles, fock_builder, {"b0", "b1"});
  solver.set(std::string("verbosity"), 0);
  Orbitals<double> C(2);
  C[0] = Matrix<double>::Identity(2, 2);
  C[1] = Matrix<double>::Identity(1, 1);
  OrbitalOccupations<double> occupations(2);
  occupations[0] = Vector<double>(2);
  occupations[0] << 0.0, 1.0;
  occupations[1] = Vector<double>(1);
  occupations[1] << 0.0;
  solver.initialize_with_orbitals(C, occupations);

  // The same state with the columns stored ascending, which is what a
  // freshly diagonalised block would look like.
  SCFSolver<double, double> sorted(blocks_per_particle_type, maximum_occupation,
                                   number_of_particles, fock_builder, {"b0", "b1"});
  sorted.set(std::string("verbosity"), 0);
  Orbitals<double> Cs(2);
  Cs[0] = Matrix<double>(2, 2);
  Cs[0] << 0.0, 1.0, 1.0, 0.0;
  Cs[1] = Matrix<double>::Identity(1, 1);
  OrbitalOccupations<double> occupations_sorted(2);
  occupations_sorted[0] = Vector<double>(2);
  occupations_sorted[0] << 1.0, 0.0;
  occupations_sorted[1] = Vector<double>(1);
  occupations_sorted[1] << 0.0;
  sorted.initialize_with_orbitals(Cs, occupations_sorted);

  std::printf("  filling order: stored descending aufbau_error = %.6f, "
              "ascending = %.6f\n",
              solver.get_real("aufbau_error"), sorted.get_real("aufbau_error"));

  // Same state, so the same energy and the same verdict either way.
  REQUIRE(solver.get_energy() == sorted.get_energy());
  REQUIRE(solver.get_real("aufbau_error") == sorted.get_real("aufbau_error"));
  REQUIRE(solver.get_real("aufbau_error") == 0.0);
  REQUIRE(solver.occupations_converged());
}

// A particle type with one symmetry block has nowhere to move a particle
// to, so the search over block counts has nothing to enumerate. That is
// a settled configuration, not a failure, and the answer is the
// reference by default -- but only if the empty list of alternatives is
// never indexed.
void check_single_block_search() {
  IndexVector blocks_per_particle_type(1);
  blocks_per_particle_type << 1;
  Vector<double> maximum_occupation(1);
  maximum_occupation << 1.0;
  Vector<double> number_of_particles(1);
  number_of_particles << 1.0;

  Matrix<double> h(2, 2);
  h << -1.0, 0.0, 0.0, 1.0;
  FockBuilder<double, double> fock_builder =
      [&](const DensityMatrix<double, double> & dm) {
        const Matrix<double> D =
            dm.second[0](0) * dm.first[0].col(0) * dm.first[0].col(0).transpose() +
            dm.second[0](1) * dm.first[0].col(1) * dm.first[0].col(1).transpose();
        return FockBuilderReturn<double, double>{(h * D).trace(), {h}};
      };

  SCFSolver<double, double> solver(blocks_per_particle_type, maximum_occupation,
                                   number_of_particles, fock_builder, {"m"});
  solver.set(std::string("verbosity"), 0);
  solver.initialize_with_fock({h});
  solver.run();
  const double before = solver.get_energy();
  solver.brute_force_search_for_lowest_configuration();
  std::printf("  single-block search: % .10f -> % .10f Eh\n",
              before, solver.get_energy());
  REQUIRE(solver.get_energy() == before);
}

// When no trial configuration beats the reference, the search hands the
// reference back -- and has to hand it back pinned to the block counts
// it won with. Every trial clears the pinning to enumerate freely, so
// returning without restoring it gives up a solution whose counts are
// fixed to nothing. The configuration this search exists to find is in
// general not the Aufbau one, so those counts are then measured as an
// Aufbau error of a whole particle and the solution is reported
// unconverged.
//
// The model puts its one particle in the second block: the first block
// is cheaper to enter but charges for it, so the reference configuration
// wins and the search takes its no-improvement exit.
void check_reference_exit_keeps_pinning() {
  IndexVector blocks_per_particle_type(1);
  blocks_per_particle_type << 2;
  Vector<double> maximum_occupation(2);
  maximum_occupation << 1.0, 1.0;
  Vector<double> number_of_particles(1);
  number_of_particles << 1.0;

  FockBuilder<double, double> fock_builder =
      [](const DensityMatrix<double, double> & dm) {
        const double n0 = dm.second[0](0), n1 = dm.second[1](0);
        const double E = -1.0 * n0 + 0.7 * n0 * n0 - 0.2 * n1;
        return FockBuilderReturn<double, double>{
            E, {Matrix<double>::Constant(1, 1, -1.0 + 1.4 * n0),
                Matrix<double>::Constant(1, 1, -0.2)}};
      };

  SCFSolver<double, double> solver(blocks_per_particle_type, maximum_occupation,
                                   number_of_particles, fock_builder, {"b0", "b1"});
  solver.set(std::string("verbosity"), 0);
  Orbitals<double> C(2, Matrix<double>::Identity(1, 1));
  OrbitalOccupations<double> occupations(2);
  occupations[0] = Vector<double>::Constant(1, 0.0);
  occupations[1] = Vector<double>::Constant(1, 1.0);
  solver.initialize_with_orbitals(C, occupations);
  solver.brute_force_search_for_lowest_configuration();

  std::printf("  reference exit: E = % .10f Eh, aufbau_error = %.6f\n",
              solver.get_energy(), solver.get_real("aufbau_error"));
  REQUIRE(solver.get_real("aufbau_error") == 0.0);
}

// The search needs something to search from. It cannot make a solution
// out of nothing: converging the reference reads the current iterate out
// of the history, starting with the Fock matrix the noise floor is
// measured from, so an empty history is read past the end rather than
// filled.
void check_search_without_guess_throws() {
  IndexVector blocks_per_particle_type(1);
  blocks_per_particle_type << 2;
  Vector<double> maximum_occupation(2);
  maximum_occupation << 1.0, 1.0;
  Vector<double> number_of_particles(1);
  number_of_particles << 1.0;

  FockBuilder<double, double> fock_builder =
      [](const DensityMatrix<double, double> &) {
        return FockBuilderReturn<double, double>{
            0.0, {Matrix<double>::Zero(1, 1), Matrix<double>::Zero(1, 1)}};
      };

  SCFSolver<double, double> solver(blocks_per_particle_type, maximum_occupation,
                                   number_of_particles, fock_builder, {"b0", "b1"});
  solver.set(std::string("verbosity"), 0);

  bool threw = false;
  try {
    solver.brute_force_search_for_lowest_configuration();
  } catch (const std::logic_error &) {
    threw = true;
  }
  std::printf("  search without a guess: threw = %d\n", (int) threw);
  REQUIRE(threw);
}

}  // namespace

int main() {
  std::printf("Running configuration_search_and_filling checks\n");

  check_aufbau_filling_order();
  check_single_block_search();
  check_reference_exit_keeps_pinning();
  check_search_without_guess_throws();

  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("All configuration_search_and_filling checks passed\n");
  return 0;
}
