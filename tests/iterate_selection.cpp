/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Which entry of the history becomes the current iterate. The entries are
// made up, so that the energy, the orbital gradient and the occupation
// gradient can be chosen independently of each other.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::DensityMatrix;

#include "test_common.hpp"

namespace {

using Solver = SCFSolver<double, double>;

// One full and two half-full orbitals. The orbital gradient is
// proportional to ``coupling``, which mixes orbitals of different
// occupation, and the occupation gradient to ``gap``, the energy
// difference of the half-full ones.
DensityMatrix<double, double> density() {
  Vector<double> occupations(3);
  occupations << 1.0, 0.5, 0.5;
  return {{Matrix<double>::Identity(3, 3)}, {occupations}};
}

FockBuilderReturn<double, double> fock(double energy, double coupling,
                                       double gap) {
  Matrix<double> F = Matrix<double>::Zero(3, 3);
  F(0, 0) = -1.0;
  F(2, 2) = gap;
  F(0, 1) = F(1, 0) = coupling;
  return {energy, {F}};
}

constexpr double E0 = -1.0;
constexpr double g0 = 1e-4;
constexpr double tiny = 1e-9;  // Well inside the window of 1e-7

Solver make_solver() {
  Solver s(IndexVector::Ones(1), Vector<double>::Ones(1),
           2.0 * Vector<double>::Ones(1),
           [](const DensityMatrix<double, double> &) {
             return fock(E0, g0, g0);
           },
           {"block"});
  s.set(std::string("verbosity"), 0);
  s.set(std::string("convergence_threshold"), 1e-6);
  s.initialize_with_orbitals(density().first, density().second);
  return s;
}

// Whether an entry with the given properties replaces the first one
bool wins(double energy_change, double coupling, double gap) {
  auto s = make_solver();
  const bool added =
    s.add_entry(density(), fock(E0 + energy_change, coupling, gap));
  REQUIRE((s.get_energy() == E0 + energy_change) == added);
  return added;
}

void check_single_entry() {
  // A lower energy always wins
  REQUIRE(wins(-tiny, g0, g0));
  REQUIRE(wins(-tiny, 10 * g0, 10 * g0));
  // An equal energy wins with one smaller gradient, whichever it is
  REQUIRE(wins(tiny, g0 / 2, g0));
  REQUIRE(wins(tiny, g0, g0 / 2));
  REQUIRE(wins(tiny, g0 / 2, g0 / 2));
  // but not if the other one is larger, or if nothing is gained
  REQUIRE(!wins(tiny, g0 / 2, 2 * g0));
  REQUIRE(!wins(tiny, 2 * g0, g0 / 2));
  REQUIRE(!wins(tiny, g0, g0));
  REQUIRE(!wins(tiny, 0.95 * g0, g0));
  // An energy that is really higher never wins
  REQUIRE(!wins(1e-6, g0 / 100, g0 / 100));
}

// A step that lowers the energy but raises the gradient has to stay, or
// the solver would take the same step again.
void check_older_entries_do_not_return() {
  auto s = make_solver();
  REQUIRE(s.add_entry(density(), fock(E0 - tiny, 2 * g0, 2 * g0)));
  REQUIRE(!s.add_entry(density(), fock(E0 + 1.0, 2 * g0, 2 * g0)));
  REQUIRE(s.get_energy() == E0 - tiny);
}

// Small increases are measured from the lowest energy, also after enough
// steps to push that entry out of the history.
void check_energy_does_not_creep_up() {
  auto s = make_solver();
  REQUIRE(s.add_entry(density(), fock(E0 + 6e-8, g0 / 2, g0 / 2)));
  for (int i = 0; i < 30; ++i)
    REQUIRE(!s.add_entry(density(), fock(E0 + 1.0, g0, g0)));
  REQUIRE(s.get_energy() == E0 + 6e-8);
  REQUIRE(!s.add_entry(density(), fock(E0 + 12e-8, g0 / 4, g0 / 4)));
  REQUIRE(s.add_entry(density(), fock(E0 + 8e-8, g0 / 4, g0 / 4)));
}

void check_fermi_level_error_of_entries() {
  auto s = make_solver();
  s.add_entry(density(), fock(E0 + 1.0, g0, 4 * g0));
  REQUIRE(std::abs(s.fermi_level_error() - g0 / 2) < 1e-12);
  REQUIRE(std::abs(s.fermi_level_error(1) - 2 * g0) < 1e-12);
  bool threw = false;
  try {
    s.fermi_level_error(2);
  } catch (const std::logic_error &) {
    threw = true;
  }
  REQUIRE(threw);
}

}  // namespace

int main() {
  check_single_entry();
  check_older_entries_do_not_return();
  check_energy_does_not_creep_up();
  check_fermi_level_error_of_entries();
  if (ooo_test::failures > 0) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All iterate-selection checks passed\n");
  return 0;
}
