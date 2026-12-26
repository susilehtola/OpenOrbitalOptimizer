/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Covers five places where the solver's own search directions and
// mixing weights can leave the region they are defined on or overshoot
// the minimum they aim at, and one where a scale comparison disables a
// method outright. Every case here is a model small enough to reason
// about by hand, and each one is chosen because it fails on exactly
// one of the fixes being guarded.
//
//  - The polytope QP takes a Newton step even where the model curves
//    downward, which points out of the polytope and leaves the search
//    cycling between two working sets at lambda = 0. ODA then has no
//    candidate to try and gives up, discarding a Roothaan step it has
//    already paid a Fock build for. A concave on-site term is what
//    produces the negative curvature.
//
//  - The same QP falls back to steepest descent where the Newton step
//    points uphill, but takes it at unit length. That length is the
//    one-dimensional minimum of the Newton step and of nothing else,
//    so on an indefinite block whose curvature along the fallback
//    direction is still positive the step overshoots its own minimum
//    and comes out above where it started. Positive same-spin
//    repulsions under a stronger opposite-spin coupling make the
//    Hessian indefinite while leaving both diagonal curvatures
//    positive.
//
//  - The KKT occupation refinement reads the state it steps from once
//    a sweep rather than once a particle, so with two particle types
//    the second one builds its trial from occupations the first has
//    already moved. A rejection then restores the state from before
//    the first particle's accepted step as well, which can throw away
//    the best iterate the refinement has reached.
//
//  - The same refinement probes the curvature by displacing stored
//    orbitals while reading the response in the pseudo-canonical
//    basis. Where the two are relatively rotated the probes all return
//    one energy and the curvature comes back singular.
//
//  - The A/EDIIS weight optimiser line-searches along a difference of
//    two simplex points, which preserves the unit sum but not the
//    signs, so weights leave the simplex and the extrapolation is
//    handed a density no combination of the history can produce.
//
//  - LCIIS compares a quartic Hessian against a border of ones, so the
//    rank test calls the system singular as soon as the error is small
//    and the method turns itself off over the whole range it exists to
//    improve on.
//
//  - A rejected refinement rolls the history back, rewinding the
//    counter that issues history indices. The pseudo-canonical cache is
//    keyed on one of those indices, so the next entries reuse an index
//    it is still holding and read another state's orbitals, orbital
//    energies and Fock matrix back out of it.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::SCFSolver;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::Vector;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::Orbitals;
using OpenOrbitalOptimizer::OrbitalOccupations;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockMatrix;

#include "test_common.hpp"

namespace {


/// Every number on a log line of the form "<tag>: a b c".
std::vector<double> numbers_after_colon(const std::string & line) {
  std::vector<double> out;
  const size_t colon = line.find(':');
  if(colon == std::string::npos) return out;
  const char * p = line.c_str() + colon + 1;
  char * end = nullptr;
  while(*p) {
    const double v = std::strtod(p, &end);
    if(end == p) { ++p; continue; }
    out.push_back(v);
    p = end;
  }
  return out;
}

/// Counts occurrences of a substring across captured log lines.
size_t count_lines_containing(const std::vector<std::string> & log,
                              const std::string & needle) {
  size_t n = 0;
  for(const auto & line : log)
    if(line.find(needle) != std::string::npos) ++n;
  return n;
}

/// Number of quadratic-model minima the polytope search reports above
/// the energy it started from. Minimising a model cannot raise it, so
/// any of these is a step that overshot.
size_t count_uphill_model_steps(const std::vector<std::string> & log) {
  const std::string needle = "model energy change";
  size_t n = 0;
  for(const auto & line : log) {
    const size_t at = line.find(needle);
    if(at == std::string::npos) continue;
    const char * p = line.c_str() + at + needle.size();
    char * end = nullptr;
    const double change = std::strtod(p, &end);
    if(end != p && change > 0.0) ++n;
  }
  return n;
}

// ---------------------------------------------------------------
// Negative curvature in the optimal-damping polytope.
// ---------------------------------------------------------------
void check_concave_polytope() {
  IndexVector bpp(2); bpp << 1, 1;
  Vector<double> maxocc(2); maxocc << 1.0, 1.0;
  Vector<double> npart(2); npart << 1.0, 1.0;

  Matrix<double> h(2, 2);
  h << 0.0, -0.3,
      -0.3,  0.1;
  // A concave on-site term. The model the polytope search minimises is
  // then concave along both rays, which is what makes its Newton step
  // point the wrong way.
  const double u = 1.0;

  FockBuilder<double, double> fb =
      [&h, u](const DensityMatrix<double, double> & dm) {
    Matrix<double> Da = Matrix<double>::Zero(2, 2);
    Matrix<double> Db = Matrix<double>::Zero(2, 2);
    for(int k = 0; k < 2; ++k) {
      Da += dm.second[0](k) * dm.first[0].col(k) * dm.first[0].col(k).transpose();
      Db += dm.second[1](k) * dm.first[1].col(k) * dm.first[1].col(k).transpose();
    }
    double E = (h * Da).trace() + (h * Db).trace();
    Matrix<double> Fa = h, Fb = h;
    for(int p = 0; p < 2; ++p) {
      E -= 0.5 * u * (Da(p, p) * Da(p, p) + Db(p, p) * Db(p, p));
      Fa(p, p) -= u * Da(p, p);
      Fb(p, p) -= u * Db(p, p);
    }
    return FockBuilderReturn<double, double>{E, {Fa, Fb}};
  };

  SCFSolver<double, double> s(bpp, maxocc, npart, fb, {"alpha", "beta"});

  std::vector<std::string> log;
  s.logger([&log](int, const std::string & msg) { log.push_back(msg); });

  Orbitals<double> C0(2);
  const double ang = 0.6;
  C0[0] = Matrix<double>(2, 2);
  C0[0] << std::cos(ang), -std::sin(ang),
           std::sin(ang),  std::cos(ang);
  C0[1] = C0[0];
  OrbitalOccupations<double> occ0(2);
  occ0[0] = Vector<double>(2); occ0[0] << 1.0, 0.0;
  occ0[1] = Vector<double>(2); occ0[1] << 1.0, 0.0;

  s.set(std::string("verbosity"), 5);
  // DIIS-free, so the step under test is the one that runs.
  s.set(std::string("methods"), std::string("ODA"));
  s.set(std::string("maximum_iterations"), 200);
  s.initialize_with_orbitals(C0, occ0);
  s.run();

  // ODA has to produce a step. Returning lambda = 0 leaves the trial
  // loop with nothing to evaluate, and with no other method enabled
  // the run stops at the first iteration -- holding its starting
  // energy, with an already-evaluated downhill Roothaan step thrown
  // away.
  REQUIRE(count_lines_containing(log, "All allowed SCF methods failed") == 0);
  REQUIRE(count_lines_containing(log, "0 candidates") == 0);
  REQUIRE(s.converged());

  // Each Roothaan vertex here lowers the energy by about 3.07e-2 Eh,
  // so anything at or above the starting energy means the step was
  // discarded rather than taken.
  REQUIRE(s.get_energy() < -1.09);
}

// ---------------------------------------------------------------
// Two particle types sharing one KKT refinement sweep.
// ---------------------------------------------------------------
struct TwoParticleModel {
  double levels_a[3], levels_b[3];  ///< frontier levels, nearly degenerate
  double ua, ub;                    ///< repulsion within each type
  double J;                         ///< and between the two
  const char * methods;             ///< nullptr for the default
};

void check_two_particle_refinement(const TwoParticleModel & model) {
  IndexVector bpp(2); bpp << 1, 1;
  Vector<double> maxocc(2); maxocc << 1.0, 1.0;
  Vector<double> npart(2); npart << 2.0, 2.0;

  Matrix<double> ha = Matrix<double>::Zero(4, 4);
  Matrix<double> hb = Matrix<double>::Zero(4, 4);
  for(int p = 0; p < 4; ++p)
    for(int q = 0; q < 4; ++q)
      if(p != q) { ha(p, q) = -1.0; hb(p, q) = -1.0; }
  // Nearly degenerate frontier levels, slightly different between the
  // two particle types, so both of them have fractional occupations to
  // refine in the same sweep.
  for(int p = 1; p < 4; ++p) {
    ha(p, p) = model.levels_a[p - 1];
    hb(p, p) = model.levels_b[p - 1];
  }
  const double ua = model.ua, ub = model.ub, J = model.J;

  FockBuilder<double, double> fb =
      [&ha, &hb, ua, ub, J](const DensityMatrix<double, double> & dm) {
    Matrix<double> Da = Matrix<double>::Zero(4, 4);
    Matrix<double> Db = Matrix<double>::Zero(4, 4);
    for(int k = 0; k < 4; ++k) {
      Da += dm.second[0](k) * dm.first[0].col(k) * dm.first[0].col(k).transpose();
      Db += dm.second[1](k) * dm.first[1].col(k) * dm.first[1].col(k).transpose();
    }
    double E = (ha * Da).trace() + (hb * Db).trace();
    Matrix<double> Fa = ha, Fb = hb;
    for(int p = 0; p < 4; ++p) {
      E += 0.5 * ua * Da(p, p) * Da(p, p) + 0.5 * ub * Db(p, p) * Db(p, p)
         + J * Da(p, p) * Db(p, p);
      Fa(p, p) += ua * Da(p, p) + J * Db(p, p);
      Fb(p, p) += ub * Db(p, p) + J * Da(p, p);
    }
    return FockBuilderReturn<double, double>{E, {Fa, Fb}};
  };

  SCFSolver<double, double> s(bpp, maxocc, npart, fb, {"alpha", "beta"});

  std::vector<std::string> log;
  s.logger([&log](int, const std::string & msg) { log.push_back(msg); });

  s.set(std::string("verbosity"), 5);
  if(model.methods)
    s.set(std::string("methods"), std::string(model.methods));
  s.initialize_with_fock({ha, hb});
  s.run();

  REQUIRE(s.converged());

  // The refinement has to reach its own target. Leaving the residual
  // above it means the sweeps ran out while the state was still being
  // overwritten and restored between the two particle types.
  const double target = s.get_real("kkt_occupation_threshold");
  std::printf("  J = %.3f: Fermi-level error %.2e, target %.2e\n", J,
              s.get_real("fermi_level_error"), target);
  REQUIRE(s.get_real("fermi_level_error") <= target);

  // A trust radius of exactly zero can never admit another step, so a
  // sweep that reports one has collapsed the radius and is spinning:
  // every later sweep rebuilds an empty step, rejects it, and calls
  // the shrink progress.
  REQUIRE(count_lines_containing(log, "trust radius 0.000000e+00") == 0);
}

// ---------------------------------------------------------------
// Curvature probed in one basis and read in another.
// ---------------------------------------------------------------
void check_rotated_basis_probe() {
  IndexVector bpp(1); bpp << 2;
  Vector<double> maxocc(2); maxocc << 1.0, 1.0;
  Vector<double> npart(1); npart << 2.0;

  // The coupling g_cpl puts an off-diagonal element into the second
  // block's Fock matrix whose sign follows the first block's
  // occupation. The two frontier orbitals there share an occupation,
  // so pseudo-canonicalising rotates them against the stored orbitals
  // and the probe and its readback no longer refer to the same
  // orbital.
  const double h0 = 0.098, u = 0.4, g_cpl = 0.25;
  FockBuilder<double, double> fb =
      [h0, u, g_cpl](const DensityMatrix<double, double> & dm) {
    double D0 = dm.second[0](0);
    Matrix<double> D1 = Matrix<double>::Zero(2, 2);
    for(int k = 0; k < 2; ++k)
      D1 += dm.second[1](k) * dm.first[1].col(k) * dm.first[1].col(k).transpose();

    double E = h0 * D0 + 0.5 * u * (D0 * D0 + (D1 * D1).trace())
             + g_cpl * (D0 - 0.5) * (D1(0, 1) + D1(1, 0));
    Matrix<double> F0(1, 1);
    F0(0, 0) = h0 + u * D0 + g_cpl * (D1(0, 1) + D1(1, 0));
    Matrix<double> F1 = u * D1;
    F1(0, 1) += g_cpl * (D0 - 0.5);
    F1(1, 0) += g_cpl * (D0 - 0.5);
    return FockBuilderReturn<double, double>{E, {F0, F1}};
  };

  SCFSolver<double, double> s(bpp, maxocc, npart, fb, {"b0", "b1"});

  std::vector<std::string> log;
  s.logger([&log](int, const std::string & msg) { log.push_back(msg); });

  s.set(std::string("verbosity"), 5);
  Orbitals<double> C0(2);
  C0[0] = Matrix<double>::Identity(1, 1);
  C0[1] = Matrix<double>::Identity(2, 2);
  OrbitalOccupations<double> occ0(2);
  occ0[0] = Vector<double>::Constant(1, 0.5);
  occ0[1] = Vector<double>::Constant(2, 0.75);
  s.initialize_with_orbitals(C0, occ0);
  s.run();

  REQUIRE(s.converged());
  REQUIRE(s.get_real("fermi_level_error")
          <= s.get_real("kkt_occupation_threshold"));

  // A singular curvature sends the step off along a direction the
  // model cannot see, and the refinement pays a full orbital
  // relaxation to find out the residual went up instead of down.
  REQUIRE(count_lines_containing(log, "step rejected") == 0);
}

// ---------------------------------------------------------------
// A/EDIIS weights stay in the probability simplex.
// ---------------------------------------------------------------
void check_aediis_simplex() {
  const int n_orb = 8;
  const double u = 6.0;
  IndexVector bpp(1); bpp << 1;
  Vector<double> maxocc(1); maxocc << 1.0;
  Vector<double> npart(1); npart << 4.0;

  Matrix<double> h = Matrix<double>::Zero(n_orb, n_orb);
  for(int p = 0; p < n_orb; ++p) {
    h(p, p) = 0.15 * p;
    for(int q = 0; q < n_orb; ++q)
      if(p != q) h(p, q) = -0.4 / (1.0 + std::abs(p - q));
  }
  // A repulsion this strong keeps the iteration far from its fixed
  // point for long enough to build a history of ten entries, which is
  // where the weight optimiser starts running coordinates down to zero
  // and stepping past them.
  FockBuilder<double, double> fb =
      [&h, u, n_orb](const DensityMatrix<double, double> & dm) {
    Matrix<double> D = Matrix<double>::Zero(n_orb, n_orb);
    for(int k = 0; k < n_orb; ++k)
      D += dm.second[0](k) * dm.first[0].col(k) * dm.first[0].col(k).transpose();
    double E = (h * D).trace();
    Matrix<double> F = h;
    for(int p = 0; p < n_orb; ++p) {
      E += 0.5 * u * D(p, p) * D(p, p);
      F(p, p) += u * D(p, p);
    }
    return FockBuilderReturn<double, double>{E, {F}};
  };

  SCFSolver<double, double> s(bpp, maxocc, npart, fb, {"m"});

  std::vector<std::string> log;
  s.logger([&log](int, const std::string & msg) { log.push_back(msg); });

  // The weights are only reported at verbosity 10, and reading them
  // back out of the log is the only way to see them: the routine that
  // produces them is private and returns through the step it drives.
  s.set(std::string("verbosity"), 10);
  s.set(std::string("maximum_iterations"), 40);
  s.initialize_with_fock({h});
  s.run();

  size_t weight_lines = 0, negative_entries = 0;
  double worst = 0.0;
  for(const auto & line : log) {
    const bool is_adiis = line.compare(0, 14, "ADIIS weights:") == 0;
    const bool is_ediis = line.compare(0, 14, "EDIIS weights:") == 0;
    if(!is_adiis && !is_ediis) continue;
    ++weight_lines;
    for(double v : numbers_after_colon(line))
      if(v < -1e-12) {
        ++negative_entries;
        worst = std::min(worst, v);
      }
  }

  // The models above have to actually reach A/EDIIS, or this says
  // nothing at all about the weights.
  REQUIRE(weight_lines > 0);
  if(negative_entries != 0)
    std::printf("  worst A/EDIIS weight %.6g over %zu negative entries\n",
                worst, negative_entries);
  // These weights multiply densities in a convex combination. A
  // negative one asks for a density outside the span of the history,
  // and the plain CDIIS weights -- which are unconstrained by
  // construction and legitimately go negative -- are a separate
  // quantity reported on their own line.
  REQUIRE(negative_entries == 0);
}

// ---------------------------------------------------------------
// LCIIS survives a small error and a narrow mantissa.
// ---------------------------------------------------------------
template<typename T>
void check_lciis(T convergence_threshold, const char * label,
                 size_t allowed_fallbacks) {
  IndexVector bpp(1); bpp << 1;
  Vector<T> maxocc(1); maxocc << T(1);
  Vector<T> npart(1); npart << T(2);

  Matrix<T> h(4, 4);
  h << T(-2.0), T(-0.3), T( 0.1), T( 0.0),
       T(-0.3), T(-1.0), T(-0.2), T( 0.1),
       T( 0.1), T(-0.2), T( 0.5), T(-0.2),
       T( 0.0), T( 0.1), T(-0.2), T( 1.5);
  const T u = T(1.2);

  FockBuilder<T, T> fb = [&h, u](const DensityMatrix<T, T> & dm) {
    Matrix<T> D = Matrix<T>::Zero(4, 4);
    for(int k = 0; k < 4; ++k)
      D += dm.second[0](k) * dm.first[0].col(k) * dm.first[0].col(k).transpose();
    T E = (h * D).trace();
    Matrix<T> F = h;
    for(int p = 0; p < 4; ++p) {
      E += T(0.5) * u * D(p, p) * D(p, p);
      F(p, p) += u * D(p, p);
    }
    return FockBuilderReturn<T, T>{E, {F}};
  };

  SCFSolver<T, T> s(bpp, maxocc, npart, fb, {"m"});

  std::vector<std::string> log;
  s.logger([&log](int, const std::string & msg) { log.push_back(msg); });

  s.set(std::string("verbosity"), 10);
  s.set(std::string("methods"), std::string("LCIIS"));
  s.set(std::string("convergence_threshold"), convergence_threshold);
  s.set(std::string("maximum_iterations"), 30);
  s.initialize_with_fock({h});
  s.run();

  const size_t fallbacks = count_lines_containing(log, "falling back to CDIIS");
  const size_t calls = count_lines_containing(log, "LCIIS step");
  std::printf("  LCIIS<%s>: %zu CDIIS fallbacks out of %zu LCIIS steps, "
              "converged = %d\n", label, fallbacks, calls, (int) s.converged());

  // Falling back is not wrong in itself; falling back on essentially
  // every call is, because then the method is doing nothing but
  // spending its iteration budget first.
  REQUIRE(calls > 0);
  REQUIRE(s.converged());

  // Anything finer than that is only worth asserting where the number
  // is a property of the method rather than of the machine. The rank
  // test crosses over at a residual of about eps^(1/4): around 1e-4 in
  // double, which the run passes once and late, so the count either
  // side of it is reproducible. In float the crossover is around 2e-2,
  // in the middle of the descent, so the count follows whatever the
  // platform's arithmetic does with the iterations either side and runs
  // an order of magnitude higher on Apple silicon than on x86 while the
  // method goes on working. What separates a working LCIIS from one
  // that has turned itself off differs with the precision too: in
  // double an unscaled rank test still converges and is caught only by
  // the count, while in float the step-norm threshold is below
  // epsilon, every call exhausts its iteration budget, and the run
  // reaches its cap without converging at all -- which the check above
  // catches on any platform.
  REQUIRE(fallbacks < calls);
  REQUIRE(fallbacks <= allowed_fallbacks);
}

// ---------------------------------------------------------------
// Indefinite curvature in the optimal-damping polytope.
// ---------------------------------------------------------------
void check_indefinite_cauchy_step() {
  IndexVector bpp(2); bpp << 1, 1;
  Vector<double> maxocc(2); maxocc << 1.0, 1.0;
  Vector<double> npart(2); npart << 1.0, 1.0;

  Matrix<double> ha(2, 2), hb(2, 2);
  ha << 0.0, -0.5,
       -0.5,  0.2;
  hb << 0.0, -0.4,
       -0.4,  0.1;
  // Same-spin repulsions with a stronger coupling between the two
  // particle types: both diagonal curvatures of the model are
  // positive, but the determinant is negative, so the polytope
  // Hessian is indefinite. The Newton step then points uphill on part
  // of the polytope and the search falls back to steepest descent,
  // whose scale is set by the magnitude of these terms rather than by
  // the model.
  const double ua = 400.0, ub = 100.0, J = 250.0;

  FockBuilder<double, double> fb =
      [&ha, &hb, ua, ub, J](const DensityMatrix<double, double> & dm) {
    Matrix<double> Da = Matrix<double>::Zero(2, 2);
    Matrix<double> Db = Matrix<double>::Zero(2, 2);
    for(int k = 0; k < 2; ++k) {
      Da += dm.second[0](k) * dm.first[0].col(k) * dm.first[0].col(k).transpose();
      Db += dm.second[1](k) * dm.first[1].col(k) * dm.first[1].col(k).transpose();
    }
    double E = (ha * Da).trace() + (hb * Db).trace();
    Matrix<double> Fa = ha, Fb = hb;
    for(int p = 0; p < 2; ++p) {
      E += 0.5 * ua * Da(p, p) * Da(p, p) + 0.5 * ub * Db(p, p) * Db(p, p)
         + J * Da(p, p) * Db(p, p);
      Fa(p, p) += ua * Da(p, p) + J * Db(p, p);
      Fb(p, p) += ub * Db(p, p) + J * Da(p, p);
    }
    return FockBuilderReturn<double, double>{E, {Fa, Fb}};
  };

  SCFSolver<double, double> s(bpp, maxocc, npart, fb, {"alpha", "beta"});

  std::vector<std::string> log;
  s.logger([&log](int, const std::string & msg) { log.push_back(msg); });

  Orbitals<double> C0(2);
  const double ang = 0.785;
  C0[0] = Matrix<double>(2, 2);
  C0[0] << std::cos(ang), -std::sin(ang),
           std::sin(ang),  std::cos(ang);
  C0[1] = C0[0];
  OrbitalOccupations<double> occ0(2);
  occ0[0] = Vector<double>(2); occ0[0] << 1.0, 0.0;
  occ0[1] = Vector<double>(2); occ0[1] << 1.0, 0.0;

  s.set(std::string("verbosity"), 5);
  // DIIS-free, so the step under test is the one that runs.
  s.set(std::string("methods"), std::string("ODA"));
  s.set(std::string("maximum_iterations"), 15);
  s.initialize_with_orbitals(C0, occ0);
  s.run();

  // The search minimises its model over the polytope, and lambda = 0
  // is always in the polytope, so no step it reports can be above the
  // energy the model starts from. One that is has overshot the
  // minimum along its own direction.
  const size_t uphill = count_uphill_model_steps(log);
  if(uphill) std::printf("  %zu quadratic-model step(s) raise the model\n", uphill);
  REQUIRE(uphill == 0);

  // The run starts above 249 and comes close to the minimum at 235.68.
  // How close depends on roundoff in the first steps.
  REQUIRE(s.get_energy() < 236.0);
}

/// The float half of the LCIIS scale problem, checked where it is
/// decidable.
///
/// A run cannot carry it. The quartic Hessian scales as the fourth
/// power of the residual, which in float passes below epsilon early,
/// so whether any particular model converges is settled by the
/// platform's floating-point contraction rather than by the scaling:
/// the same model that converges on x86 in six iterations with one
/// fallback spends its whole budget on aarch64 with twenty-six, fix or
/// no fix. The defect itself is not a trajectory, though -- it is a
/// threshold below the working precision, which the Newton step norm
/// can never reach, so every LCIIS call spends its full iteration
/// budget before giving up. That is a property of the setting and is
/// the same on every platform.
void check_lciis_threshold_floor() {
  const float eps_f = std::numeric_limits<float>::epsilon();
  const double eps_d = std::numeric_limits<double>::epsilon();

  IndexVector bpp(1); bpp << 1;

  Vector<float> maxocc_f(1); maxocc_f << 1.0f;
  Vector<float> npart_f(1); npart_f << 2.0f;
  FockBuilder<float, float> fb_f = [](const DensityMatrix<float, float> &) {
    return FockBuilderReturn<float, float>{0.0f, {Matrix<float>::Zero(1, 1)}};
  };
  SCFSolver<float, float> sf(bpp, maxocc_f, npart_f, fb_f, {"m"});
  const float thr_f = sf.get_real("lciis_convergence_threshold");

  Vector<double> maxocc_d(1); maxocc_d << 1.0;
  Vector<double> npart_d(1); npart_d << 2.0;
  FockBuilder<double, double> fb_d = [](const DensityMatrix<double, double> &) {
    return FockBuilderReturn<double, double>{0.0, {Matrix<double>::Zero(1, 1)}};
  };
  SCFSolver<double, double> sd(bpp, maxocc_d, npart_d, fb_d, {"m"});
  const double thr_d = sd.get_real("lciis_convergence_threshold");

  std::printf("  threshold: float %.3e (eps %.3e), double %.3e (eps %.3e)\n",
              (double) thr_f, (double) eps_f, thr_d, eps_d);

  // Reachable in the working precision: a step norm at the threshold
  // has to be representable well above the point where subtracting two
  // numbers of its size returns zero.
  REQUIRE(thr_f >= 100.0f * eps_f);
  REQUIRE(thr_d >= 100.0 * eps_d);

  // And not loosened where it was already reachable: in double the
  // floor sits far below the historical 1e-10 and must not raise it.
  REQUIRE(thr_d <= 1e-10);
}

// A history rollback must neither reissue an index nor leave a derived
// cache answering for a state it was not built from.
//
// The refinement saves the history, steps, and on rejection restores
// what it saved. The index counter is not part of that: an index that
// was live in the discarded branch must never be issued again, because
// the caches key on it. The pseudo-canonical cache keys on the index of
// history entry zero, so with a reissued index its key could match an
// entry it was never built from, and it would answer with the discarded
// state's orbitals, orbital energies and pseudo-canonical Fock matrix.
//
// The two properties are checked separately, since the rollback also
// drops the pseudo-canonical cache and so the residual alone cannot see
// a reissued index. For the indices, the Fock builder draws one on every
// call, which samples the counter inside the discarded branch as well as
// around it; the sequence has to be strictly increasing.
//
// What a stale cache corrupts is the Fermi-level residual, which is read out of
// the cached orbital energies. The entries added below put the three
// a-type blocks at -10, 0 and +10 Eh or further apart, so the true
// residual is tens of Eh; a stale cache answers with the energies from
// before the rollback, which are within milli-Eh of each other. The
// error is not merely wrong but wrong in the direction that stops a
// run: a residual of 1e-3 Eh passes every convergence test there is.
//
// Reaching it needs the Aufbau check out of the way, since at default
// settings that check recomputes the cache on entry zero before any of
// this can matter -- hence the documented -1 opt-out.
void check_cache_after_history_rollback() {
  IndexVector blocks_per_particle_type(2);
  blocks_per_particle_type << 3, 1;
  Vector<double> maximum_occupation = Vector<double>::Ones(4);
  Vector<double> number_of_particles(2);
  number_of_particles << 2.0, 1.0;

  const SCFSolver<double, double> * observed = nullptr;
  std::vector<size_t> indices;
  auto draw_index = [&](const DensityMatrix<double, double> & dm) {
    indices.push_back(std::get<2>(observed->make_history_entry(
        dm, FockBuilderReturn<double, double>{0.0, {}})));
  };

  const double ea[3] = {0.0, 0.002, 0.004};
  FockBuilder<double, double> fock_builder =
      [&](const DensityMatrix<double, double> & dm) {
        if(observed)
          draw_index(dm);
        double E = 0.0;
        FockMatrix<double> F(4);
        for(int p = 0; p < 3; ++p) {
          const double x = dm.second[p](0), d = x - 2.0 / 3.0;
          E += ea[p] * x + 2.0 * d * d * d * d - 0.02 * d * d;
          F[p] = Matrix<double>::Constant(1, 1, ea[p] + 8.0 * d * d * d - 0.04 * d);
        }
        Matrix<double> Db = Matrix<double>::Zero(2, 2);
        for(int k = 0; k < 2; ++k)
          Db += dm.second[3](k) * dm.first[3].col(k) * dm.first[3].col(k).transpose();
        Matrix<double> Fb(2, 2);
        Fb << -1.0, 0.0, 0.0, 2.0;
        E += (Fb * Db).trace();
        F[3] = Fb;
        return FockBuilderReturn<double, double>{E, F};
      };

  SCFSolver<double, double> solver(blocks_per_particle_type, maximum_occupation,
                                   number_of_particles, fock_builder,
                                   {"a0", "a1", "a2", "b0"});
  solver.set(std::string("verbosity"), 0);
  solver.set(std::string("kkt_occupation_refinement_steps"), 1);
  solver.set(std::string("aufbau_convergence_threshold"), -1.0);

  Orbitals<double> C0(4);
  C0[0] = C0[1] = C0[2] = Matrix<double>::Identity(1, 1);
  C0[3] = Matrix<double>::Identity(2, 2);
  OrbitalOccupations<double> occ0(4);
  occ0[0] = Vector<double>::Constant(1, 0.68);
  occ0[1] = Vector<double>::Constant(1, 0.66);
  occ0[2] = Vector<double>::Constant(1, 0.66);
  occ0[3] = Vector<double>(2);
  occ0[3] << 1.0, 0.0;
  observed = &solver;
  solver.initialize_with_orbitals(C0, occ0);
  solver.run();

  // The last draw comes after any rollback at the end of the run.
  draw_index(std::make_pair(C0, occ0));
  size_t reissued = 0;
  for(size_t i = 1; i < indices.size(); ++i)
    if(indices[i] <= indices[i - 1])
      ++reissued;
  std::printf("  history indices: %zu drawn, last %zu, %zu out of order\n",
              indices.size(), indices.back(), reissued);
  REQUIRE(indices.size() > 1);
  REQUIRE(reissued == 0);

  // Entries whose orbital energies are nothing like the ones the cache
  // may still be holding, so a stale answer is unmistakable.
  const double E_cur = solver.get_energy();
  for(int step = 1; step <= 7; ++step) {
    FockMatrix<double> F_new(4);
    F_new[0] = Matrix<double>::Constant(1, 1, -10.0 - step);
    F_new[1] = Matrix<double>::Constant(1, 1, 0.0);
    F_new[2] = Matrix<double>::Constant(1, 1, +10.0 + step);
    F_new[3] = Matrix<double>(2, 2);
    F_new[3] << -1.0, 0.0, 0.0, 2.0;
    solver.add_entry(std::make_pair(C0, occ0),
                     std::make_pair(E_cur - 0.1 * step, F_new));
  }

  // Entry zero holds the lowest energy, which is the last one added, so
  // the Fermi level sits between its occupied -17 Eh and empty +17 Eh.
  const double reported = solver.get_real("fermi_level_error");
  std::printf("  cache after rollback: fermi_level_error = %.6e Eh "
              "(from the entry's own energies: 1.700000e+01 Eh)\n", reported);
  REQUIRE(std::abs(reported - 17.0) <= 1e-9);
}

}  // namespace

int main() {
  std::printf("Negative curvature in the damping polytope\n");
  check_concave_polytope();
  std::printf("Indefinite curvature in the damping polytope\n");
  check_indefinite_cauchy_step();
  std::printf("Two particle types in one refinement sweep\n");
  check_two_particle_refinement(
      {{1.0e-3, 2.0e-3, 3.0e-3}, {1.3e-3, 2.6e-3, 3.9e-3}, 0.30, 0.40, 0.05,
       nullptr});
  // Types that repel each other half as much as themselves. A step that
  // refines one of them at a time stalls here.
  for(const auto & model : std::vector<TwoParticleModel>{
      {{0.0024, 0.0034, 0.0025}, {0.0034, 0.0034, 0.0015}, 0.219, 0.123, 0.082,
       "ODA + LBFGS"},
      {{0.0002, 0.0013, 0.0029}, {0.0017, 0.0030, 0.0014}, 0.282, 0.214, 0.123,
       "ODA + LBFGS"}})
    check_two_particle_refinement(model);
  std::printf("Curvature probe against a rotated basis\n");
  check_rotated_basis_probe();
  std::printf("A/EDIIS weights in the simplex\n");
  check_aediis_simplex();
  std::printf("LCIIS scale and precision\n");
  check_lciis<double>(1e-11, "double", 2);
  check_lciis_threshold_floor();
  std::printf("Derived caches after a history rollback\n");
  check_cache_after_history_rollback();

  if(ooo_test::failures) {
    std::printf("%d check(s) failed\n", ooo_test::failures);
    return 1;
  }
  std::printf("All checks passed\n");
  return 0;
}
