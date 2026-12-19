/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Verifies that SCFSolver::fixed_number_of_particles_per_block() pins
// the electron count of every symmetry block throughout the SCF, across
// DIIS, ODA, orbital-rotation steps, and post-convergence checks, while
// preserving within-block Aufbau filling and within-block degenerate
// cluster handling.

#include <openorbitaloptimizer/scfsolver.hpp>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::FockMatrix;
using OpenOrbitalOptimizer::Index;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::Matrix;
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

// Multi-block model mirroring an excited non-Aufbau atomic configuration:
//   alpha blocks: m=0 (2 electrons), m=+1 (0), m=-1 (0), m=+2 (1)
//   beta  block:  m=0 (1 electron)
//
// Blocks m=+1 and m=-1 have their lowest eigenvalues below m=+2 and
// near-degenerate with the third eigenvalue of m=0 (within
// optimal_damping_degeneracy_threshold_ = 1e-2). Without fixed block
// counts, both ODA and the post-convergence Aufbau cleanup move the
// alpha electron out of m=+2 into m=+1/m=-1 and lower the energy.
struct ExcitedModel {
  static constexpr Index N = 6;
  std::vector<Matrix<double>> h;
  std::vector<std::string> desc;
  double u = 0.25;

  ExcitedModel() {
    desc = {"a:m=0", "a:m=+1", "a:m=-1", "a:m=+2", "b:m=0"};
    h.resize(5, Matrix<double>::Zero(N, N));

    // a:m=0: two bound levels, then a level near -0.115
    const double d0[N] = {-2.6, -1.4, -0.115, 0.5, 1.2, 2.0};
    // a:m=+1 and a:m=-1: lowest levels shifted by u*rho(0) ~ +0.75 land near
    // -0.15 and -0.145, below both a:m=0#2 and a:m=+2#0 and within the
    // degeneracy window of each other, triggering Aufbau cleanup after DIIS.
    const double d1[N] = {-0.90, 0.45, 1.1, 1.8, 2.5, 3.2};
    const double d2[N] = {-0.895, 0.48, 1.15, 1.85, 2.55, 3.25};
    // a:m=+2: lowest level well above m=+-1 so occupying it is non-Aufbau
    const double d3[N] = {0.25, 0.95, 1.6, 2.3, 3.0, 3.7};
    // b:m=0: one bound level
    const double d4[N] = {-2.2, 0.3, 1.0, 1.7, 2.4, 3.1};

    const double * diags[5] = {d0, d1, d2, d3, d4};
    for (size_t b = 0; b < 5; ++b) {
      for (Index i = 0; i < N; ++i) {
        h[b](i, i) = diags[b][i];
        if (i + 1 < N) {
          const double hop = -0.06 / double(1 + i);
          h[b](i, i + 1) = hop;
          h[b](i + 1, i) = hop;
        }
      }
    }
  }

  FockBuilder<double, double> make_fock_builder(
      const std::vector<size_t> & active_blocks) const {
    std::vector<Matrix<double>> h_sub;
    for (size_t idx : active_blocks) h_sub.push_back(h[idx]);
    const double u_val = u;
    return [h_sub, u_val](const DensityMatrix<double, double> & dm) {
      const size_t nb = h_sub.size();
      Vector<double> rho = Vector<double>::Zero(N);
      std::vector<Matrix<double>> D(nb);
      for (size_t b = 0; b < nb; ++b) {
        D[b] = dm.first[b] * dm.second[b].asDiagonal() * dm.first[b].transpose();
        for (Index p = 0; p < N; ++p) rho(p) += D[b](p, p);
      }
      double energy = 0.5 * u_val * rho.squaredNorm();
      FockMatrix<double> F(nb);
      for (size_t b = 0; b < nb; ++b) {
        energy += (h_sub[b] * D[b]).trace();
        F[b] = h_sub[b];
        for (Index p = 0; p < N; ++p) F[b](p, p) += u_val * rho(p);
      }
      return FockBuilderReturn<double, double>{energy, std::move(F)};
    };
  }

  FockMatrix<double> make_guess(const std::vector<size_t> & active_blocks) const {
    FockMatrix<double> g;
    for (size_t idx : active_blocks) {
      Matrix<double> f = h[idx];
      for (Index i = 0; i < N; ++i) f(i, i) += 0.15 * std::sin(double(i + 1));
      g.push_back(std::move(f));
    }
    return g;
  }

  // Exact reference energy for the pinned configuration, obtained by
  // placing each occupied block in its own particle type so no charge
  // transfer between blocks is structurally possible.
  double reference_pinned_energy() const {
    const std::vector<size_t> active = {0, 3, 4};  // a:m=0, a:m=+2, b:m=0
    IndexVector bpp(3);
    bpp << 1, 1, 1;
    Vector<double> maxocc(3);
    maxocc << 1.0, 1.0, 1.0;
    Vector<double> npart(3);
    npart << 2.0, 1.0, 1.0;
    SCFSolver<double, double> ref(bpp, maxocc, npart, make_fock_builder(active),
                                  {"a:m=0", "a:m=+2", "b:m=0"});
    ref.set(std::string("verbosity"), 0);
    ref.set(std::string("maximum_iterations"), 200);
    ref.initialize_with_fock(make_guess(active));
    ref.run();
    REQUIRE(ref.converged());
    return ref.get_energy();
  }
};

void check_fixed_counts_run(const ExcitedModel & model,
                            double ref_energy,
                            const std::string & methods) {
  const std::vector<size_t> all_blocks = {0, 1, 2, 3, 4};
  IndexVector bpp(2);
  bpp << 4, 1;
  Vector<double> maxocc = Vector<double>::Ones(5);
  Vector<double> npart(2);
  npart << 3.0, 1.0;
  Vector<double> fixed(5);
  fixed << 2.0, 0.0, 0.0, 1.0, 1.0;

  SCFSolver<double, double> s(bpp, maxocc, npart,
                              model.make_fock_builder(all_blocks), model.desc);
  s.fixed_number_of_particles_per_block(fixed);
  s.set(std::string("methods"), methods);
  s.set(std::string("maximum_iterations"), 200);

  bool saw_cleanup_run = false;
  bool saw_cleanup_skip = false;
  s.logger([&](int /*level*/, const std::string & msg) {
    if (msg.find("Aufbau cleanup: choosing occupations") != std::string::npos)
      saw_cleanup_run = true;
    if (msg.find("Aufbau cleanup skipped") != std::string::npos)
      saw_cleanup_skip = true;
  });
  s.set(std::string("verbosity"), 5);
  s.initialize_with_fock(model.make_guess(all_blocks));
  s.run();

  REQUIRE(s.converged());
  REQUIRE(!saw_cleanup_run);
  REQUIRE(saw_cleanup_skip);
  REQUIRE(std::abs(s.get_energy() - ref_energy) <= 1e-10);
  REQUIRE(s.particle_number_error() <= 1e-10);
  REQUIRE(s.get_real("aufbau_error") <= 1e-10);
  REQUIRE(s.get_real("fermi_level_error") <= 1e-10);

  const auto occs = s.get_orbital_occupations();
  for (size_t b = 0; b < 5; ++b) {
    const double sum = occs[b].sum();
    REQUIRE(std::abs(sum - fixed(Index(b))) <= 1e-10);
  }
  std::printf("  fixed counts [%-18s]: E = % .10f (ref % .10f)  aufbau = %.2e  fermi = %.2e\n",
              methods.c_str(), s.get_energy(), ref_energy,
              s.get_real("aufbau_error"), s.get_real("fermi_level_error"));
}

// Control: without fixed_number_of_particles_per_block, the solver moves
// charge into the lower-energy m=+1/m=-1 blocks and beats ref_energy.
void check_unpinned_control(const ExcitedModel & model, double ref_energy) {
  const std::vector<size_t> all_blocks = {0, 1, 2, 3, 4};
  IndexVector bpp(2);
  bpp << 4, 1;
  Vector<double> maxocc = Vector<double>::Ones(5);
  Vector<double> npart(2);
  npart << 3.0, 1.0;

  SCFSolver<double, double> s(bpp, maxocc, npart,
                              model.make_fock_builder(all_blocks), model.desc);
  s.set(std::string("verbosity"), 0);
  s.set(std::string("maximum_iterations"), 200);
  s.initialize_with_fock(model.make_guess(all_blocks));
  s.run();

  REQUIRE(s.converged());
  REQUIRE(s.get_energy() < ref_energy - 0.1);
  const auto occs = s.get_orbital_occupations();
  REQUIRE(occs[3].sum() < 0.5);
  std::printf("  unpinned control                 : E = % .10f  m=+2 count = %.4f\n",
              s.get_energy(), occs[3].sum());
}

// Intra-block degenerate cluster with fixed per-block counts:
// block 0 has a 3-fold near-degenerate frontier sharing 2 particles;
// block 1 has a lower-energy orbital pinned to 0 particles.
// The run must keep block 1 empty while optimising inside block 0.
//
// Run across the rotation steps, and with the joint ARH occupation step
// both on and off. The joint step conserves particles per particle type
// rather than per block, so left ungated it pays for filling block 1 by
// emptying block 0 -- which lowers the energy below the pinned answer
// and is exactly what the pinning forbids.
void check_intrablock_degeneracy_with_fixed_counts(const std::string & methods,
                                                   int joint_occupations) {
  const Index n0 = 4;
  const Index n1 = 3;
  Matrix<double> h0 = Matrix<double>::Zero(n0, n0);
  for (Index p = 0; p < n0; ++p)
    for (Index q = 0; q < n0; ++q)
      if (p != q) h0(p, q) = -1.0;
  for (Index p = 1; p < n0; ++p) h0(p, p) = 1e-3 * double(p);

  // Block 1 sits well below block 0's frontier so global Aufbau would fill it.
  Matrix<double> h1 = Matrix<double>::Zero(n1, n1);
  h1(0, 0) = -5.0;
  h1(1, 1) = -4.0;
  h1(2, 2) = 1.0;
  h1(0, 1) = h1(1, 0) = -0.1;

  const double u = 0.3;
  FockBuilder<double, double> fb =
      [h0, h1, u](const DensityMatrix<double, double> & dm) {
        Matrix<double> D0 = dm.first[0] * dm.second[0].asDiagonal() * dm.first[0].transpose();
        Matrix<double> D1 = dm.first[1] * dm.second[1].asDiagonal() * dm.first[1].transpose();
        double e = (h0 * D0).trace() + (h1 * D1).trace();
        Matrix<double> F0 = h0;
        Matrix<double> F1 = h1;
        for (Index p = 0; p < D0.rows(); ++p) {
          e += 0.5 * u * D0(p, p) * D0(p, p);
          F0(p, p) += u * D0(p, p);
        }
        for (Index p = 0; p < D1.rows(); ++p) {
          e += 0.5 * u * D1(p, p) * D1(p, p);
          F1(p, p) += u * D1(p, p);
        }
        return FockBuilderReturn<double, double>{e, {F0, F1}};
      };

  IndexVector bpp(1);
  bpp << 2;
  Vector<double> maxocc(2);
  maxocc << 1.0, 1.0;
  Vector<double> npart(1);
  npart << 2.0;
  Vector<double> fixed(2);
  fixed << 2.0, 0.0;

  SCFSolver<double, double> s(bpp, maxocc, npart, fb, {"deg", "empty_low"});
  s.fixed_number_of_particles_per_block(fixed);
  s.set(std::string("verbosity"), 0);
  s.set(std::string("methods"), methods);
  s.set(std::string("arh_joint_occupations"), joint_occupations);
  s.set(std::string("maximum_iterations"), 200);
  FockMatrix<double> guess = {h0, h1};
  s.initialize_with_fock(guess);
  s.run();

  const auto occs = s.get_orbital_occupations();
  REQUIRE(std::abs(occs[0].sum() - 2.0) <= 1e-10);
  REQUIRE(std::abs(occs[1].sum() - 0.0) <= 1e-10);
  REQUIRE(s.particle_number_error() <= 1e-10);
  REQUIRE(s.get_real("aufbau_error") <= s.get_real("aufbau_convergence_threshold"));
  // The pinned optimum. Dropping below it means charge crossed a block
  // boundary the pinning closed, which the count checks above catch
  // only while the leak is larger than their tolerance.
  REQUIRE(s.get_energy() >= -1.8470083334);
  std::printf("  intra-block degeneracy [%-18s joint=%d]: E = % .10f"
              "  counts = [%.4f, %.4f]\n",
              methods.c_str(), joint_occupations, s.get_energy(),
              occs[0].sum(), occs[1].sum());
}

// Verify that aufbau_error() and fermi_level_error() still detect an
// intra-block inversion when fixed counts are active (not stubbed to 0).
void check_intrablock_inversion_detected() {
  Matrix<double> h0 = Matrix<double>::Zero(3, 3);
  h0(0, 0) = -2.0;
  h0(1, 1) = -0.5;
  h0(2, 2) = 1.0;
  Matrix<double> h1 = Matrix<double>::Zero(2, 2);
  h1(0, 0) = -3.0;
  h1(1, 1) = 1.0;

  FockBuilder<double, double> fb =
      [h0, h1](const DensityMatrix<double, double> & dm) {
        Matrix<double> D0 = dm.first[0] * dm.second[0].asDiagonal() * dm.first[0].transpose();
        Matrix<double> D1 = dm.first[1] * dm.second[1].asDiagonal() * dm.first[1].transpose();
        double e = (h0 * D0).trace() + (h1 * D1).trace();
        return FockBuilderReturn<double, double>{e, {h0, h1}};
      };

  IndexVector bpp(1);
  bpp << 2;
  Vector<double> maxocc(2);
  maxocc << 1.0, 1.0;
  Vector<double> npart(1);
  npart << 1.0;
  Vector<double> fixed(2);
  fixed << 1.0, 0.0;

  SCFSolver<double, double> s(bpp, maxocc, npart, fb, {"b0", "b1"});
  s.fixed_number_of_particles_per_block(fixed);
  s.set(std::string("verbosity"), 0);

  // Occupy orbital 1 (-0.5) instead of orbital 0 (-2.0) in block 0, while
  // keeping block 1 empty (respecting fixed counts [1, 0]).
  std::vector<Matrix<double>> C = {Matrix<double>::Identity(3, 3),
                                   Matrix<double>::Identity(2, 2)};
  std::vector<Vector<double>> occ(2);
  occ[0] = Vector<double>(3);
  occ[0] << 0.0, 1.0, 0.0;
  occ[1] = Vector<double>::Zero(2);
  s.initialize_with_orbitals(C, occ);

  REQUIRE(std::abs(s.get_real("aufbau_error") - 1.0) <= 1e-10);
  REQUIRE(std::abs(s.get_real("fermi_level_error") - 1.5) <= 1e-10);
  std::printf("  intra-block inversion diagnostic : aufbau = %.4f  fermi = %.4f\n",
              s.get_real("aufbau_error"), s.get_real("fermi_level_error"));
}

}  // namespace

int main() {
  std::printf("Running fixed_block_counts checks\n");
  ExcitedModel model;
  const double ref_energy = model.reference_pinned_energy();
  std::printf("  reference pinned energy          : E = % .10f\n", ref_energy);

  check_unpinned_control(model, ref_energy);
  check_fixed_counts_run(model, ref_energy, "DIIS + ODA + LBFGS");
  check_fixed_counts_run(model, ref_energy, "ODA + LBFGS");
  check_fixed_counts_run(model, ref_energy, "ODA");
  check_fixed_counts_run(model, ref_energy, "ODA + ARH");
  check_fixed_counts_run(model, ref_energy, "DIIS + ODA + ARH");
  check_intrablock_degeneracy_with_fixed_counts("ODA + LBFGS", 1);
  check_intrablock_degeneracy_with_fixed_counts("ODA + ARH", 0);
  check_intrablock_degeneracy_with_fixed_counts("ODA + ARH", 1);
  check_intrablock_degeneracy_with_fixed_counts("DIIS + ODA + ARH", 0);
  check_intrablock_degeneracy_with_fixed_counts("DIIS + ODA + ARH", 1);
  check_intrablock_inversion_detected();

  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("All fixed_block_counts checks passed\n");
  return 0;
}
