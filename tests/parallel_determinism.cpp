/*
 *                This Source Code Form is subject to the
 *                terms of the Mozilla Public License, v. 2.0.
 *                If a copy of the MPL was not distributed with this
 *                file, You can obtain one at
 *                http://mozilla.org/MPL/2.0/.
 *
 *           Copyright (c) 2025 Susi Lehtola
 */

// Verifies that the #ifdef _OPENMP block-level parallel loops in SCFSolver
// execute in parallel without data races and produce bit-identical results
// against a single-threaded run across real and complex solvers, multiple
// symmetry blocks, multiple particle types, and all major step kinds
// (DIIS, ODA, CG, LBFGS, ARH, and L^inf DIIS residual projection).

#ifndef _OPENMP
#error "tests/parallel_determinism.cpp must be compiled with OpenMP enabled"
#endif

#include <openorbitaloptimizer/scfsolver.hpp>

#include <omp.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using OpenOrbitalOptimizer::DensityMatrix;
using OpenOrbitalOptimizer::FockBuilder;
using OpenOrbitalOptimizer::FockBuilderReturn;
using OpenOrbitalOptimizer::FockMatrix;
using OpenOrbitalOptimizer::Index;
using OpenOrbitalOptimizer::IndexVector;
using OpenOrbitalOptimizer::Matrix;
using OpenOrbitalOptimizer::OrbitalOccupations;
using OpenOrbitalOptimizer::Orbitals;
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

// Literal bit-exact comparison (intentionally distinguishes -0.0 from +0.0
// and distinct NaN payloads) to pin strict bit-reproducibility across threads.
template <typename T>
bool bit_equal(const T & a, const T & b) {
  return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <typename Torb>
struct RunResult {
  double energy = 0.0;
  double grad = 0.0;
  int fock_evals = 0;
  bool converged = false;
  Orbitals<Torb> orbs;
  OrbitalOccupations<double> occs;
};

template <typename Torb>
RunResult<Torb> run_coupled_multiblock(int nthreads,
                                       const std::string & methods,
                                       const std::string & error_norm) {
  omp_set_num_threads(nthreads);
  // Keep Eigen's own internal GEMM paralleliser single-threaded so this test
  // isolates SCFSolver's #pragma omp parallel for loops; Eigen's internal
  // multi-threaded GEMM alters accumulation order across thread counts outside
  // parallel regions.
  Eigen::setNbThreads(1);

  // Two particle types x four symmetry blocks = 8 independent blocks so every
  // OpenMP block loop runs with nblocks > 1 across threads.
  const size_t nblocks_per_type = 4;
  const size_t nblocks = 2 * nblocks_per_type;
  const Index N = 16;

  IndexVector bpp(2);
  bpp << static_cast<Index>(nblocks_per_type),
         static_cast<Index>(nblocks_per_type);

  Vector<double> maxocc(nblocks);
  for (size_t b = 0; b < nblocks; ++b)
    maxocc(static_cast<Index>(b)) = 2.0;

  Vector<double> nparticles(2);
  nparticles << 10.0, 8.0;

  std::vector<Matrix<Torb>> h(nblocks);
  std::vector<std::string> desc(nblocks);
  for (size_t b = 0; b < nblocks; ++b) {
    desc[b] = "b" + std::to_string(b);
    h[b] = Matrix<Torb>::Zero(N, N);
    for (Index i = 0; i < N; ++i) {
      h[b](i, i) = Torb(-4.0 + 0.65 * double(i) + 0.17 * double(b));
      for (Index j = i + 1; j < N; ++j) {
        const double mag = -0.20 / double(1 + (j - i) + static_cast<Index>(b));
        if constexpr (Eigen::NumTraits<Torb>::IsComplex) {
          const double phase = 0.2 * double((i + 2 * j + static_cast<Index>(b)) % 5);
          const Torb val(mag * std::cos(phase), mag * std::sin(phase));
          h[b](i, j) = val;
          h[b](j, i) = std::conj(val);
        } else {
          h[b](i, j) = mag;
          h[b](j, i) = mag;
        }
      }
    }
  }

  // Deterministic serial Fock builder coupling all blocks through a shared
  // site density so energy and Fock depend on every block and both particle
  // types.
  FockBuilder<Torb, double> fb =
      [h, nblocks, N](const DensityMatrix<Torb, double> & dm) {
        Vector<double> rho = Vector<double>::Zero(N);
        std::vector<Matrix<Torb>> D(nblocks);
        for (size_t b = 0; b < nblocks; ++b) {
          D[b] = dm.first[b] * dm.second[b].asDiagonal() * dm.first[b].adjoint();
          for (Index p = 0; p < N; ++p)
            rho(p) += std::real(D[b](p, p));
        }
        double energy = 0.04 * rho.squaredNorm();
        FockMatrix<Torb> F(nblocks);
        for (size_t b = 0; b < nblocks; ++b) {
          energy += std::real((h[b] * D[b]).trace());
          F[b] = h[b];
          for (Index p = 0; p < N; ++p) {
            const double dpp = std::real(D[b](p, p));
            energy += 0.03 * dpp * dpp;
            F[b](p, p) += Torb(0.08 * rho(p) + 0.06 * dpp);
          }
        }
        return FockBuilderReturn<Torb, double>{energy, std::move(F)};
      };

  SCFSolver<Torb, double> solver(bpp, maxocc, nparticles, fb, desc);
  solver.set(std::string("verbosity"), 0);
  solver.set(std::string("methods"), methods);
  solver.set(std::string("error_norm"), error_norm);
  solver.set(std::string("maximum_iterations"), 200);
  FockMatrix<Torb> guess(nblocks);
  for (size_t b = 0; b < nblocks; ++b) {
    guess[b] = h[b];
    for (Index i = 0; i < N; ++i)
      guess[b](i, i) += Torb(0.25 * std::sin(double(i + 1) + 0.5 * double(b)));
  }

  solver.initialize_with_fock(guess);
  solver.run();

  RunResult<Torb> res;
  res.energy = solver.get_energy();
  res.grad = solver.diis_error_norm();
  res.fock_evals = solver.get_int("number_of_fock_evaluations");
  res.converged = solver.converged();
  res.orbs = solver.get_orbitals();
  res.occs = solver.get_orbital_occupations();
  return res;
}

template <typename Torb>
void check_bit_identical(const char * label,
                         int parallel_threads,
                         const std::string & methods,
                         const std::string & error_norm) {
  const auto serial = run_coupled_multiblock<Torb>(1, methods, error_norm);
  const auto parallel =
      run_coupled_multiblock<Torb>(parallel_threads, methods, error_norm);

  REQUIRE(serial.converged);
  REQUIRE(parallel.converged);
  REQUIRE(serial.fock_evals == parallel.fock_evals);
  REQUIRE(bit_equal(serial.energy, parallel.energy));
  REQUIRE(bit_equal(serial.grad, parallel.grad));
  REQUIRE(serial.occs.size() == parallel.occs.size());
  REQUIRE(serial.orbs.size() == parallel.orbs.size());

  for (size_t b = 0; b < serial.occs.size(); ++b) {
    REQUIRE(serial.occs[b].size() == parallel.occs[b].size());
    for (Index k = 0; k < serial.occs[b].size(); ++k)
      REQUIRE(bit_equal(serial.occs[b](k), parallel.occs[b](k)));

    REQUIRE(serial.orbs[b].rows() == parallel.orbs[b].rows());
    REQUIRE(serial.orbs[b].cols() == parallel.orbs[b].cols());
    for (Index c = 0; c < serial.orbs[b].cols(); ++c)
      for (Index r = 0; r < serial.orbs[b].rows(); ++r)
        REQUIRE(bit_equal(serial.orbs[b](r, c), parallel.orbs[b](r, c)));
  }

  std::printf("  %-8s [%-18s, norm=%-3s]: E=% .12f  evals=%3d  bit-identical (1t vs %dt)\n",
              label, methods.c_str(), error_norm.c_str(),
              parallel.energy, parallel.fock_evals, parallel_threads);
}

}  // namespace

int main() {
  // Let OMP_NUM_THREADS / runtime limits decide the parallel thread count
  // rather than forcing a fixed number that can fail on 2-core runners or
  // under OMP_THREAD_LIMIT / cgroup quotas.
  int parallel_threads = 0;
#pragma omp parallel
  {
#pragma omp single
    parallel_threads = omp_get_num_threads();
  }
  std::printf("OpenMP parallel determinism test (parallel_threads=%d)\n",
              parallel_threads);
  if (parallel_threads < 2) {
    std::printf("Skipping parallel comparison: OpenMP runtime provided only %d thread\n",
                parallel_threads);
    return 0;
  }

  check_bit_identical<double>("real", parallel_threads, "DIIS + ODA + LBFGS", "rms");
  check_bit_identical<double>("real", parallel_threads, "DIIS + ODA + LBFGS", "inf");
  check_bit_identical<double>("real", parallel_threads, "ODA + CG", "rms");
  check_bit_identical<double>("real", parallel_threads, "ODA + ARH", "rms");

  check_bit_identical<std::complex<double>>("complex", parallel_threads, "DIIS + ODA + LBFGS", "rms");
  check_bit_identical<std::complex<double>>("complex", parallel_threads, "ODA + LBFGS", "rms");

  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("All OpenMP parallel determinism checks passed\n");
  return 0;
}
