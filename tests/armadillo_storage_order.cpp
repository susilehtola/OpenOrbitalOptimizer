/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// The Armadillo shim passes buffers, not elements: to_eigen maps an
// arma::Mat's memory straight into a Matrix, and to_arma hands a
// Matrix's memory straight back. Armadillo is column-major, so both
// conversions are correct only while Matrix is too.
//
// This translation unit is built with -DEIGEN_DEFAULT_TO_ROW_MAJOR,
// which is what a consumer gets by defining it before including any
// Eigen header. Nothing here fails to compile if the storage order
// moves -- the matrices come back transposed instead -- so the check
// has to be made on the values at runtime.
//
// Note that a round trip is not enough: arma -> Eigen -> arma
// transposes twice and the error cancels. The one-way conversion is
// what has to be checked.

#include <openorbitaloptimizer/armadillo_compat.hpp>

#include <cstdio>

namespace {

int failures = 0;

#define REQUIRE(cond)                                                   \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

template <class T>
void check_matrix_orientation(const char * label) {
  // Non-square and non-symmetric, so a transposition cannot hide in it.
  const arma::uword rows = 3, cols = 4;
  arma::Mat<T> A(rows, cols);
  for (arma::uword r = 0; r < rows; ++r)
    for (arma::uword c = 0; c < cols; ++c)
      A(r, c) = T(10.0 * double(r) + double(c));

  const auto E = OpenOrbitalOptimizer::Armadillo::to_eigen(A);
  REQUIRE(E.rows() == (OpenOrbitalOptimizer::Index) rows);
  REQUIRE(E.cols() == (OpenOrbitalOptimizer::Index) cols);
  int mismatches = 0;
  for (arma::uword r = 0; r < rows; ++r)
    for (arma::uword c = 0; c < cols; ++c)
      if (E((OpenOrbitalOptimizer::Index) r,
            (OpenOrbitalOptimizer::Index) c) != A(r, c))
        ++mismatches;
  std::printf("  %-16s arma -> eigen mismatches = %d, E(0,1) = %.1f"
              " (transposed would be 10.0)\n",
              label, mismatches, (double) std::real(E(0, 1)));
  REQUIRE(mismatches == 0);

  // And back the other way, against an Eigen matrix built element-wise
  // so the comparison does not depend on the first conversion.
  OpenOrbitalOptimizer::Matrix<T> F((OpenOrbitalOptimizer::Index) rows,
                                    (OpenOrbitalOptimizer::Index) cols);
  for (OpenOrbitalOptimizer::Index r = 0; r < F.rows(); ++r)
    for (OpenOrbitalOptimizer::Index c = 0; c < F.cols(); ++c)
      F(r, c) = T(10.0 * double(r) + double(c));
  const arma::Mat<T> G = OpenOrbitalOptimizer::Armadillo::to_arma(F);
  REQUIRE(G.n_rows == rows);
  REQUIRE(G.n_cols == cols);
  int back = 0;
  for (arma::uword r = 0; r < rows; ++r)
    for (arma::uword c = 0; c < cols; ++c)
      if (G(r, c) != F((OpenOrbitalOptimizer::Index) r,
                       (OpenOrbitalOptimizer::Index) c))
        ++back;
  std::printf("  %-16s eigen -> arma mismatches = %d\n", label, back);
  REQUIRE(back == 0);
}

} // namespace

int main() {
  std::printf("Running Armadillo shim storage-order checks\n");
  check_matrix_orientation<double>("double");
  check_matrix_orientation<float>("float");
  check_matrix_orientation<std::complex<double>>("complex<double>");
  if (failures) {
    std::printf("%d Armadillo storage-order check(s) failed\n", failures);
    return 1;
  }
  std::printf("All Armadillo storage-order checks passed\n");
  return 0;
}
