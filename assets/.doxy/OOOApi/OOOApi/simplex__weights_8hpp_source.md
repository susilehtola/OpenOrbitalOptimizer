

# File simplex\_weights.hpp

[**File List**](files.md) **>** [**openorbitaloptimizer**](dir_3072c93c56dfbbd2cb4eee0809487533.md) **>** [**simplex\_weights.hpp**](simplex__weights_8hpp.md)

[Go to the documentation of this file](simplex__weights_8hpp.md)


```C++
/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#ifndef OPENORBITALOPTIMIZER_SIMPLEX_WEIGHTS_HPP
#define OPENORBITALOPTIMIZER_SIMPLEX_WEIGHTS_HPP

#include "polytope_qp.hpp"
#include "types.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace OpenOrbitalOptimizer {
  namespace HelperRoutines {

  template <class Tbase>
  Vector<Tbase> aediis_weights(const Vector<Tbase> & b,
                               const Matrix<Tbase> & A) {
    const Index n = b.size();
    if(n <= 1) return Vector<Tbase>::Ones(n);

    // Only differences of b matter. If b holds total energies, they lose
    // digits in sums with the much smaller elements of A. The differences
    // are stored first, as some compilers reorder longer sums.
    Vector<Tbase> db(n);
    for(Index i = 0; i < n; i++)
      db(i) = b(i) - b(0);

    Vector<Tbase> best;
    Tbase best_value = 0;
    for(Index k = 0; k < n; k++) {
      // The other weights, lambda, in terms of the full vector
      std::vector<Index> others;
      for(Index i = 0; i < n; i++)
        if(i != k) others.push_back(i);
      Matrix<Tbase> H(n - 1, n - 1);
      Vector<Tbase> g(n - 1);
      for(Index i = 0; i < n - 1; i++) {
        const Index p = others[i];
        g(i) = (db(p) - db(k)) + (A(p, k) - A(k, k));
        for(Index j = 0; j < n - 1; j++) {
          const Index q = others[j];
          H(i, j) = (A(p, q) - A(p, k)) - (A(k, q) - A(k, k));
        }
      }
      const Tbase start = db(k) + A(k, k) / Tbase(2);
      const auto [lambda, value] = solve_polytope_qp<Tbase>(
          H, g, start, {size_t(0)}, {size_t(n - 1)});
      if(best.size() == 0 || value < best_value) {
        best_value = value;
        best = Vector<Tbase>::Zero(n);
        for(Index i = 0; i < n - 1; i++)
          best(others[i]) = std::max(Tbase(0), lambda(i));
        best(k) = std::max(Tbase(0), Tbase(1) - best.sum());
      }
    }
    return best / best.sum();
  }
  } // namespace HelperRoutines
} // namespace OpenOrbitalOptimizer

#endif // OPENORBITALOPTIMIZER_SIMPLEX_WEIGHTS_HPP
```


