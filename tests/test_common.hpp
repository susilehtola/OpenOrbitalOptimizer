/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#ifndef OPENORBITALOPTIMIZER_TEST_COMMON_HPP
#define OPENORBITALOPTIMIZER_TEST_COMMON_HPP

// Shared check macro for the standalone tests. Each of them used to
// carry its own copy, which drifted: one printed a colon where the
// others printed two spaces.
//
// The tests report by counting failures and returning non-zero at the
// end rather than aborting on the first one, so that a run shows every
// check that broke instead of only the earliest.

#include <cstdio>

namespace ooo_test {
  /// Checks that did not hold, counted across the translation unit.
  inline int failures = 0;
}

#define REQUIRE(cond)                                                   \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
      ++ooo_test::failures;                                             \
    }                                                                   \
  } while (0)

#endif // OPENORBITALOPTIMIZER_TEST_COMMON_HPP
