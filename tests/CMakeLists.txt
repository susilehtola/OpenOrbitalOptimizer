# Only the atomic driver needs a functional library, a quadrature grid
# and a JSON parser. Requiring them here instead made the whole test
# directory fail to configure without them, unit tests that depend on
# nothing but Eigen included -- so a reader who wanted to check one
# solver routine had to compile it by hand.
find_package(Libxc CONFIG QUIET)
find_package(IntegratorXX CONFIG QUIET)
find_package(nlohmann_json CONFIG QUIET)
if (Libxc_FOUND AND IntegratorXX_FOUND AND nlohmann_json_FOUND)
  set(OPENORBOPT_ATOMTEST_DEPS ON)
else()
  set(OPENORBOPT_ATOMTEST_DEPS OFF)
  message(STATUS
    "Skipping the atomic driver tests: need Libxc, IntegratorXX and "
    "nlohmann_json. The solver tests below do not use them.")
endif()

# Optional OpenMP support for tests. Defaults OFF so the library stays pure
# header-only Eigen unless requested, while the dedicated parallel-determinism
# unit test below still builds and runs automatically whenever OpenMP is found.
if (OpenOrbitalOptimizer_USE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
else()
  find_package(OpenMP QUIET COMPONENTS CXX)
endif()

function(openorbopt_apply_test_options target)
  if (OpenOrbitalOptimizer_USE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  endif()
endfunction()

if (OPENORBOPT_ATOMTEST_DEPS)
  # The atom tester uses (Torb,Tbase) = (double,double)
  add_executable(
    openorbopt-atomtest
    atomtest.cpp
    )
  target_link_libraries(
    openorbopt-atomtest
    PRIVATE
      OpenOrbitalOptimizer::OpenOrbitalOptimizer
      Libxc::xc
      IntegratorXX::IntegratorXX
      nlohmann_json::nlohmann_json
    )
  openorbopt_apply_test_options(openorbopt-atomtest)
  add_test(  # Test #1
    NAME openorbopt/atomtest/build
    COMMAND "${CMAKE_COMMAND}" --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target openorbopt-atomtest
    )
  set_tests_properties(
    openorbopt/atomtest/build
    PROPERTIES
      FIXTURES_SETUP OPENORBOPT_ATOMTEST_EXEC
    )
  # On Windows, the run1/run2 tests give `Exit code 0xc0000374` = STATUS_HEAP_CORRUPTION with MinGW (Gnu) compilers. Use clang-cl instead.
  add_test(  # Test #2
    NAME openorbopt/atomtest/run1
    COMMAND $<TARGET_FILE:openorbopt-atomtest> --Z 8 --xfunc GGA_X_PBE --cfunc GGA_C_PBE --M 1 --basis "${CMAKE_CURRENT_SOURCE_DIR}/cc-pvdz.json" --reference-energy -74.9164866611 --energy-tolerance 1e-8
    )
  add_test(  # Test #3
    NAME openorbopt/atomtest/run2
    COMMAND $<TARGET_FILE:openorbopt-atomtest> --Z 8 --xfunc GGA_X_PBE --cfunc GGA_C_PBE --M 3 --basis "${CMAKE_CURRENT_SOURCE_DIR}/cc-pvdz.json" --reference-energy -74.9722875549 --energy-tolerance 1e-8
    )
  # Transition metals. These are the cases where the occupations of a
  # fractionally filled shell are free to settle anywhere along a very
  # flat valley -- iron shares its valence between 4s and 3d -- and
  # before the occupations were held to their stationarity conditions
  # the same command reproducibly gave two different answers 2e-6 Eh
  # apart, both reporting convergence. There was nothing stable to
  # assert until then, which is why they are only now in CI.
  #
  # They are run without DIIS. The extrapolation converges these cases
  # on its own and the orbital-rotation step barely runs, so a mix
  # containing it would not exercise what these tests are here for.
  #
  # Each takes three to five minutes, comparable to the instantiation
  # builds below.
  add_test(  # Test #4
    NAME openorbopt/atomtest/iron-unrestricted
    COMMAND $<TARGET_FILE:openorbopt-atomtest> --Z 26 --M 5 --xfunc GGA_X_PBE --cfunc GGA_C_PBE --basis "${CMAKE_CURRENT_SOURCE_DIR}/cc-pvdz.json" --methods "ODA + ARH" --max-gradient 1e-5 --reference-energy -1263.4350147950 --energy-tolerance 1e-7 --max-fermi-level-error 1e-5
    )
  # The restricted atom asserts its gradient explicitly rather than
  # deferring to the solver's own verdict, and is held to a tighter
  # Fermi-level residual.
  #
  # Settling the occupations perturbs the orbitals, and winning that back
  # is worth about g^2/2H -- some 1e-12 at the gradient reached here,
  # three orders under what the Fock builder reproduces. No line search
  # can pay for it, so where the gradient ends up is decided by the
  # arithmetic rather than by the algorithm, and it does not reproduce
  # between machines: 5.0e-7 and 1.1e-6 on the two kinds of core here,
  # 2.26e-6 on CI. A threshold set from the first two duly failed on the
  # third.
  #
  # 1e-5 is ten times the convergence threshold, which this case holds
  # with room to spare, while --max-fermi-level-error and
  # --reference-energy keep the physics under test. Demanding convergence
  # outright would only mean reporting the unsettled occupations instead:
  # this case used to pass with a Fermi-level error of 0.13.
  add_test(  # Test #5
    NAME openorbopt/atomtest/iron-restricted
    COMMAND $<TARGET_FILE:openorbopt-atomtest> --Z 26 --M 0 --xfunc GGA_X_PBE --cfunc GGA_C_PBE --basis "${CMAKE_CURRENT_SOURCE_DIR}/cc-pvdz.json" --methods "ODA + ARH" --max-gradient 1e-5 --reference-energy -1263.3342431303 --energy-tolerance 1e-6 --max-fermi-level-error 1e-5
    )
  set_tests_properties(
    openorbopt/atomtest/run1
    openorbopt/atomtest/run2
    openorbopt/atomtest/iron-unrestricted
    openorbopt/atomtest/iron-restricted
    PROPERTIES
      FIXTURES_REQUIRED OPENORBOPT_ATOMTEST_EXEC
    )
endif()

  # Runtime coverage of the SCFSolver settings façade: catalog
  # round-trip and unknown-key rejection.
  add_executable(
    openorbopt-settings-roundtrip
    settings_roundtrip.cpp
  )
  target_link_libraries(
    openorbopt-settings-roundtrip
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-settings-roundtrip)
  add_test(
    NAME openorbopt/settings/roundtrip
    COMMAND $<TARGET_FILE:openorbopt-settings-roundtrip>
  )

  # Aufbau cleanup on a Fermi level degenerate across more than two
  # orbitals, where the occupation polytope is not a line. The atomic
  # driver cannot reach this, its blocks holding whole l shells.
  add_executable(
    openorbopt-degenerate-occupations
    degenerate_occupations.cpp
  )
  target_link_libraries(
    openorbopt-degenerate-occupations
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-degenerate-occupations)
  add_test(
    NAME openorbopt/degenerate-occupations
    COMMAND $<TARGET_FILE:openorbopt-degenerate-occupations>
  )

  # Which entry of the history becomes the current iterate, given
  # made-up energies and gradients.
  add_executable(
    openorbopt-iterate-selection
    iterate_selection.cpp
  )
  target_link_libraries(
    openorbopt-iterate-selection
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-iterate-selection)
  add_test(
    NAME openorbopt/iterate-selection
    COMMAND $<TARGET_FILE:openorbopt-iterate-selection>
  )

  add_executable(
    openorbopt-rotation-history
    rotation_history.cpp
  )
  target_link_libraries(
    openorbopt-rotation-history
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-rotation-history)
  add_test(
    NAME openorbopt/rotation-history
    COMMAND $<TARGET_FILE:openorbopt-rotation-history>
  )

  # The two places the solver decides which orbitals hold the particles:
  # the Aufbau filling built from a set of orbital energies, and the
  # search over per-block particle counts. Both are reached with
  # caller-supplied orbitals, in whatever order the caller stored them.
  add_executable(
    openorbopt-configuration-search-and-filling
    configuration_search_and_filling.cpp
  )
  target_link_libraries(
    openorbopt-configuration-search-and-filling
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-configuration-search-and-filling)
  add_test(
    NAME openorbopt/configuration-search-and-filling
    COMMAND $<TARGET_FILE:openorbopt-configuration-search-and-filling>
  )

  # Kernel unit tests. These include a single stateless header rather
  # than the solver, so they are cheap to compile and can check the
  # routine directly instead of inferring it from a whole SCF run.
  add_executable(
    openorbopt-unit-polytope-qp
    unit_polytope_qp.cpp
  )
  target_link_libraries(
    openorbopt-unit-polytope-qp
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-unit-polytope-qp)
  add_test(
    NAME openorbopt/unit/polytope-qp
    COMMAND $<TARGET_FILE:openorbopt-unit-polytope-qp>
  )

  add_executable(
    openorbopt-unit-simplex-weights
    unit_simplex_weights.cpp
  )
  target_link_libraries(
    openorbopt-unit-simplex-weights
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-unit-simplex-weights)
  add_test(
    NAME openorbopt/unit/simplex-weights
    COMMAND $<TARGET_FILE:openorbopt-unit-simplex-weights>
  )

  add_executable(
    openorbopt-unit-skeletons
    unit_skeletons.cpp
  )
  target_link_libraries(
    openorbopt-unit-skeletons
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-unit-skeletons)
  add_test(
    NAME openorbopt/unit/skeletons
    COMMAND $<TARGET_FILE:openorbopt-unit-skeletons>
  )

  add_executable(
    openorbopt-unit-occupation-newton
    unit_occupation_newton.cpp
  )
  target_link_libraries(
    openorbopt-unit-occupation-newton
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-unit-occupation-newton)
  add_test(
    NAME openorbopt/unit/occupation-newton
    COMMAND $<TARGET_FILE:openorbopt-unit-occupation-newton>
  )

  add_executable(
    openorbopt-unit-cubic-polynomial
    unit_cubic_polynomial.cpp
  )
  target_link_libraries(
    openorbopt-unit-cubic-polynomial
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-unit-cubic-polynomial)
  add_test(
    NAME openorbopt/unit/cubic-polynomial
    COMMAND $<TARGET_FILE:openorbopt-unit-cubic-polynomial>
  )

  # Contracts the solver can only break through the caller: the
  # occupation vectors it hands the Fock builder, and the Fock count it
  # reports against the builds it asked for.
  add_executable(
    openorbopt-occupation-probe-bounds
    occupation_probe_bounds.cpp
  )
  target_link_libraries(
    openorbopt-occupation-probe-bounds
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-occupation-probe-bounds)
  add_test(
    NAME openorbopt/occupation-probe-bounds
    COMMAND $<TARGET_FILE:openorbopt-occupation-probe-bounds>
  )

  # Search directions and mixing weights staying inside the regions
  # they are defined on: the damping polytope under negative
  # curvature, the KKT refinement across two particle types and
  # against a rotated basis, the A/EDIIS probability simplex, and the
  # LCIIS rank test's scale.
  add_executable(
    openorbopt-polytope-and-weight-bounds
    polytope_and_weight_bounds.cpp
  )
  target_link_libraries(
    openorbopt-polytope-and-weight-bounds
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-polytope-and-weight-bounds)
  add_test(
    NAME openorbopt/polytope-and-weight-bounds
    COMMAND $<TARGET_FILE:openorbopt-polytope-and-weight-bounds>
  )

  # Convergence to the global minimum of convex energies built around a
  # known density matrix with fractional occupations.
  add_executable(
    openorbopt-fractional-minimiser
    fractional_minimiser.cpp
  )
  target_link_libraries(
    openorbopt-fractional-minimiser
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-fractional-minimiser)
  add_test(
    NAME openorbopt/fractional-minimiser
    COMMAND $<TARGET_FILE:openorbopt-fractional-minimiser>
  )

  # The model energies the tests share, and a program that compares solver
  # settings on them. The program is built so that it keeps compiling, but
  # not run.
  foreach(program IN ITEMS energies benchmark)
    add_executable(openorbopt-model-${program} model_${program}.cpp)
    target_link_libraries(
      openorbopt-model-${program}
      PRIVATE
      OpenOrbitalOptimizer::OpenOrbitalOptimizer
    )
    openorbopt_apply_test_options(openorbopt-model-${program})
  endforeach()
  add_test(
    NAME openorbopt/model-energies
    COMMAND $<TARGET_FILE:openorbopt-model-energies>
  )

  # Conventions of the ARH curvature pairs, checked against
  # numerically differentiated gradients on a model whose two particle
  # types are coupled.
  add_executable(
    openorbopt-arh-hessian
    arh_hessian.cpp
  )
  target_link_libraries(
    openorbopt-arh-hessian
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-arh-hessian)
  add_test(
    NAME openorbopt/arh-hessian
    COMMAND $<TARGET_FILE:openorbopt-arh-hessian>
  )

  # Pinning per-block particle counts via
  # fixed_number_of_particles_per_block(): verifies non-Aufbau counts
  # stay fixed across DIIS, ODA, orbital rotations, and post-convergence
  # checks while within-block Aufbau and degeneracy handling remain active.
  add_executable(
    openorbopt-fixed-block-counts
    fixed_block_counts.cpp
  )
  target_link_libraries(
    openorbopt-fixed-block-counts
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-fixed-block-counts)
  add_test(
    NAME openorbopt/fixed-block-counts
    COMMAND $<TARGET_FILE:openorbopt-fixed-block-counts>
  )

  # Unit tests for sym_eig, spectral_norm_antihermitian (including exact
  # fallback on clustered spectra), apply_expm_antihermitian_lowrank,
  # zero-GEMM diis_error_norm (including verbosity 20/30 diagnostics), and
  # large degenerate-cluster ODA.
  add_executable(
    openorbopt-lowrank-eig
    lowrank_and_eig.cpp
  )
  target_link_libraries(
    openorbopt-lowrank-eig
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-lowrank-eig)
  add_test(
    NAME openorbopt/lowrank-eig
    COMMAND $<TARGET_FILE:openorbopt-lowrank-eig>
  )

  # Dedicated test of the #ifdef _OPENMP block-level parallel loops: runs a
  # multi-block coupled SCF with 1 thread and multiple threads (inheriting
  # OMP_NUM_THREADS and runtime limits) and asserts bit-identical energies,
  # occupations, gradients, Fock counts, and orbitals.
  if (OpenMP_CXX_FOUND)
    add_executable(
      openorbopt-parallel-determinism
      parallel_determinism.cpp
    )
    target_link_libraries(
      openorbopt-parallel-determinism
      PRIVATE
      OpenOrbitalOptimizer::OpenOrbitalOptimizer
      OpenMP::OpenMP_CXX
    )
    add_test(
      NAME openorbopt/parallel-determinism
      COMMAND $<TARGET_FILE:openorbopt-parallel-determinism>
    )
  else()
    message(STATUS "Skipping OpenMP parallel determinism test: OpenMP CXX not found")
  endif()
  # Instantiations of SCFSolver<Torb, Tbase> for <float, float>,
  # <std::complex<float>, float>, and <std::complex<double>, double>.
  # The <double, double> path is exercised by the atomtest target above.
  add_executable(
    openorbopt-instantiation-float-real
    EXCLUDE_FROM_ALL
    float_real.cpp
  )
  target_link_libraries(
    openorbopt-instantiation-float-real
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-instantiation-float-real)
  add_executable(
    openorbopt-instantiation-float-complex
    EXCLUDE_FROM_ALL
    float_complex.cpp
  )
  target_link_libraries(
    openorbopt-instantiation-float-complex
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-instantiation-float-complex)
  add_executable(
    openorbopt-instantiation-double-complex
    EXCLUDE_FROM_ALL
    double_complex.cpp
  )
  target_link_libraries(
    openorbopt-instantiation-double-complex
    PRIVATE
    OpenOrbitalOptimizer::OpenOrbitalOptimizer
  )
  openorbopt_apply_test_options(openorbopt-instantiation-double-complex)
  add_test(  # Test #4
    NAME openorbopt/float-real/build
    COMMAND "${CMAKE_COMMAND}" --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target openorbopt-instantiation-float-real
  )
  add_test(  # Test #5
    NAME openorbopt/float-complex/build
    COMMAND "${CMAKE_COMMAND}" --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target openorbopt-instantiation-float-complex
  )
  add_test(  # Test #6
    NAME openorbopt/double-complex/build
    COMMAND "${CMAKE_COMMAND}" --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target openorbopt-instantiation-double-complex
  )

  # Armadillo compatibility shim (opt-in for downstream callers that still
  # carry arma::-shaped data). The core library does not link Armadillo, so
  # this target is only added when an Armadillo installation is present.
  find_package(Armadillo CONFIG QUIET)
  if (Armadillo_FOUND AND TARGET armadillo)
    add_executable(
      openorbopt-armadillo-compat
      EXCLUDE_FROM_ALL
      armadillo_compat.cpp
    )
    target_link_libraries(
      openorbopt-armadillo-compat
      PRIVATE
      OpenOrbitalOptimizer::OpenOrbitalOptimizer
      armadillo
    )
    add_test(  # Test #7
      NAME openorbopt/armadillo-compat/build
      COMMAND "${CMAKE_COMMAND}" --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target openorbopt-armadillo-compat
    )

    # The shim converts by passing buffers, so it is only correct while
    # Matrix stays column-major like arma::Mat. A consumer defining
    # EIGEN_DEFAULT_TO_ROW_MAJOR gets transposed matrices rather than a
    # compile error, so this one is built with that macro and run.
    add_executable(
      openorbopt-armadillo-storage-order
      armadillo_storage_order.cpp
    )
    target_compile_definitions(
      openorbopt-armadillo-storage-order
      PRIVATE
      EIGEN_DEFAULT_TO_ROW_MAJOR
    )
    target_link_libraries(
      openorbopt-armadillo-storage-order
      PRIVATE
      OpenOrbitalOptimizer::OpenOrbitalOptimizer
      armadillo
    )
    openorbopt_apply_test_options(openorbopt-armadillo-storage-order)
    add_test(
      NAME openorbopt/armadillo-storage-order
      COMMAND $<TARGET_FILE:openorbopt-armadillo-storage-order>
    )
  else()
    message(STATUS "Skipping Armadillo compatibility shim test: Armadillo not found")
  endif()

  # Quad-precision (_Float128) instantiations. Require both the
  # _Float128 language type (GCC extension, plus a recent libstdc++ that
  # has the std::sqrt/... overloads behind __cpp_lib_extended_float) and
  # C++23. Skipped on compilers (Clang, MSVC, icpx) and platforms (arm64
  # Apple) that lack one of the two.
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state()
  string(APPEND CMAKE_REQUIRED_FLAGS " -std=c++23")
  check_cxx_source_compiles("
    #include <cmath>
    int main() { _Float128 x = 2; return (int)std::sqrt(x); }
  " OPENORBOPT_HAS_FLOAT128)
  cmake_pop_check_state()

  if (OPENORBOPT_HAS_FLOAT128)
    # libquadmath is GCC's runtime for __float128/_Float128 math intrinsics.
    # libstdc++'s std::sqrt/exp/log/... for _Float128 emit calls into it on
    # some toolchains and link directly into the program on others. Link it
    # when available; harmless if all the math has been inlined. Looked up
    # out here because the quad instantiation targets below need it whether
    # or not the atom driver is being built.
    find_library(OPENORBOPT_QUADMATH_LIBRARY NAMES quadmath)

    if (OPENORBOPT_ATOMTEST_DEPS)
      # Give the atom driver a quad-precision path too. The solver runs in
      # _Float128 while the Fock build stays double, which brackets where a
      # numerical effect originates -- see restricted_scf_quad. Needs C++23
      # for the libstdc++ _Float128 math overloads, so it is only switched
      # on where those exist.
      target_compile_features(openorbopt-atomtest PRIVATE cxx_std_23)
      target_compile_definitions(openorbopt-atomtest PRIVATE OPENORBOPT_QUAD)
      if (OPENORBOPT_QUADMATH_LIBRARY)
        target_link_libraries(openorbopt-atomtest PRIVATE ${OPENORBOPT_QUADMATH_LIBRARY})
      endif()
    endif()

    add_executable(
      openorbopt-instantiation-quad-real
      EXCLUDE_FROM_ALL
      quad_real.cpp
    )
    target_compile_features(openorbopt-instantiation-quad-real PRIVATE cxx_std_23)
    target_link_libraries(
      openorbopt-instantiation-quad-real
      PRIVATE
      OpenOrbitalOptimizer::OpenOrbitalOptimizer
    )
    openorbopt_apply_test_options(openorbopt-instantiation-quad-real)
    if (OPENORBOPT_QUADMATH_LIBRARY)
      target_link_libraries(openorbopt-instantiation-quad-real PRIVATE ${OPENORBOPT_QUADMATH_LIBRARY})
    endif()
    add_executable(
      openorbopt-instantiation-quad-complex
      EXCLUDE_FROM_ALL
      quad_complex.cpp
    )
    target_compile_features(openorbopt-instantiation-quad-complex PRIVATE cxx_std_23)
    target_link_libraries(
      openorbopt-instantiation-quad-complex
      PRIVATE
      OpenOrbitalOptimizer::OpenOrbitalOptimizer
    )
    openorbopt_apply_test_options(openorbopt-instantiation-quad-complex)
    if (OPENORBOPT_QUADMATH_LIBRARY)
      target_link_libraries(openorbopt-instantiation-quad-complex PRIVATE ${OPENORBOPT_QUADMATH_LIBRARY})
    endif()
    add_test(  # Test #7
      NAME openorbopt/quad-real/build
      COMMAND "${CMAKE_COMMAND}" --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target openorbopt-instantiation-quad-real
    )
    add_test(  # Test #8
      NAME openorbopt/quad-complex/build
      COMMAND "${CMAKE_COMMAND}" --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target openorbopt-instantiation-quad-complex
    )
  else()
    message(STATUS "Skipping quad-precision (_Float128) tests: compiler does not provide std::sqrt(_Float128) under -std=c++23")
  endif()

# ====  Fully numerical tests, via HelFEM  =====================================
#
# HelFEM's finite-element drivers use this library for their orbital
# optimization, which makes them the natural place to test it without a
# basis set in the way: a converged HelFEM atom has no basis-set error,
# so what is left is the solver. The fractional-occupation work in
# particular is easier to judge there -- on iron at M = 0 the 4s/3d
# split differs from its cc-pVDZ value in the third decimal, while the
# stationarity conditions settle it to eight, so the basis and the
# algorithm are cleanly separated.
#
# Built as an ExternalProject rather than add_subdirectory. HelFEM
# brings some fifty tests of its own and a good many targets, and none
# of that belongs in this project's suite; this way only the driver
# binary crosses the boundary.


if(OpenOrbitalOptimizer_BUILD_HELFEM_TESTS)
  include(ExternalProject)

  if(OpenOrbitalOptimizer_HELFEM_SOURCE_DIR)
    set(_openorbopt_helfem_source SOURCE_DIR "${OpenOrbitalOptimizer_HELFEM_SOURCE_DIR}")
    message(STATUS "HelFEM tests: building from ${OpenOrbitalOptimizer_HELFEM_SOURCE_DIR}")
  else()
    set(_openorbopt_helfem_source
        GIT_REPOSITORY https://github.com/susilehtola/HelFEM.git
        GIT_TAG        ${OpenOrbitalOptimizer_HELFEM_GIT_TAG})
    message(STATUS "HelFEM tests: fetching ${OpenOrbitalOptimizer_HELFEM_GIT_TAG} from GitHub")
  endif()

  # OpenOrbitalOptimizer_DIR points at this build tree, which the
  # export(EXPORT) in the top-level CMakeLists makes consumable in
  # place. HelFEM's own find_package then succeeds and its FetchContent
  # fallback -- the one pinned to a fixed commit -- never fires, so the
  # driver is compiled against these headers.
  ExternalProject_Add(openorbopt-helfem
    ${_openorbopt_helfem_source}
    CMAKE_ARGS
      -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
      -DOpenOrbitalOptimizer_DIR=${PROJECT_BINARY_DIR}
      -DHELFEM_BINARIES=ON
      -DHELFEM_PYTHON=OFF
    BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --target gensap
    INSTALL_COMMAND ""
    TEST_COMMAND ""
    EXCLUDE_FROM_ALL TRUE
    USES_TERMINAL_BUILD TRUE
  )
  ExternalProject_Get_Property(openorbopt-helfem BINARY_DIR)
  set(OPENORBOPT_HELFEM_GENSAP "${BINARY_DIR}/src/gensap")

  add_test(
    NAME openorbopt/helfem/build
    COMMAND "${CMAKE_COMMAND}" --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target openorbopt-helfem
  )
  set_tests_properties(openorbopt/helfem/build PROPERTIES TIMEOUT 3600)

  # Iron at M = 0, spin-restricted, fully numerical: the same case the
  # basis-set tests run, with the basis-set error removed. Without DIIS,
  # for the reason given above the transition-metal tests.
  #
  # The functional is given with a dash, which is how HelFEM separates
  # exchange from correlation.
  add_test(
    NAME openorbopt/helfem/iron-restricted
    COMMAND ${OPENORBOPT_HELFEM_GENSAP} --Z Fe --M 0 --restricted 1
            --lmax 3 --nelem 10 --nnodes 8
            --method gga_x_pbe-gga_c_pbe
            --scfmethods "ODA + ARH"
  )
  # Matched to seven decimals. The energy reproduces exactly across a
  # local build and a clean clone; what does scatter, by the same
  # trajectory noise the basis-set tests show, is the last digit or two
  # of the occupations and the stationarity residual -- 1.09114 against
  # 1.09115 in the 4s, 2.8e-8 against 1.3e-8 in the residual -- so those
  # are not pinned. Asserting only that something converged would pass
  # on a wrong answer.
  set_tests_properties(
    openorbopt/helfem/iron-restricted
    PROPERTIES
      DEPENDS openorbopt/helfem/build
      TIMEOUT 600
      PASS_REGULAR_EXPRESSION "Converged to energy -1263\\.3357152"
  )
endif()


# ====  Consuming the library from another project  ============================
#
# Configures, builds and runs a small project that uses the library, once
# with add_subdirectory() and once with find_package() on this build tree.
# The consumer checks that nothing leaks into it: see cmake/consumer.
#
# The toolchain goes through an initial-cache file rather than the command
# line, where flags holding quotes or backslashes would need escaping.
set(_openorbopt_consumer_cache "${CMAKE_CURRENT_BINARY_DIR}/consumer-cache.cmake")
file(WRITE "${_openorbopt_consumer_cache}" "")
foreach(_openorbopt_var IN ITEMS
    CMAKE_CXX_COMPILER CMAKE_CXX_FLAGS CMAKE_EXE_LINKER_FLAGS CMAKE_MAKE_PROGRAM Eigen3_DIR)
  if(${_openorbopt_var})
    file(APPEND "${_openorbopt_consumer_cache}"
      "set(${_openorbopt_var} [==[${${_openorbopt_var}}]==] CACHE STRING \"\")\n")
  endif()
endforeach()
set(_openorbopt_modes subproject)
if(OpenOrbitalOptimizer_INSTALL)   # writes the package files into the build tree
  list(APPEND _openorbopt_modes package)
endif()
foreach(_openorbopt_mode IN LISTS _openorbopt_modes)
  add_test(
    NAME openorbopt/cmake/${_openorbopt_mode}
    COMMAND ${CMAKE_CTEST_COMMAND}
      --build-and-test
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/consumer"
        "${CMAKE_CURRENT_BINARY_DIR}/consumer-${_openorbopt_mode}"
      --build-generator "${CMAKE_GENERATOR}"
      --build-options
        -C "${_openorbopt_consumer_cache}"
        -DCONSUMER_MODE=${_openorbopt_mode}
        "-DCONSUMER_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
        "-DOpenOrbitalOptimizer_DIR=${PROJECT_BINARY_DIR}"
      --test-command consumer
  )
endforeach()

# Test tiers, so the cheap checks can be run on their own:
#
#   ctest -L unit           kernel tests, one stateless header each
#   ctest -L integration    solver-level behaviour
#   ctest -L atomtest       the atomic driver, needs Libxc and IntegratorXX
#   ctest -L instantiation  compile-only template and shim checks
#   ctest -L cmake          use of the library from another project
#
# Guarded on existence because several of these are conditional on a
# dependency or a compiler feature being present.
function(openorbopt_label_tests label)
  foreach(name IN LISTS ARGN)
    if (TEST ${name})
      set_tests_properties(${name} PROPERTIES LABELS ${label})
    endif()
  endforeach()
endfunction()

openorbopt_label_tests(unit
  openorbopt/unit/polytope-qp
  openorbopt/unit/simplex-weights
  openorbopt/unit/skeletons
  openorbopt/unit/occupation-newton
  openorbopt/unit/cubic-polynomial
)
openorbopt_label_tests(integration
  openorbopt/settings/roundtrip
  openorbopt/degenerate-occupations
  openorbopt/iterate-selection
  openorbopt/rotation-history
  openorbopt/occupation-probe-bounds
  openorbopt/polytope-and-weight-bounds
  openorbopt/fractional-minimiser
  openorbopt/model-energies
  openorbopt/configuration-search-and-filling
  openorbopt/arh-hessian
  openorbopt/fixed-block-counts
  openorbopt/lowrank-eig
  openorbopt/parallel-determinism
  openorbopt/armadillo-storage-order
)
openorbopt_label_tests(atomtest
  openorbopt/atomtest/build
  openorbopt/atomtest/run1
  openorbopt/atomtest/run2
  openorbopt/atomtest/iron-unrestricted
  openorbopt/atomtest/iron-restricted
)
openorbopt_label_tests(instantiation
  openorbopt/float-real/build
  openorbopt/float-complex/build
  openorbopt/double-complex/build
  openorbopt/quad-real/build
  openorbopt/quad-complex/build
  openorbopt/armadillo-compat/build
)

openorbopt_label_tests(cmake
  openorbopt/cmake/subproject
  openorbopt/cmake/package
)
openorbopt_label_tests(helfem
  openorbopt/helfem/build
  openorbopt/helfem/iron-restricted
)
