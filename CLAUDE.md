# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

OpenOrbitalOptimizer is a header-only C++17 library for orbital optimization in quantum chemistry (Hartree-Fock, DFT, and related SCF methods). The library itself is problem-agnostic: it solves the fixed-point equation `FC = CE` in an orthonormal basis, and the caller supplies a Fock builder. Reference paper: J. Phys. Chem. A 129, 5651 (2025).

The library is templated on two types: `SCFSolver<Torb, Tbase>` where `Torb` is the orbital coefficient type (real or complex) and `Tbase` is the (always real) type used for orbital energies and occupations. Valid pairs: `<float,float>`, `<double,double>`, `<std::complex<float>,float>`, `<std::complex<double>,double>`.

## Layout

- `openorbitaloptimizer/scfsolver.hpp` — the SCF solver, almost all of it in one header (roughly nine and a half thousand lines). All public API lives in `class SCFSolver`, which has one `private:` section followed by one `public:` section. Keep it that way: add internal helpers to the private section instead of opening another next to their caller. Grep for `^  public:` to find where the API starts. Stateless numerical kernels live in sibling headers (see `polytope_qp.hpp`) rather than as private methods. Includes DIIS/EDIIS/ADIIS history mixing, the optimal-damping (ODA) polytope step, preconditioned CG / L-BFGS orbital rotations, and Aufbau occupation logic across arbitrary numbers of particle types and symmetry blocks.
- `openorbitaloptimizer/types.hpp` — library typedefs (`Matrix<T>`, `Vector<T>`, `IndexVector`, `FockBuilder`, and the per-block container shorthands) over Eigen.
- `openorbitaloptimizer/eigen_compat.hpp` — small inline helpers filling gaps in Eigen's API (`vectorise_real_imag`, `find_indices_where`, `sort_index_ascending`, `has_nan`/`has_inf`, `expm_antihermitian`, `sym_eig`, `spectral_norm_antihermitian`, `apply_expm_antihermitian_lowrank`).
- `openorbitaloptimizer/polytope_qp.hpp` — the product-of-simplices QP (`HelperRoutines::solve_polytope_qp`) used by the ODA step and the relaxed occupation search. Depends on nothing but `types.hpp`, so it can be included and tested on its own.
- `openorbitaloptimizer/simplex_weights.hpp` — the A/EDIIS weight minimisation (`HelperRoutines::aediis_weights`) over the probability simplex. Eliminates one weight and leaves the rest to `solve_polytope_qp`, once per weight, since the form can have several minima.
- `openorbitaloptimizer/skeletons.hpp` — the occupations the ODA step searches over: `AufbauFilling` (closed orbitals plus open degenerate clusters), the extremal fillings of a cluster (`enumerate_cluster_vertices`, `vertex_skeletons`), and the single skeletons that stand in for them. Filling up to the Fermi level stays in the solver, which owns the thresholds and the log.
- `openorbitaloptimizer/occupation_newton.hpp` — the linear algebra of the KKT occupation refinement: the Newton step to a common chemical potential within the occupation bounds (`bounded_occupation_step`), and the secant correction of its curvature (`symmetric_rank_one_update`).
- `openorbitaloptimizer/quad_support.hpp` — opt-in `_Float128` glue: `numeric_limits`, math overloads and `Eigen::NumTraits`. Only include it if you want quad precision.
- `openorbitaloptimizer/armadillo_compat.hpp` — opt-in compatibility shim exposing the pre-Eigen Armadillo-typed API, kept so downstream Armadillo-only codes (e.g. ERKALE) need not migrate. The core library does not depend on Armadillo.
- `tests/atomtest.cpp` — the main functional test: an atomic SCF/DFT driver using a radial grid (IntegratorXX), Libxc functionals, and BSE-format JSON or ADF-format STO basis sets. Has restricted, unrestricted, and nuclear-electronic-orbital (NEO) drivers. CLI parsed via `tests/cmdline.h`.
- `tests/atomicsolver.hpp` — radial basis abstractions (GTO + STO) used only by `atomtest`.
- `tests/settings_roundtrip.cpp` — runtime coverage of the string-keyed settings façade: `options()` catalog round-trip, unknown/wrong-type key rejection, `print_settings`, citation, and the log-sink callback.
- `tests/degenerate_occupations.cpp` — Aufbau cleanup on a Fermi level degenerate across more than two orbitals (polytope dimension > 1), and on one too wide to search, which is occupied evenly. Also how a degenerate guess is filled, and that the runs which start from it find the lowest filling.
- `tests/iterate_selection.cpp` — which history entry becomes the current iterate: a lower energy, or an energy equal to within the noise with a clearly smaller orbital or occupation gradient. Also that orbital rotations converge when the energies carry noise.
- `tests/arh_hessian.cpp` — validates ARH curvature-pair conventions against numerically differentiated gradients on a coupled two-particle-type model.
- `tests/fixed_block_counts.cpp` — verifies that `fixed_number_of_particles_per_block()` pins per-block electron counts across DIIS, ODA, orbital rotations, and post-convergence checks while preserving within-block Aufbau and degeneracy handling.
- `tests/lowrank_and_eig.cpp` — unit tests for `sym_eig`, `spectral_norm_antihermitian` (including the exact eigensolve fallback on clustered spectra), `apply_expm_antihermitian_lowrank`, zero-GEMM `diis_error_norm` (including verbosity 20/30 diagnostics), and large degenerate-frontier ODA.
- `tests/configuration_search_and_filling.cpp` — the Aufbau filling order against an energy-sorted control, and the three exits from `brute_force_search_for_lowest_configuration` (single block, reference-configuration exit keeping its per-block pinning, and no guess at all).
- `tests/unit_polytope_qp.cpp` — unit tests for `solve_polytope_qp` that include only `polytope_qp.hpp`: feasibility and model value on every case, the exact interior minimum, binding and independent sum caps, indefinite and zero curvature, independence of the energy scale, and the zero-axis polytope.
- `tests/unit_simplex_weights.cpp` — unit tests for `aediis_weights`: the simplex property on the returned weights, the trivial one-entry exit, an interior minimum, a corner-seeking form, a singular quadratic form, minima without the first entry, total energies as the linear term, and indefinite forms against a grid.
- `tests/unit_skeletons.cpp` — unit tests for the skeleton occupations: cluster vertices against a brute-force enumeration, more orbitals than a 64-bit mask holds, the product over per-block clusters, the limit on the number of fillings, and a particle number on the tolerance boundary.
- `tests/unit_cubic_polynomial.cpp` — unit tests for `cubic_polynomial_zeros`: zeros of very different size, scaled polynomials, quadratics, and the cases without a solution.
- `tests/unit_occupation_newton.cpp` — unit tests for the bounded occupation step (common chemical potential, orbitals pinned at either bound or starting there, non-finite curvature) and for the rank-one update and its safeguard.
- `tests/armadillo_storage_order.cpp` — built with `-DEIGEN_DEFAULT_TO_ROW_MAJOR` and run, checking each one-way Armadillo conversion. The shim passes buffers, so it is correct only while `Matrix` stays column-major, and a round trip transposes twice and hides the error.
- `tests/rotation_history.cpp` — that CG and L-BFGS steps can use what they remember although the orbitals change between steps: Fock builds on strongly coupled models, a solver that is started twice, and CG beside a stiff rotation.
- `tests/occupation_probe_bounds.cpp` — checks from inside the Fock builder that every occupation vector the solver hands a caller is inside `[0, max_occ]` and conserves particle number up to `kkt_occupation_probe`, and that the reported Fock-evaluation count never exceeds the builds actually requested.
- `tests/parallel_determinism.cpp` — verifies that `#ifdef _OPENMP` block-level parallel loops produce bit-identical results against a single-threaded run across real and complex coupled multi-block SCF models.
- `tests/model_energies.hpp` — model energies for tests and tuning: `FractionalMinimum`, convex with an exactly known fractional minimum, and `DegenerateShell`, whose solution is gapped, whole-numbered or fractional. `tests/model_energies.cpp` checks the models themselves.
- `tests/model_benchmark.cpp` — `openorbopt-model-benchmark`, which compares `methods` strings and settings on the model energies (runs converged, lowest energy reached, Fock builds). Built, but not run by CTest.
- `tests/fractional_minimiser.cpp` — convex model energies built around a chosen density matrix with fractional occupations, so that the exact minimum is known: a run that reports convergence has to be there. Also reads off the log how DIIS and ODA share the work.
- `tests/polytope_and_weight_bounds.cpp` — checks that the solver's search directions and mixing weights stay inside the regions they are defined on: the optimal-damping polytope under negative curvature, the KKT occupation refinement across two particle types and against a pseudo-canonically rotated basis, the A/EDIIS probability simplex (read back through the verbosity-10 log), and the scale the LCIIS rank test compares against, in both `double` and `float`.
- `tests/{float_real,float_complex,double_complex,quad_real,quad_complex}.cpp` — compile-only template instantiation tests for the non-default `(Torb,Tbase)` pairs.
- `tests/test_common.hpp` — the shared `REQUIRE` macro and failure counter (`ooo_test::failures`) used by the standalone tests. They count failures and return non-zero at the end rather than aborting, so a run reports every broken check.
- `tests/settings_api_check.hpp` — included by every instantiation test; forces instantiation of the settings-façade member templates, which explicit class instantiation does not cover.
- `tests/cmake/consumer/` — a small project that uses the library through `add_subdirectory()` or `find_package()`, and fails if doing so changes its settings, leaks an unprefixed variable or adds an unprefixed target.
- `cmake/` — `OpenOrbitalOptimizerConfig.cmake.in`, the package file `find_package()` loads.

## Build and test

The library is header-only; "build" really means building the test suite.

```bash
cmake -S . -B objdir -DCMAKE_BUILD_TYPE=Release
cmake --build objdir
ctest --output-on-failure --test-dir objdir
```

A pre-existing `objdir/` is checked into the working tree and is the conventional build directory.

Test dependencies (only when `OpenOrbitalOptimizer_BUILD_TESTING=ON`, the default for top-level builds): Armadillo for the compatibility shim, and Libxc, IntegratorXX and nlohmann_json for the atomic driver only. The last three are found quietly: without them the driver and its four runs are skipped and the remaining 26 tests still configure, build and pass. CI installs them via conda-forge.

Tests are labelled by tier, so a subset can be run on its own:
```bash
ctest --test-dir objdir -L unit           # kernel tests, 0.01 s
ctest --test-dir objdir -L integration    # solver-level behaviour
ctest --test-dir objdir -L atomtest       # the atomic driver
ctest --test-dir objdir -L instantiation  # compile-only checks
ctest --test-dir objdir -L cmake          # use from another CMake project
```

CTest targets defined in `tests/CMakeLists.txt`:
- `openorbopt/atomtest/build` — builds `openorbopt-atomtest`.
- `openorbopt/atomtest/run1` — closed-shell oxygen with PBE/cc-pVDZ.
- `openorbopt/atomtest/run2` — open-shell oxygen (M=3) with PBE/cc-pVDZ.
- `openorbopt/atomtest/iron-unrestricted`, `openorbopt/atomtest/iron-restricted` — transition-metal fractional-occupation tests with `ODA + ARH`.
- `openorbopt/settings/roundtrip`, `openorbopt/degenerate-occupations`, `openorbopt/iterate-selection`, `openorbopt/rotation-history`, `openorbopt/occupation-probe-bounds`, `openorbopt/polytope-and-weight-bounds`, `openorbopt/fractional-minimiser`, `openorbopt/model-energies`, `openorbopt/configuration-search-and-filling`, `openorbopt/arh-hessian`, `openorbopt/fixed-block-counts`, `openorbopt/lowrank-eig`, `openorbopt/parallel-determinism` — standalone solver unit and determinism tests.
- `openorbopt/unit/polytope-qp`, `openorbopt/unit/simplex-weights`, `openorbopt/unit/skeletons`, `openorbopt/unit/occupation-newton` — kernel unit tests, each compiled against a single stateless header.
- `openorbopt/unit/cubic-polynomial` — the same for a helper in `scfsolver.hpp`.
- `openorbopt/cmake/subproject`, `openorbopt/cmake/package` — configure, build and run `tests/cmake/consumer` against this tree.
- `openorbopt/armadillo-storage-order` — the shim's storage-order contract, compiled with `EIGEN_DEFAULT_TO_ROW_MAJOR`.
- `openorbopt/{float-real,float-complex,double-complex,quad-real,quad-complex}/build` and `openorbopt/armadillo-compat/build` — compile-only checks for alternate template instantiations and the Armadillo shim (these targets are `EXCLUDE_FROM_ALL`).

Run a single test by name, e.g.:
```bash
ctest --test-dir objdir -R openorbopt/atomtest/run2 --output-on-failure
```

Run the atom driver directly (useful when iterating on the solver):
```bash
./objdir/tests/openorbopt-atomtest --Z 8 --M 3 \
  --xfunc GGA_X_PBE --cfunc GGA_C_PBE \
  --basis tests/cc-pvdz.json
```
Other notable flags: `--Q` (charge), `--M` (multiplicity; 0 runs the spin-restricted code), `--Ngrid`, `--sto` (parse ADF STO basis instead of BSE JSON GTO), `--pbasis` (enables NEO mode), `--convthr`, `--lindepthresh`, `--verbosity`.

## Conventions

- Mozilla Public License 2.0; preserve the MPL header on existing files and add it to new ones.
- Keep the public API on `SCFSolver` and put helper utilities in the existing namespaces (`OpenOrbitalOptimizer`, `OpenOrbitalOptimizer::HelperRoutines`). A routine that reads no solver state belongs in a sibling header in `HelperRoutines` rather than as a private method, so it can be unit-tested without building the solver; everything that touches the history, the settings or the Fock builder stays in `scfsolver.hpp`.
- Solver options are configured through the string-keyed façade — `set(key, value)`, `get_real`/`get_int`/`get_string(key)`, and the static `options()` catalog. There are no per-option typed accessors. Each option is one `Setting<T>` member holding its own value, key, doc and (optionally) a validator; `options()`, `set_*` and `get_*` all read off the settings themselves, so there is no catalog entry or dispatch branch to keep in step. Adding a knob is **one declaration** — each `Setting` registers itself with the `SettingRegistry settings_` member passed to its constructor, so there is no list to append to. Declare new settings after `settings_` (members initialise in declaration order). The registry stores offsets rather than addresses so that the façade survives a copy or a move of the solver. `Setting<T>` converts implicitly to `const T &`, so the member is used like a plain value elsewhere in the solver. Pass `writable = false` for a read-only diagnostic, a `Hook` (`T (SCFSolver::*)(const T &) const`) when the setter must validate or canonicalise, and a `Source` (`T (SCFSolver::*)() const`) when the getter must recompute.
- Every Fock build goes through `evaluate_fock_` (single density) or `evaluate_batch_` (several). Those two are the only places that call the builder and the only places that touch `number_of_fock_evaluations_`, and they validate the occupations before handing them over. Do not call `fock_builder_` directly: the count is what the benchmarks are reported in, and a missed increment only ever reads low, so nothing fails.
- The library does not depend on Libxc/IntegratorXX/nlohmann_json — only the tests do. Do not introduce these (or any other) dependencies into `openorbitaloptimizer/`.
- CMake settings belong on targets, never in globals such as `CMAKE_CXX_STANDARD`, `CMAKE_CXX_FLAGS` or `CMAKE_MODULE_PATH`: the project is also built inside other projects. Options and cache variables start with `OpenOrbitalOptimizer_` (`OPENORBOPT_` in the tests), and targets with `openorbopt-`.
- Use `Tbase(...)` for numeric literals in solver arithmetic; a bare `double` literal silently promotes the computation to double precision in the `float` and `_Float128` instantiations.
- Numeric arguments passed to `log_()` must be cast to `double` explicitly: `_Float128` is not promoted through varargs, so an uncast `Tbase` is undefined behaviour in the quad instantiation. When the argument is a `Setting<Tbase>`, cast its `.get()` — `(double) some_setting_` compiles in the `double` build but fails under `_Float128`, since gcc will not chain the user-defined conversion to `const Tbase &` with the extended-float conversion to `double`. `log_stream_()` has no such restriction.
- The library must remain instantiable for all `(Torb,Tbase)` combinations; when changing template code, build the `openorbopt-instantiation-*` targets to verify. Note that explicit class-template instantiation does not instantiate member templates — `tests/settings_api_check.hpp` exists to cover the settings façade for every pair.
- `objdir/`, `runs/`, `psi4/`, `openorbital.old/`, and various `*~` / `#*#` editor backups in the working tree are local artifacts — do not commit them.
