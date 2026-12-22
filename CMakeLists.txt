cmake_minimum_required(VERSION 3.20...4.0)

# Default to an optimised build, but only when this is the project being
# built: the build type belongs to whoever owns the top-level project.
# Set before project(), which otherwise picks Debug itself on Windows.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(OpenOrbitalOptimizer_IS_TOP_LEVEL ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
  endif()
else()
  set(OpenOrbitalOptimizer_IS_TOP_LEVEL OFF)
endif()

project(
  OpenOrbitalOptimizer
  VERSION 0.4.0
  DESCRIPTION
    "A library for orbital optimization problems in quantum chemistry"
  HOMEPAGE_URL "https://github.com/susilehtola/OpenOrbitalOptimizer"
  LANGUAGES CXX
  )

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
  message(FATAL_ERROR "In-source builds are not allowed. Specify a build directory, e.g. cmake -S . -B objdir")
endif()

include(GNUInstallDirs)

# ====  Options  ================================================================

if ("${CMAKE_SYSTEM_NAME}" STREQUAL "Windows")
    set(OpenOrbitalOptimizer_INSTALL_CMAKEDIR "OpenOrbitalOptimizer/CMake"
        CACHE STRING "Directory to which CMake files are installed")
else()
    set(OpenOrbitalOptimizer_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/OpenOrbitalOptimizer"
        CACHE STRING "Directory to which CMake files are installed")
endif()
message(STATUS "Showing option OpenOrbitalOptimizer_INSTALL_CMAKEDIR: ${OpenOrbitalOptimizer_INSTALL_CMAKEDIR}")

option(OpenOrbitalOptimizer_INSTALL "Generate the install and export rules" ON)
message(STATUS "Showing option OpenOrbitalOptimizer_INSTALL: ${OpenOrbitalOptimizer_INSTALL}")

option(OpenOrbitalOptimizer_BUILD_TESTING "Build test-suite" ${OpenOrbitalOptimizer_IS_TOP_LEVEL})
message(STATUS "Showing option OpenOrbitalOptimizer_BUILD_TESTING: ${OpenOrbitalOptimizer_BUILD_TESTING}")

option(OpenOrbitalOptimizer_BUILD_PYTHON "Build Python bindings via pybind11" OFF)
message(STATUS "Showing option OpenOrbitalOptimizer_BUILD_PYTHON: ${OpenOrbitalOptimizer_BUILD_PYTHON}")

option(OpenOrbitalOptimizer_USE_OPENMP "Enable OpenMP block-level parallelism in tests" OFF)
message(STATUS "Showing option OpenOrbitalOptimizer_USE_OPENMP: ${OpenOrbitalOptimizer_USE_OPENMP}")

# Fully numerical regression tests, run through HelFEM's finite-element
# drivers. Off by default: HelFEM wants BLAS/LAPACK, HDF5, libxc and
# OpenMP on top of what the rest of the suite needs, and building it
# takes several minutes -- more than the whole of the rest of the
# suite.
#
# HelFEM is built from source against *this* tree rather than against
# an installed OpenOrbitalOptimizer, and that is the point of the
# exercise. HelFEM pins the version it fetches to an explicit commit,
# quite deliberately, so a HelFEM built the ordinary way links whatever
# snapshot that pin names -- and a test suite run against it would
# report on a library nobody is editing. Ask a stock HelFEM for the ARH
# step and it answers "Unknown method 'arh'".
option(OpenOrbitalOptimizer_BUILD_HELFEM_TESTS "Build fully numerical tests via HelFEM" OFF)
message(STATUS "Showing option OpenOrbitalOptimizer_BUILD_HELFEM_TESTS: ${OpenOrbitalOptimizer_BUILD_HELFEM_TESTS}")

set(OpenOrbitalOptimizer_HELFEM_SOURCE_DIR "" CACHE PATH
    "Local HelFEM checkout to build the numerical tests from; fetched from GitHub when empty")
# Pinned to a commit rather than to master, for the reason HelFEM gives
# for pinning us: with a floating branch two builds of identical sources
# can link different dependencies and produce different numbers, with
# nothing in the history to explain it, which makes bisection
# meaningless. Bump this deliberately, in its own commit.
set(OpenOrbitalOptimizer_HELFEM_GIT_TAG "b01dacb1b744cfc1e7f0b345eaf7441d67e5e7f6" CACHE STRING
    "HelFEM commit to fetch when no local checkout is given")

# ====  Build  ==================================================================
add_library(OpenOrbitalOptimizer INTERFACE)

target_compile_features(
  OpenOrbitalOptimizer
  INTERFACE
    cxx_std_17
  )
target_include_directories(
  OpenOrbitalOptimizer
  INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
if(MSVC)
    # MSVC does not include <cmath> constants, unless _USE_MATH_DEFINES is defined.
    target_compile_definitions(OpenOrbitalOptimizer INTERFACE _USE_MATH_DEFINES)
    # The headers throw, so consumers need the standard exception model.
    target_compile_options(OpenOrbitalOptimizer INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
endif()

add_library(OpenOrbitalOptimizer::OpenOrbitalOptimizer ALIAS OpenOrbitalOptimizer)

# A parent project may already provide Eigen, as an imported target or as
# a subproject of its own.
if(NOT TARGET Eigen3::Eigen)
  find_package(Eigen3 REQUIRED NO_MODULE)
endif()

target_link_libraries(
  OpenOrbitalOptimizer
  INTERFACE
    Eigen3::Eigen
  )


if (OpenOrbitalOptimizer_BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()

if (OpenOrbitalOptimizer_BUILD_PYTHON)
    add_subdirectory(python)
endif()

set(export_properties
  "OpenOrbitalOptimizer_VERSION"
  )

set_target_properties (
  OpenOrbitalOptimizer
  PROPERTIES
    OpenOrbitalOptimizer_VERSION ${OpenOrbitalOptimizer_VERSION}
  )
set_property(TARGET OpenOrbitalOptimizer APPEND PROPERTY EXPORT_PROPERTIES "${export_properties}")

if(OpenOrbitalOptimizer_INSTALL)
# ====  Export & Install  =======================================================
install(
  DIRECTORY
    openorbitaloptimizer
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING
    PATTERN "*.hpp"
  )

install(
  TARGETS
    OpenOrbitalOptimizer
  EXPORT
    OpenOrbitalOptimizerTargets
  RUNTIME DESTINATION
    ${CMAKE_INSTALL_BINDIR}
  ARCHIVE DESTINATION
    ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION
    ${CMAKE_INSTALL_LIBDIR}
  PUBLIC_HEADER DESTINATION
    ${CMAKE_INSTALL_INCLUDEDIR}
  )

install(
  EXPORT
    OpenOrbitalOptimizerTargets
  FILE
    "OpenOrbitalOptimizerTargets.cmake"
  NAMESPACE
    "OpenOrbitalOptimizer::"
  DESTINATION
    ${OpenOrbitalOptimizer_INSTALL_CMAKEDIR}
  )

# Make the build tree consumable in place, not just the install tree.
# install(EXPORT) writes the targets file only when the project is
# installed, so -DOpenOrbitalOptimizer_DIR=<builddir> finds the
# generated Config but then fails on the missing Targets include. A
# consumer that wants to build against a working tree -- rather than
# against whatever snapshot was last installed -- needs this, and for a
# header-only library the build-tree interface points straight at the
# sources, which is exactly what such a consumer is asking for.
export(
  EXPORT
    OpenOrbitalOptimizerTargets
  FILE
    "${CMAKE_CURRENT_BINARY_DIR}/OpenOrbitalOptimizerTargets.cmake"
  NAMESPACE
    "OpenOrbitalOptimizer::"
  )

include(CMakePackageConfigHelpers)
configure_package_config_file(
  "cmake/OpenOrbitalOptimizerConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/OpenOrbitalOptimizerConfig.cmake"
  INSTALL_DESTINATION ${OpenOrbitalOptimizer_INSTALL_CMAKEDIR}
  )

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/OpenOrbitalOptimizerConfigVersion.cmake"
  VERSION ${OpenOrbitalOptimizer_VERSION}
  COMPATIBILITY SameMinorVersion
  ARCH_INDEPENDENT
  )

install(
  FILES
    ${CMAKE_CURRENT_BINARY_DIR}/OpenOrbitalOptimizerConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/OpenOrbitalOptimizerConfigVersion.cmake
  DESTINATION
    ${OpenOrbitalOptimizer_INSTALL_CMAKEDIR}
  )
endif()
