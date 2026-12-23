# Use the modern FindPython module rather than the deprecated
# FindPythonLibs / FindPythonInterp that pybind11 falls back to by
# default. Silences the CMP0148 deprecation warning on CMake >= 3.27
# and works with current and future pybind11 releases.
#
# When called inside an activated conda environment, point CMake's
# FindPython at the conda interpreter. CMake's default "highest
# version on the system" search picks /usr/bin/python3.12 on multi-
# arch Debian / Ubuntu CI runners (whose pyconfig.h is a stub that
# only resolves when the system python-dev package is installed)
# and on macOS picks the system python (which has the wrong ABI for
# the conda-built .so), breaking either the build or the test step.
#
# Python_ROOT_DIR is only a hint and gets merged with the default
# search list; Python_EXECUTABLE is the documented hard override and
# is what we need here.
if(DEFINED ENV{CONDA_PREFIX} AND NOT DEFINED Python_EXECUTABLE)
  if(WIN32)
    set(_oo_conda_python "$ENV{CONDA_PREFIX}/python.exe")
  else()
    set(_oo_conda_python "$ENV{CONDA_PREFIX}/bin/python")
  endif()
  if(EXISTS "${_oo_conda_python}")
    set(Python_EXECUTABLE "${_oo_conda_python}")
  endif()
  unset(_oo_conda_python)
endif()

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

# Only the module file is called _ext, which is what Python imports.
pybind11_add_module(openorbopt-python _ext.cpp)
target_link_libraries(openorbopt-python PRIVATE OpenOrbitalOptimizer::OpenOrbitalOptimizer)
set_target_properties(
  openorbopt-python
  PROPERTIES
    OUTPUT_NAME _ext
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/openorbital
  )

# Copy the Python facade alongside the extension so the build tree
# is directly importable as ``openorbital``. Mirror every .py file
# under the source ``openorbital/`` package -- including subpackages
# such as ``openorbital.pyscf`` -- into the build tree at the same
# relative path.
file(GLOB_RECURSE _ooo_py_files CONFIGURE_DEPENDS
     RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/openorbital
     ${CMAKE_CURRENT_SOURCE_DIR}/openorbital/*.py)
foreach(_pyfile IN LISTS _ooo_py_files)
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/openorbital/${_pyfile}
    ${CMAKE_CURRENT_BINARY_DIR}/openorbital/${_pyfile}
    COPYONLY
    )
endforeach()

# Optional install target: install both the extension and the Python
# facade into the same site-packages directory.
#
# Python_SITELIB is the absolute site-packages path of the chosen
# interpreter (e.g. /usr/lib/python3.14/site-packages). Passing it
# directly to install(DESTINATION) makes CMake use it verbatim and
# silently bypass CMAKE_INSTALL_PREFIX, so an off-root install would
# still try to write into the system site-packages and fail without
# root. Convert it to a path relative to Python_PREFIX so CMake
# resolves it under CMAKE_INSTALL_PREFIX as documented. Users with a
# layout where Python_SITELIB is not under Python_PREFIX, or who
# want a different target, can override via
# OpenOrbitalOptimizer_PYTHON_INSTALL_DIR.
include(GNUInstallDirs)
if (OpenOrbitalOptimizer_INSTALL AND Python_SITELIB)
  if (NOT DEFINED OpenOrbitalOptimizer_PYTHON_INSTALL_DIR)
    # Ask sysconfig for the platlib path with an empty base, which
    # gives the canonical relative layout (e.g. "lib/python3.14/
    # site-packages") that pip would use under --prefix=<install
    # prefix>. This avoids distro quirks where Python_SITELIB and
    # sys.prefix disagree (Fedora: prefix=/usr, sitelib=/usr/local/
    # lib/python3.X/site-packages; Debian "posix_local" scheme).
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -c
      "import sysconfig, os; print(sysconfig.get_path('platlib', vars={'base': '', 'platbase': ''}).lstrip(os.sep))"
      OUTPUT_VARIABLE _ooo_sitelib_rel
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _ooo_sitelib_status
      )
    if (NOT _ooo_sitelib_status EQUAL 0 OR _ooo_sitelib_rel STREQUAL "")
      # sysconfig failed: fall back to the absolute path, which then
      # ignores CMAKE_INSTALL_PREFIX (CMake's documented behaviour for
      # absolute DESTINATIONs).
      set(OpenOrbitalOptimizer_PYTHON_INSTALL_DIR "${Python_SITELIB}")
    else()
      set(OpenOrbitalOptimizer_PYTHON_INSTALL_DIR "${_ooo_sitelib_rel}")
    endif()
    unset(_ooo_sitelib_rel)
    unset(_ooo_sitelib_status)
  endif()
  message(STATUS
    "OpenOrbitalOptimizer Python install dir: "
    "${OpenOrbitalOptimizer_PYTHON_INSTALL_DIR}/openorbital "
    "(under CMAKE_INSTALL_PREFIX if relative)")
  install(
    TARGETS openorbopt-python
    LIBRARY DESTINATION ${OpenOrbitalOptimizer_PYTHON_INSTALL_DIR}/openorbital
    )
  install(
    DIRECTORY openorbital/
    DESTINATION ${OpenOrbitalOptimizer_PYTHON_INSTALL_DIR}/openorbital
    FILES_MATCHING PATTERN "*.py"
    )
endif()
