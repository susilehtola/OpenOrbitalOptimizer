# A project that uses OpenOrbitalOptimizer, and checks that doing so leaves
# its own settings alone and adds no unprefixed names. Run by ctest; see
# tests/CMakeLists.txt.
#
# No build type is given on purpose: a parent project may not have one.
cmake_minimum_required(VERSION 3.20)
project(openorbopt_consumer VERSION 1.0 LANGUAGES CXX)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(guarded
  CMAKE_BUILD_TYPE CMAKE_CXX_STANDARD CMAKE_CXX_STANDARD_REQUIRED
  CMAKE_CXX_EXTENSIONS CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_DEBUG
  CMAKE_CXX_FLAGS_RELEASE CMAKE_EXE_LINKER_FLAGS CMAKE_MODULE_PATH
  CMAKE_PREFIX_PATH BUILD_SHARED_LIBS BUILD_TESTING)
foreach(name IN LISTS guarded)
  set(before_${name} "${${name}}")
endforeach()
set(new_names "")
get_cmake_property(names_before VARIABLES)

if(CONSUMER_MODE STREQUAL "subproject")
  add_subdirectory("${CONSUMER_SOURCE_DIR}" openorbitaloptimizer)
elseif(CONSUMER_MODE STREQUAL "package")
  find_package(OpenOrbitalOptimizer CONFIG REQUIRED)
else()
  message(FATAL_ERROR "Unknown CONSUMER_MODE \"${CONSUMER_MODE}\"")
endif()

get_cmake_property(new_names VARIABLES)
list(REMOVE_ITEM new_names ${names_before} names_before)
# Besides the library's own prefix, allow Eigen's and the names CMake itself
# sets while loading a package.
list(FILTER new_names EXCLUDE REGEX
  "^(OpenOrbitalOptimizer|Eigen3|EIGEN3|_CMAKE)_|^PACKAGE_PREFIX_DIR$")
if(new_names)
  message(SEND_ERROR "Variables leaked into the consumer: ${new_names}")
endif()

foreach(name IN LISTS guarded)
  if(NOT "${${name}}" STREQUAL "${before_${name}}")
    message(SEND_ERROR "${name} changed from \"${before_${name}}\" to \"${${name}}\"")
  endif()
endforeach()

if(CONSUMER_MODE STREQUAL "subproject")
  foreach(dir IN ITEMS "" /tests /python)
    if(IS_DIRECTORY "${CMAKE_BINARY_DIR}/openorbitaloptimizer${dir}")
      get_property(targets DIRECTORY "${CONSUMER_SOURCE_DIR}${dir}" PROPERTY BUILDSYSTEM_TARGETS)
      list(FILTER targets EXCLUDE REGEX "^(OpenOrbitalOptimizer|openorbopt-.*)$")
      if(targets)
        message(SEND_ERROR "Targets without a project prefix: ${targets}")
      endif()
    endif()
  endforeach()
endif()

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE OpenOrbitalOptimizer::OpenOrbitalOptimizer)
