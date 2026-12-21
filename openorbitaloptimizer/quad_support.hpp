/*
 *                This Source Code Form is subject to the
 *                terms of the Mozilla Public License, v. 2.0.
 *                If a copy of the MPL was not distributed
 *                with this file, You can obtain one at
 *                http://mozilla.org/MPL/2.0/.
 *
 *           Copyright (c) 2025 Susi Lehtola
 */

/// Opt-in glue making `_Float128` (the ISO C23 quad-precision type,
/// available in GCC 13+/Clang 18+ with libstdc++ >= 14) usable as a
/// Tbase for SCFSolver. libstdc++ already specialises
/// std::numeric_limits and provides std::abs/sqrt/exp/log/pow/isnan/...
/// for _Float128, but only when compiled as C++23 or newer (the
/// overloads are gated by __cpp_lib_extended_float). The missing pieces
/// are an Eigen::NumTraits specialisation and an ostream insertion
/// operator that resolves the otherwise-ambiguous lookup chain.
///
/// Requirements for consumers of this header:
///   * compile with -std=c++23 (or newer)
///   * link against libquadmath (system library for some helpers; Eigen
///     itself only needs the language type)
/// Include this header BEFORE the first Eigen header — the
/// operator<<(ostream, _Float128) declaration needs to be visible during
/// Eigen's two-phase template lookup, and that means it must precede
/// Eigen's IO.h definition.

#ifndef OPENORBITALOPTIMIZER_QUAD_SUPPORT_HPP
#define OPENORBITALOPTIMIZER_QUAD_SUPPORT_HPP

#include <complex>
#include <limits>
#include <ostream>

/// libstdc++ does not provide a stream output operator for _Float128.
/// Without one, any ostream insertion on x86-64 is ambiguous because the
/// implicit conversions to float / double / long double all rank
/// equally. Provide an explicit overload routed through long double —
/// precision past ~19 digits is lost in print, but this is a
/// development-time diagnostic path, not a serialisation format.
///
/// On targets where long double already is binary128 (aarch64, PowerPC
/// IEEE long double, ...) the existing operator<<(long double) is an
/// exact match for _Float128 too, and adding our overload would itself
/// create an ambiguity. Skip it there.
#if !defined(__FLT128_MANT_DIG__) || __LDBL_MANT_DIG__ != __FLT128_MANT_DIG__
inline std::ostream & operator<<(std::ostream & os, _Float128 x) {
  return os << static_cast<long double>(x);
}

/// The same insertion for a complex quad, which does not follow from the
/// one above.
///
/// libstdc++ streams a std::complex by inserting its two components from
/// inside namespace std. Ordinary unqualified lookup there stops at the
/// first scope holding any declaration of the name, and std is full of
/// operator<< declarations, so it never reaches the one above in the
/// global namespace. Argument-dependent lookup does not recover it
/// either: _Float128 is a built-in type and so contributes no associated
/// namespace, while the stream contributes only std. What remains are
/// the member overloads for float, double and long double, each needing
/// a conversion and all ranking equally -- so streaming a
/// std::complex<_Float128> is not merely imprecise but ambiguous, and
/// the quad instantiation fails to compile the moment a caller prints
/// one.
///
/// Inserting the complex itself is what callers actually write, and this
/// overload is found by the ordinary lookup that runs from their scope.
/// It beats the std template on partial ordering, holding
/// std::complex<_Float128> fixed where that one takes any
/// std::complex<T>, so the components are inserted here -- in the global
/// namespace, where the operator above is visible -- rather than inside
/// std, where it is not. The layout matches libstdc++'s own.
template <class CharT, class Traits>
std::basic_ostream<CharT, Traits> &
operator<<(std::basic_ostream<CharT, Traits> & os,
           const std::complex<_Float128> & z) {
  return os << CharT('(') << z.real() << CharT(',') << z.imag() << CharT(')');
}
#endif

#include <Eigen/Core>

namespace Eigen {
  template <>
  struct NumTraits<_Float128> : GenericNumTraits<_Float128> {
    typedef _Float128 Real;
    typedef _Float128 NonInteger;
    typedef _Float128 Nested;
    typedef _Float128 Literal;
    enum {
      IsComplex = 0,
      IsInteger = 0,
      IsSigned = 1,
      RequireInitialization = 0,
      ReadCost = 1,
      AddCost = 6,
      MulCost = 8
    };
    static inline Real epsilon()         { return std::numeric_limits<_Float128>::epsilon(); }
    static inline Real dummy_precision() { return Real{1e-30f128}; }
    static inline Real highest()         { return (std::numeric_limits<_Float128>::max)(); }
    static inline Real lowest()          { return std::numeric_limits<_Float128>::lowest(); }
    static inline int digits10()         { return std::numeric_limits<_Float128>::digits10; }
  };
}

#endif
