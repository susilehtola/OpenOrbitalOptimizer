

# File scfsolver.hpp

[**File List**](files.md) **>** [**openorbitaloptimizer**](dir_3072c93c56dfbbd2cb4eee0809487533.md) **>** [**scfsolver.hpp**](scfsolver_8hpp.md)

[Go to the documentation of this file](scfsolver_8hpp.md)


```C++
/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#pragma once
#include "types.hpp"
#include "eigen_compat.hpp"

#include <algorithm>
#include <array>
#include <any>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace OpenOrbitalOptimizer {

  namespace HelperRoutines {
    template<typename T>
    std::tuple<T,T,T,T> fit_cubic_polynomial_with_derivatives(T E0, T dE0, T x1, T E1, T dE1) {
      T a0 = E0;
      T a1 = dE0;
      T x1sq = x1*x1;
      T x1cu = x1sq*x1;
      T a3 = (dE1 + dE0)/x1sq - 2*(E1 - E0)/x1cu;
      T a2 = 3*(E1 - E0)/x1sq - (2*dE0 + dE1)/x1;
      return std::make_tuple(a0, a1, a2, a3);
    }

    template<typename T>
    std::pair<T,T> cubic_polynomial_zeros(T a0, T a1, T a2, T a3) {
      (void) a0;
      // Solve 3*a3*x^2 + 2*a2*x + a1 = 0
      T eps = std::numeric_limits<T>::epsilon();
      if(std::abs(a3) <= eps) {
        if(std::abs(a2) <= eps)
          throw std::logic_error("Cubic derivative is constant; no extrema");
        T x = -a1/(2*a2);
        return std::make_pair(x, x);
      }
      T disc = 4*a2*a2 - 12*a3*a1;
      if(disc < 0)
        throw std::logic_error("Cubic derivative has no real roots");
      T sq = std::sqrt(disc);
      T x1 = (-2*a2 - sq)/(6*a3);
      T x2 = (-2*a2 + sq)/(6*a3);
      return std::make_pair(x1, x2);
    }

    template<typename T>
    void project_onto_unit_simplex(Vector<T> & v) {
      for(Index i = 0; i < v.size(); i++)
        if(v(i) < T(0)) v(i) = T(0);
      T s = v.sum();
      if(s > T(1))
        v /= s;
    }

    template<typename T, size_t N>
    T evaluate_polynomial(const std::array<T, N> & coeffs, T x) {
      T r = coeffs[N - 1];
      for (size_t i = N - 1; i-- > 0;)
        r = r * x + coeffs[i];
      return r;
    }

  }

  template<typename Torb, typename Tbase> class SCFSolver {
    static_assert(std::is_same_v<Torb, Tbase> ||
                  std::is_same_v<Torb, std::complex<Tbase>>,
                  "SCFSolver<Torb, Tbase>: Torb must be either Tbase or "
                  "std::complex<Tbase>");
    /* Input data section */
    IndexVector number_of_blocks_per_particle_type_;
    Vector<Tbase> maximum_occupation_;
    Vector<Tbase> number_of_particles_;
    FockBuilder<Torb, Tbase> fock_builder_;
    BatchedFockBuilder<Torb, Tbase> batched_fock_builder_;
    std::vector<std::string> block_descriptions_;
    std::function<void(const std::map<std::string,std::any> & data)> callback_function_;
    std::function<bool(const std::map<std::string,std::any> & data)> callback_convergence_function_;
    std::function<void(int level, const std::string & msg)> logger_;

    Vector<Tbase> fixed_number_of_particles_per_block_;

    bool block_counts_fixed_() const {
      return (size_t) fixed_number_of_particles_per_block_.size() == number_of_blocks_;
    }

    /* Settings
     *
     * A setting is an object that owns its value and knows its own
     * name, so the storage, the key, the default, the documentation
     * and the writability are all declared in one place, at the
     * member declaration. The string facade (set/get by key,
     * options(), print_settings) walks the settings through the
     * SettingBase interface; the solver body reads and writes them
     * like plain members, via the implicit conversion and operator=.
     */

    class SettingBase {
    public:
      SettingBase(const char * key, const char * doc, bool writable)
        : key_(key), doc_(doc), writable_(writable) {}
      virtual ~SettingBase() = default;

      const char * key() const { return key_; }
      const char * doc() const { return doc_; }
      bool writable() const        { return writable_; }

      virtual const char * type() const = 0;
      virtual void print_value(std::ostream & os) const = 0;

    private:
      const char * key_;
      const char * doc_;
      bool writable_;
    };

    class SettingRegistry {
    public:
      void add(const SettingBase * setting) {
        offsets_.push_back(reinterpret_cast<const char *>(setting) -
                           reinterpret_cast<const char *>(this));
      }

      std::vector<SettingBase *> settings() {
        std::vector<SettingBase *> out;
        out.reserve(offsets_.size());
        for(std::ptrdiff_t offset : offsets_)
          out.push_back(reinterpret_cast<SettingBase *>(
              reinterpret_cast<char *>(this) + offset));
        return out;
      }

      std::vector<const SettingBase *> settings() const {
        std::vector<const SettingBase *> out;
        out.reserve(offsets_.size());
        for(std::ptrdiff_t offset : offsets_)
          out.push_back(reinterpret_cast<const SettingBase *>(
              reinterpret_cast<const char *>(this) + offset));
        return out;
      }

    private:
      std::vector<std::ptrdiff_t> offsets_;
    };

    template<typename T>
    class Setting : public SettingBase {
    public:
      using Hook = T (SCFSolver::*)(const T &) const;

      using Source = T (SCFSolver::*)() const;

      Setting(SettingRegistry & registry, const char * key, const char * doc,
              T value, bool writable = true, Hook hook = nullptr,
              Source source = nullptr)
        : SettingBase(key, doc, writable),
          value_(std::move(value)), hook_(hook), source_(source) {
        registry.add(this);
      }

      operator const T & () const { return value_; }
      const T & get() const       { return value_; }
      Hook hook() const           { return hook_; }
      Source source() const       { return source_; }

      Setting & operator=(T v) { value_ = std::move(v); return *this; }
      Setting & operator+=(const T & v) { value_ += v; return *this; }

      const char * type() const override {
        if constexpr (std::is_same_v<T, std::string>) return "string";
        else if constexpr (std::is_integral_v<T>)     return "int";
        else                                          return "real";
      }
      void print_value(std::ostream & os) const override { os << value_; }

    private:
      T value_;
      Hook hook_;
      Source source_;
    };

    friend int operator++(Setting<int> & s, int) {
      int old = s.get();
      s = old + 1;
      return old;
    }


    SettingRegistry settings_;

    Setting<Tbase> convergence_threshold_{
        settings_, "convergence_threshold",
        "DIIS-error convergence threshold", Tbase(1e-7)};

    Setting<Tbase> aufbau_convergence_threshold_{
        settings_, "aufbau_convergence_threshold",
        "occupation outside the Fermi-level window allowed at convergence; "
        "negative disables the check",
        Tbase(1e-6)};

    Setting<Tbase> noise_safety_factor_{
        settings_, "noise_safety_factor",
        "K in effective threshold max(convergence_threshold, K * noise_floor)",
        Tbase(10)};

    Setting<std::string> error_norm_{
        settings_, "error_norm",
        "DIIS error norm; one of rms, fro, inf, 1, 2",
        "rms",
        true,
        &SCFSolver::canonicalise_error_norm_};

    Setting<std::string> methods_{
        settings_, "methods",
        "SCF method mix consumed by run(); e.g. \"DIIS + ODA + LBFGS\", \"DIIS\", \"LCIIS + ODA + CG\", \"ODA + CG\", \"DIIS + ODA + CG\"",
        "DIIS + ODA + LBFGS",
        true,
        &SCFSolver::canonicalise_methods_};

    Setting<Tbase> diis_epsilon_{
        settings_, "diis_epsilon",
        "pure-DIIS blend cutoff", Tbase(1e-1)};

    Setting<Tbase> diis_threshold_{
        settings_, "diis_threshold",
        "A/EDIIS blend cutoff (Garza-Scuseria)", Tbase(1e-4)};

    Setting<Tbase> diis_diagonal_damping_{
        settings_, "diis_diagonal_damping",
        "DIIS matrix diagonal damping", Tbase(0.02)};

    Setting<Tbase> diis_restart_factor_{
        settings_, "diis_restart_factor",
        "DIIS history restart factor", Tbase(1e-4)};

    Setting<int> lciis_maximum_history_{
        settings_, "lciis_maximum_history",
        "history entries LCIIS extrapolates over (0 = no separate cap)", 6};

    Setting<int> lciis_maximum_iterations_{
        settings_, "lciis_maximum_iterations",
        "max Newton iterations in the LCIIS quartic minimisation", 50};

    Setting<Tbase> lciis_convergence_threshold_{
        settings_, "lciis_convergence_threshold",
        "convergence threshold on the LCIIS Newton step norm",
        std::max(Tbase(1e-10),
                 Tbase(100) * std::numeric_limits<Tbase>::epsilon())};

    Setting<Tbase> optimal_damping_threshold_{
        settings_, "optimal_damping_threshold",
        "DIIS error above which ODA takes over", Tbase(1)};

    Setting<Tbase> optimal_damping_degeneracy_threshold_{
        settings_, "optimal_damping_degeneracy_threshold",
        "ODA orbital-degeneracy window (Eh)", Tbase(1e-2)};

    Setting<int> max_oda_refits_{
        settings_, "max_oda_refits",
        "max trust-region refits inside optimal_damping_step after acceptance (0 disables)",
        3};

    Setting<int> maximum_iterations_{
        settings_, "maximum_iterations",
        "outer SCF iteration cap", 128};

    Setting<int> maximum_history_length_{
        settings_, "maximum_history_length",
        "DIIS and L-BFGS history depth", 10};

    Setting<int> oda_restart_steps_{
        settings_, "oda_restart_steps",
        "steps of no DIIS progress before switching to ODA", 5};

    Setting<int> orbital_rotation_steps_after_oda_{
        settings_, "orbital_rotation_steps_after_oda",
        "orbital-rotation steps after each ODA (0 = use last_active_rotation_count)",
        0};

    Setting<Tbase> minimal_gradient_projection_{
        settings_, "minimal_gradient_projection",
        "minimum preconditioned-CG projection on gradient", Tbase(1e-4)};

    Setting<Tbase> initial_level_shift_{
        settings_, "initial_level_shift",
        "orbital-rotation preconditioner floor", Tbase(1e-3)};

    Setting<Tbase> arh_subspace_threshold_{
        settings_, "arh_subspace_threshold",
        "ARH curvature-subspace relative singular-value cutoff",
        Tbase(1e-6)};

    Setting<int> perturbative_occupation_hessian_{
        settings_, "perturbative_occupation_hessian",
        "relaxed occupation Hessian from perturbation theory (0 = relax)",
        1};

    Setting<int> kkt_occupation_refinement_steps_{
        settings_, "kkt_occupation_refinement_steps",
        "sweeps of KKT occupation refinement after the cleanup (0 = off)",
        12};

    Setting<Tbase> kkt_occupation_threshold_{
        settings_, "kkt_occupation_threshold",
        "orbital-energy residual accepted as occupation stationarity",
        Tbase(1e-7)};

    Setting<Tbase> kkt_occupation_probe_{
        settings_, "kkt_occupation_probe",
        "occupation step used to probe the curvature by finite differences",
        Tbase(1e-3)};

    Setting<Tbase> kkt_occupation_trust_radius_{
        settings_, "kkt_occupation_trust_radius",
        "largest occupation change a KKT refinement step may make",
        Tbase(5e-3)};

    Setting<Tbase> arh_occupation_scale_{
        settings_, "arh_occupation_scale",
        "ARH occupation-coordinate weight (<= 0 fits it from the history)",
        Tbase(0)};

    Setting<int> arh_joint_occupations_{
        settings_, "arh_joint_occupations",
        "ARH step moves occupations with the rotations (0 or 1)", 1};

    Setting<Tbase> arh_occupation_trust_radius_{
        settings_, "arh_occupation_trust_radius",
        "largest occupation change the joint ARH step may ask for",
        Tbase(1e-2)};

    Setting<Tbase> level_shift_factor_{
        settings_, "level_shift_factor",
        "level-shift diminution factor", Tbase(2)};

    Setting<Tbase> occupied_threshold_{
        settings_, "occupied_threshold",
        "occupied-orbital detection cutoff", Tbase(1e-6)};

    Setting<Tbase> occupation_change_threshold_{
        settings_, "occupation_change_threshold",
        "occupation-equality tolerance", Tbase(1e-6)};

    Setting<Tbase> density_restart_factor_{
        settings_, "density_restart_factor",
        "history density-diff restart factor", Tbase(1e-4)};

    Setting<int> frozen_occupations_{
        settings_, "frozen_occupations",
        "pin occupations across SCF (0 or 1)", 0};

    Setting<int> verbosity_{
        settings_, "verbosity",
        "0..30", 5};

    Setting<Tbase> noise_floor_{
        settings_, "noise_floor",
        "frozen roundoff floor of DIIS error, populated by run()",
        Tbase(0),
        false};

    Setting<int> relaxed_occupation_refinements_{
        settings_, "relaxed_occupation_refinements",
        "refinement steps taken by the relaxed polytope search",
        0};

    Setting<Tbase> perturbative_relaxation_max_step_{
        settings_, "perturbative_relaxation_max_step",
        "largest predicted rotation the relaxation estimate will trust",
        Tbase(0.1)};

    Setting<int> number_of_fock_evaluations_{
        settings_, "number_of_fock_evaluations",
        "Fock-evaluation counter (reset on initialize_with_*)", 0, false};

    Setting<int> last_polytope_dimension_{
        settings_, "last_polytope_dimension",
        "ODA polytope dimension of the most recent optimal_damping_step",
        0,
        false};

    Setting<int> last_active_rotation_count_{
        settings_, "last_active_rotation_count",
        "active rotations counted by the most recent ODA step", 0, false};

    Setting<int> converged_{
        settings_, "converged",
        "0 or 1 -- re-evaluates the convergence rule now",
        0,
        false,
        nullptr,
        &SCFSolver::converged_as_int_};

    Setting<Tbase> particle_number_error_{
        settings_, "particle_number_error",
        "largest |sum(n) - N| over the particle types -- re-measured now",
        Tbase(0),
        false,
        nullptr,
        &SCFSolver::particle_number_error};

    Setting<Tbase> aufbau_error_{
        settings_, "aufbau_error",
        "largest occupation outside the Fermi-level window -- re-measured now",
        Tbase(0),
        false,
        nullptr,
        &SCFSolver::aufbau_error};

    Setting<Tbase> fermi_level_error_{
        settings_, "fermi_level_error",
        "spread of orbital energies over the fractionally occupied"
        " orbitals -- re-measured now",
        Tbase(0),
        false,
        nullptr,
        &SCFSolver::fermi_level_error};

    std::vector<SettingBase *> all_settings_() {
      return settings_.settings();
    }

    std::vector<const SettingBase *> all_settings_() const {
      return settings_.settings();
    }


    /* Internal data section */
    size_t number_of_blocks_;
    OrbitalHistory<Torb, Tbase> orbital_history_;
    OrbitalOccupations<Tbase> orbital_occupations_;

    mutable size_t next_history_index_ = 0;

    mutable std::map<size_t, std::vector<Matrix<Torb>>> diis_commutator_cache_;

    mutable std::map<std::pair<size_t, size_t>, Tbase> trace_DF_cache_;
    mutable std::map<std::pair<size_t, size_t>, Tbase> diis_matrix_cache_;
    mutable std::map<std::pair<size_t, size_t>, Tbase> density_diff_cache_;

    struct PseudoCanonCache {
      bool valid = false;
      bool has_vectors = false;
      bool has_F_pseudo = false;
      size_t history_index = 0;
      Tbase occ_tol = Tbase(0);
      Orbitals<Torb> C_pseudo;
      OrbitalEnergies<Tbase> eps;
      FockMatrix<Torb> F_pseudo;
    };
    mutable PseudoCanonCache pseudo_canon_cache_;

    bool last_oda_via_collapsed_ = false;

    Tbase old_energy_ = Tbase(0);

    Vector<Tbase> previous_orbital_gradient_;
    Vector<Tbase> previous_orbital_direction_;
    std::vector<OrbitalRotation> previous_orbital_dofs_;

    struct LBFGSState {
      std::deque<Vector<Tbase>> s;
      std::deque<Vector<Tbase>> y;
      std::deque<Tbase> rho;
      Vector<Tbase> pending_s;
      Vector<Tbase> pending_g;
      std::vector<OrbitalRotation> history_dofs;
    };
    LBFGSState lbfgs_;

    using SkeletonOccupations =
        std::vector<std::vector<std::vector<Vector<Tbase>>>>;

    struct AllowedMethods {
      bool diis = false, oda = false, cg = false, lbfgs = false, arh = false;
      bool lciis = false;
      bool orbital_rotation() const { return cg || lbfgs || arh; }
      bool any() const { return diis || oda || orbital_rotation(); }
    };

    static AllowedMethods parse_method_string(const std::string & methods) {
      AllowedMethods allowed;
      std::string s = methods;
      std::transform(s.begin(), s.end(), s.begin(),
                     [](unsigned char c){ return std::tolower(c); });
      std::istringstream iss(s);
      std::string token;
      // Tracked separately from allowed.diis: the LCIIS token also
      // enables the DIIS step, so the two have to be distinguishable
      // afterwards to catch a request for both.
      bool diis_token = false, lciis_token = false;
      while(std::getline(iss, token, '+')) {
        while(!token.empty() && std::isspace((unsigned char)token.front()))
          token.erase(token.begin());
        while(!token.empty() && std::isspace((unsigned char)token.back()))
          token.pop_back();
        if(token.empty()) continue;
        if(token == "diis") diis_token = true;
        else if(token == "lciis") lciis_token = true;
        else if(token == "oda") allowed.oda = true;
        else if(token == "cg") allowed.cg = true;
        else if(token == "lbfgs") allowed.lbfgs = true;
        else if(token == "arh") allowed.arh = true;
        else throw std::logic_error("Unknown method '" + token
            + "' in methods string '" + methods
            + "' (allowed: DIIS, LCIIS, ODA, CG, LBFGS, ARH)");
      }
      // LCIIS is not a step of its own: it substitutes its quartic
      // solve for Pulay's CDIIS solve inside the one extrapolation
      // step. Asking for both would therefore silently discard the
      // DIIS request, so refuse it instead.
      if(diis_token && lciis_token)
        throw std::logic_error("Both DIIS and LCIIS requested in methods"
            " string '" + methods + "': LCIIS replaces the CDIIS"
            " coefficients within the same extrapolation step rather than"
            " adding a step, so the combination is ambiguous. Ask for"
            " exactly one of them.");
      allowed.lciis = lciis_token;
      allowed.diis = diis_token || lciis_token;

      // Same story one level down: CG, L-BFGS and ARH are three ways
      // to take the one orbital-rotation step, and the step picks a
      // single one, so listing two would silently drop whichever lost.
      {
        std::vector<std::string> rotation_tokens;
        if(allowed.cg) rotation_tokens.push_back("CG");
        if(allowed.lbfgs) rotation_tokens.push_back("LBFGS");
        if(allowed.arh) rotation_tokens.push_back("ARH");
        if(rotation_tokens.size() > 1) {
          std::string names = rotation_tokens[0];
          for(size_t i = 1; i + 1 < rotation_tokens.size(); i++)
            names += ", " + rotation_tokens[i];
          names += " and " + rotation_tokens.back();
          throw std::logic_error(names + " all requested in methods"
              " string '" + methods + "': they are alternative"
              " implementations of the one orbital-rotation step, not"
              " steps that can both run, so the combination is ambiguous."
              " Ask for exactly one of them.");
        }
      }

      if(!allowed.any())
        throw std::logic_error("No methods enabled in '" + methods + "'");
      return allowed;
    }

    static std::string to_upper_copy(const std::string & s) {
      std::string out = s;
      std::transform(out.begin(), out.end(), out.begin(),
                     [](unsigned char c){ return std::toupper(c); });
      return out;
    }

    /* Internal functions */
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 3, 4)))
#endif
    void log_(int level, const char * fmt, ...) const {
      if(verbosity_ < level) return;
      va_list args1;
      va_start(args1, fmt);
      va_list args2;
      va_copy(args2, args1);
      int n = std::vsnprintf(nullptr, 0, fmt, args1);
      va_end(args1);
      if(n < 0) { va_end(args2); return; }
      std::string msg((size_t) n + 1, '\0');
      std::vsnprintf(msg.data(), (size_t) n + 1, fmt, args2);
      va_end(args2);
      msg.resize((size_t) n);  // trim trailing NUL
      if(logger_) logger_(level, msg);
      else       std::fputs(msg.c_str(), stdout);
    }

    void log_flush_() const {
      if(!logger_) std::fflush(stdout);
    }

    class LogStream {
    public:
      LogStream(const SCFSolver * s, int level)
        : solver_(s), level_(level), enabled_(s && s->verbosity_ >= level) {}
      LogStream(const LogStream &) = delete;
      LogStream & operator=(const LogStream &) = delete;
      LogStream(LogStream && o) noexcept
        : solver_(o.solver_), level_(o.level_),
          enabled_(o.enabled_), oss_(std::move(o.oss_)) {
        o.enabled_ = false;  // moved-from doesn't flush
      }
      ~LogStream() {
        if(!enabled_) return;
        std::string s = oss_.str();
        if(solver_->logger_) solver_->logger_(level_, s);
        else                 std::fputs(s.c_str(), stdout);
      }
      template <class T>
      LogStream & operator<<(const T & v) {
        if(enabled_) oss_ << v;
        return *this;
      }
      // Handle io manipulators such as std::endl / std::flush.
      LogStream & operator<<(std::ostream & (*manip)(std::ostream &)) {
        if(enabled_) oss_ << manip;
        return *this;
      }
      bool enabled() const { return enabled_; }
      std::ostream & stream() { return oss_; }
    private:
      const SCFSolver * solver_;
      int level_;
      bool enabled_;
      std::ostringstream oss_;
    };

    LogStream log_stream_(int level) const {
      return LogStream(this, level);
    }

    bool empty_block(size_t iblock) const {
      // Check if Fock matrix has zero dimension
      if(iblock>=std::get<0>(orbital_history_[0]).first.size())
        throw std::logic_error("Trying to check empty block for nonexistent index!\n");
      return std::get<1>(orbital_history_[0]).second[iblock].size() == 0;
    }

    std::vector<Matrix<Torb>> build_density_blocks_(
        const DensityMatrix<Torb,Tbase> & dm) const {
      const auto & orbitals = dm.first;
      const auto & occupations = dm.second;
      std::vector<Matrix<Torb>> blocks(orbitals.size());
      const Index nblocks = static_cast<Index>(orbitals.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks > 1)
#endif
      for(Index iblock=0; iblock<nblocks; iblock++) {
        const size_t ub = static_cast<size_t>(iblock);
        if(empty_block(ub))
          continue;
        blocks[ub] = build_density_block_(
            orbitals[ub], occupations[ub],
            maximum_occupation_(ub));
      }
      return blocks;
    }

    Matrix<Torb> get_density_matrix_block(size_t ihist, size_t iblock) const {
      return build_density_block_(
          get_orbital_block(ihist, iblock),
          get_orbital_occupation_block(ihist, iblock),
          maximum_occupation_(iblock));
    }

    Tbase tr_of_adjoint_product_(const Matrix<Torb> & A,
                                 const Matrix<Torb> & B) const {
      if(A.rows() != B.rows() || A.cols() != B.cols())
        throw std::logic_error("Dimension mismatch in tr_of_adjoint_product_!\n");
      return std::real(
          Eigen::Map<const Vector<Torb>>(A.data(), A.size())
              .dot(Eigen::Map<const Vector<Torb>>(B.data(), B.size())));
    }

    void active_natural_orbitals_(
        const OrbitalBlock<Torb> & C,
        const OrbitalBlockOccupations<Tbase> & n,
        Tbase max_occ,
        Matrix<Torb> & C_active,
        Vector<Tbase> & n_active) const {
      const Tbase tol =
          Tbase(10) * max_occ * std::numeric_limits<Tbase>::epsilon();
      Index count = 0;
      for(Index k = 0; k < n.size(); k++)
        if(std::abs(n(k)) > tol) ++count;
      C_active.resize(C.rows(), count);
      n_active.resize(count);
      Index col = 0;
      for(Index k = 0; k < n.size(); k++) {
        if(std::abs(n(k)) > tol) {
          C_active.col(col) = C.col(k);
          n_active(col) = n(k);
          ++col;
        }
      }
    }

    Matrix<Torb> build_density_block_(
        const OrbitalBlock<Torb> & C,
        const OrbitalBlockOccupations<Tbase> & n,
        Tbase max_occ) const {
      Matrix<Torb> C_active;
      Vector<Tbase> n_active;
      active_natural_orbitals_(C, n, max_occ, C_active, n_active);
      if(n_active.size() == 0)
        return Matrix<Torb>::Zero(C.rows(), C.rows());
      return C_active * n_active.asDiagonal() * C_active.adjoint();
    }

    OrbitalBlock<Torb> get_orbital_block(size_t ihist, size_t iblock) const {
      if(ihist>=orbital_history_.size())
        throw std::logic_error("Trying to access orbitals for nonexistent history member!\n");
      if(iblock>=std::get<0>(orbital_history_[ihist]).first.size())
        throw std::logic_error("Trying to access orbitals for nonexistent block index!\n");
      return std::get<0>(orbital_history_[ihist]).first[iblock];
    }

    OrbitalBlockOccupations<Tbase> get_orbital_occupation_block(size_t ihist, size_t iblock) const {
      if(ihist>=orbital_history_.size())
        throw std::logic_error("Trying to access orbital occupations for nonexistent history member!\n");
      if(iblock>=std::get<0>(orbital_history_[ihist]).first.size())
        throw std::logic_error("Trying to access orbital occupations for nonexistent block index!\n");
      return std::get<0>(orbital_history_[ihist]).second[iblock];
    }

    Tbase get_lowest_energy_after_index(size_t index=0) const {
      bool initialized = false;
      Tbase lowest_energy;
      for(size_t i=0;i<orbital_history_.size();i++) {
        if(get_index(i) > index) {
          if(not initialized) {
            initialized=true;
            lowest_energy = get_energy(i);
          } else {
            lowest_energy = std::min(lowest_energy, get_energy(i));
          }
        }
      }
      if(initialized)
        return lowest_energy;
      else {
        print_history();
        log_flush_();
        std::ostringstream oss;
        oss << "Did not find any entries with index greater than " << index << "!\n";
        throw std::logic_error(oss.str());
      }
    }

    size_t get_index(size_t ihist=0) const {
      if(ihist>=orbital_history_.size())
        throw std::logic_error("Trying to access index for nonexistent history member!\n");
      return std::get<2>(orbital_history_[ihist]);
    }

    size_t largest_index() const {
      size_t index = get_index(0);
      for(size_t i=1;i<orbital_history_.size();i++) {
        index = std::max(index, get_index(i));
      }
      return index;
    }

    IndexVector matrix_dimension() const {
      const auto & fock = std::get<1>(orbital_history_[0]).second;
      IndexVector dim(fock.size());
      for(size_t i=0;i<fock.size();i++)
        dim(i) = fock[i].cols();
      return dim;
    }

    Matrix<Torb> get_fock_matrix_block(size_t ihist, size_t iblock) const {
      return std::get<1>(orbital_history_[ihist]).second[iblock];
    }

    Vector<Tbase> vectorise(const Matrix<Torb> & mat) const {
      return vectorise_real_imag(mat);
    }

    Vector<Tbase> vectorise(const std::vector<Matrix<Torb>> & mat) const {
      std::vector<Vector<Tbase>> vectors(mat.size());
      for(size_t iblock=0;iblock<mat.size();iblock++) {
        if(mat[iblock].size()==0)
          continue;
        vectors[iblock]=vectorise(mat[iblock]);
      }
      // join_columns skips zero-length parts, so empty blocks need no
      // special-casing in the concatenation.
      return join_columns(vectors);
    }

    Matrix<Torb> matricise(const Vector<Tbase> & vec, size_t nrows, size_t ncols) const {
      if constexpr (!Eigen::NumTraits<Torb>::IsComplex) {
        if(vec.size() != (Index)(nrows*ncols)) {
          std::ostringstream oss;
          oss << "Matricise error: expected " << nrows*ncols << " elements for " << nrows << " x " << ncols << " real matrix, but got " << vec.size() << " instead!\n";
          throw std::logic_error(oss.str());
        }
        return Eigen::Map<const Matrix<Torb>>(vec.data(), nrows, ncols);
      } else {
        if(vec.size() != (Index)(2*nrows*ncols)) {
          std::ostringstream oss;
          oss << "Matricise error: expected " << 2*nrows*ncols << " elements for " << nrows << " x " << ncols << " complex matrix, but got " << vec.size() << " instead!\n";
          throw std::logic_error(oss.str());
        }

        Eigen::Map<const Matrix<Tbase>> real_part(vec.data(), nrows, ncols);
        Eigen::Map<const Matrix<Tbase>> imag_part(vec.data()+nrows*ncols, nrows, ncols);
        Matrix<Torb> mat = real_part.template cast<Torb>()
                        + imag_part.template cast<Torb>() * std::complex<Tbase>(Tbase{0}, Tbase{1});
        return mat;
      }
    }

    std::vector<Matrix<Torb>> matricise(const Vector<Tbase> & vec, const IndexVector & dim) const {
      std::vector<Matrix<Torb>> mat(dim.size());
      size_t ioff = 0;
      for(Index iblock=0; iblock<dim.size(); iblock++) {
        if(dim(iblock)==0)
          continue;
        size_t sz = (size_t)dim(iblock) * (size_t)dim(iblock);
        if constexpr (Eigen::NumTraits<Torb>::IsComplex) {
          sz *= 2;
        }
        mat[iblock] = matricise(vec.segment(ioff, sz), dim(iblock), dim(iblock));
        ioff += sz;
      }
      return mat;
    }

    void invalidate_pseudo_canon_cache_() const {
      pseudo_canon_cache_.valid = false;
      pseudo_canon_cache_.has_vectors = false;
      pseudo_canon_cache_.has_F_pseudo = false;
      pseudo_canon_cache_.C_pseudo.clear();
      pseudo_canon_cache_.eps.clear();
      pseudo_canon_cache_.F_pseudo.clear();
    }

    void clear_diis_caches_() const {
      diis_commutator_cache_.clear();
      trace_DF_cache_.clear();
      diis_matrix_cache_.clear();
      density_diff_cache_.clear();
      invalidate_pseudo_canon_cache_();
    }

    void prune_diis_caches_() const {
      std::vector<size_t> live;
      live.reserve(orbital_history_.size());
      for(size_t i = 0; i < orbital_history_.size(); i++)
        live.push_back(get_index(i));
      std::sort(live.begin(), live.end());
      auto is_live = [&live](size_t idx) {
        return std::binary_search(live.begin(), live.end(), idx);
      };
      for(auto it = diis_commutator_cache_.begin(); it != diis_commutator_cache_.end(); )
        it = is_live(it->first) ? std::next(it) : diis_commutator_cache_.erase(it);
      auto prune_pair_keyed = [&is_live](auto & cache) {
        for(auto it = cache.begin(); it != cache.end(); )
          it = (is_live(it->first.first) && is_live(it->first.second))
                 ? std::next(it) : cache.erase(it);
      };
      prune_pair_keyed(trace_DF_cache_);
      prune_pair_keyed(diis_matrix_cache_);
      prune_pair_keyed(density_diff_cache_);
      if(pseudo_canon_cache_.valid &&
         (orbital_history_.empty() || get_index(0) != pseudo_canon_cache_.history_index))
        invalidate_pseudo_canon_cache_();
    }

    static std::pair<size_t, size_t> sorted_pair_(size_t a, size_t b) {
      return a <= b ? std::make_pair(a, b) : std::make_pair(b, a);
    }

    Matrix<Torb> commutator_block_(size_t ihist_fock, size_t ihist_density,
                                   size_t iblock) const {
      auto F = get_fock_matrix_block(ihist_fock, iblock);
      Matrix<Torb> F_sym = (Tbase(1)/Tbase(2)) * (F + F.adjoint());

      Matrix<Torb> C_active;
      Vector<Tbase> n_active;
      active_natural_orbitals_(get_orbital_block(ihist_density, iblock),
                               get_orbital_occupation_block(ihist_density, iblock),
                               maximum_occupation_(iblock),
                               C_active, n_active);
      if(n_active.size() == 0)
        return Matrix<Torb>::Zero(F_sym.rows(), F_sym.cols());

      Matrix<Torb> FC = F_sym * C_active;                  // O(N^2 * k)
      Matrix<Torb> FP = FC * n_active.asDiagonal()
                     * C_active.adjoint();                 // O(N^2 * k)
      // PF = (FP)^dagger since F and D are Hermitian.
      return FP - FP.adjoint();
    }

    std::vector<Matrix<Torb>> &
    ensure_commutator_cache_entry_(size_t ihist) const {
      const size_t idx = get_index(ihist);
      auto & blocks = diis_commutator_cache_[idx];
      if(blocks.empty())
        blocks.resize(number_of_blocks_);
      return blocks;
    }

    const Matrix<Torb> &
    diis_commutator_cached_(size_t ihist, size_t iblock) const {
      auto & blocks = ensure_commutator_cache_entry_(ihist);
      if(blocks[iblock].size() != 0)
        return blocks[iblock];
      blocks[iblock] = commutator_block_(ihist, ihist, iblock);
      return blocks[iblock];
    }

    Tbase trace_DF_cached_(size_t ihist_a, size_t ihist_b) const {
      const size_t idx_a = get_index(ihist_a);
      const size_t idx_b = get_index(ihist_b);
      const auto key = std::make_pair(idx_a, idx_b);
      auto it = trace_DF_cache_.find(key);
      if(it != trace_DF_cache_.end()) return it->second;
      const Index nblocks = static_cast<Index>(number_of_blocks_);
      std::vector<Tbase> block_tr(number_of_blocks_, Tbase(0));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks > 1)
#endif
      for(Index iblock = 0; iblock < nblocks; iblock++) {
        const size_t ub = static_cast<size_t>(iblock);
        if(empty_block(ub)) continue;
        block_tr[ub] = tr_of_adjoint_product_(
            get_density_matrix_block(ihist_a, ub),
            get_fock_matrix_block(ihist_b, ub));
      }
      Tbase tr = Tbase(0);
      for(size_t iblock = 0; iblock < number_of_blocks_; iblock++)
        tr += block_tr[iblock];
      trace_DF_cache_[key] = tr;
      return tr;
    }

    Matrix<Torb> diis_residual(size_t ihist, size_t iblock) const {
      // FPS - SPF (S = I) commutator lives on the cache with the
      // ``FP - PF`` sign convention. Project into the current
      // reference natural orbitals so the L^infty norm stays
      // basis-independent, matching the pre-cache semantics.
      const Matrix<Torb> & X = diis_commutator_cached_(ihist, iblock);
      auto C = get_orbital_block(0, iblock);
      return C.adjoint() * X * C;
    }

    std::vector<Matrix<Torb>> diis_residual(size_t ihist) const {
      std::vector<Matrix<Torb>> residuals(number_of_blocks_);
      auto & X_blocks = ensure_commutator_cache_entry_(ihist);
      const auto & C0 = std::get<0>(orbital_history_[0]).first;
      const Index nblocks = static_cast<Index>(number_of_blocks_);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks > 1)
#endif
      for(Index iblock=0; iblock<nblocks; iblock++) {
        const size_t ub = static_cast<size_t>(iblock);
        if(empty_block(ub))
          continue;
        if(X_blocks[ub].size() == 0)
          X_blocks[ub] = commutator_block_(ihist, ihist, ub);
        residuals[ub] = C0[ub].adjoint() * X_blocks[ub] * C0[ub];
      }
      return residuals;
    }

    Vector<Tbase> diis_error_vector(size_t ihist, size_t iblock) const {
      return vectorise(diis_residual(ihist, iblock));
    }

    Vector<Tbase> diis_error_vector(size_t ihist) const {
      // Compute all block residuals (in parallel when OpenMP is active),
      // then vectorise and log sequentially.
      auto residuals = diis_residual(ihist);
      std::vector<Vector<Tbase>> error_vectors(number_of_blocks_);
      for(size_t iblock = 0; iblock<number_of_blocks_;iblock++) {
        error_vectors[iblock] = vectorise(residuals[iblock]);
        log_(20, "ihist %i block %i error vector norm %e\n", (int) ihist, (int) iblock, (double) (norm(error_vectors[iblock])));
        log_stream_(30) << error_vectors[iblock] << std::endl;
      }

      // Compound error vector. join_columns skips zero-length parts
      // and gets the offset bookkeeping right by construction, so the
      // hand-rolled offset loop and its "Indexing error!" assertion
      // are no longer needed.
      return join_columns(error_vectors);
    }

    Tbase compute_noise_floor() const {
      const Tbase eps = std::numeric_limits<Tbase>::epsilon();
      std::vector<Matrix<Torb>> mock(number_of_blocks_);
      for(size_t iblock=0; iblock<number_of_blocks_; iblock++) {
        if(empty_block(iblock))
          continue;
        auto F = get_fock_matrix_block(0, iblock);
        Index n = F.rows();
        Tbase per_elem = eps * F.norm();
        Torb seed;
        if constexpr (Eigen::NumTraits<Torb>::IsComplex)
          // Load both real and imag halves of vectorise_real_imag so
          // the clamp is not looser for complex than for real.
          seed = Torb(per_elem, per_elem);
        else
          seed = Torb(per_elem);
        mock[iblock] = Matrix<Torb>::Constant(n, n, seed);
      }
      return norm(vectorise(mock));
    }

    Tbase effective_convergence_threshold_() const {
      return std::max<Tbase>(convergence_threshold_,
                             noise_safety_factor_ * noise_floor_);
    }

    Tbase minimum_useful_descent_() const {
      return effective_convergence_threshold_() / Tbase(10);
    }

    Tbase diis_error_matrix_element(size_t ihist, size_t jhist) const {
      // dot(e_i, e_j) = Re(tr((C^dagger X_i C)^dagger (C^dagger X_j C))).
      // C is unitary (full natural-orbital basis) so this reduces to
      //   Re(tr(X_i^dagger X_j)) = -Re(tr(X_i X_j))
      // using the anti-Hermitian property X^dagger = -X. Both factors
      // and the resulting scalar are cached by the entries' stable
      // iteration indices; a matrix element only re-touches the
      // commutator cache when it hasn't been seen before.
      const auto key = sorted_pair_(get_index(ihist), get_index(jhist));
      auto it = diis_matrix_cache_.find(key);
      if(it != diis_matrix_cache_.end()) return it->second;
      auto & Xi_blocks = ensure_commutator_cache_entry_(ihist);
      auto & Xj_blocks = ensure_commutator_cache_entry_(jhist);
      const Index nblocks = static_cast<Index>(number_of_blocks_);
      std::vector<Tbase> block_el(number_of_blocks_, Tbase(0));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks > 1)
#endif
      for(Index iblock=0; iblock<nblocks; iblock++) {
        const size_t ub = static_cast<size_t>(iblock);
        if(empty_block(ub))
          continue;
        if(Xi_blocks[ub].size() == 0)
          Xi_blocks[ub] = commutator_block_(ihist, ihist, ub);
        if(ihist != jhist && Xj_blocks[ub].size() == 0)
          Xj_blocks[ub] = commutator_block_(jhist, jhist, ub);
        block_el[ub] = tr_of_adjoint_product_(Xi_blocks[ub], Xj_blocks[ub]);
      }
      Tbase el=Tbase(0);
      for(size_t iblock=0; iblock<number_of_blocks_; iblock++)
        el += block_el[iblock];
      diis_matrix_cache_[key] = el;
      return el;
    }

    Matrix<Tbase> diis_error_matrix(const std::vector<size_t> & mask) const {
      // The error matrix is given by the orbital gradient dot products
      const size_t N=mask.size();
      Matrix<Tbase> B = Matrix<Tbase>::Zero(N,N);

      for(size_t ihist=0; ihist<N; ihist++) {
        for(size_t jhist=0; jhist<=ihist; jhist++) {
          B(ihist, jhist) = B(jhist, ihist) = diis_error_matrix_element(mask[ihist], mask[jhist]);
        }
      }
      return B;
    }

    Vector<Tbase> diis_error_matrix_diagonal() const {
      Vector<Tbase> B = Vector<Tbase>::Zero(orbital_history_.size());
      for(Index ihist=0; ihist<B.size(); ihist++) {
        B(ihist) = diis_error_matrix_element(ihist, ihist);
      }
      return B;
    }

    Matrix<Tbase> diis_error_matrix() const {
      std::vector<size_t> mask(orbital_history_.size());
      for(size_t i=0;i<mask.size();i++)
        mask[i]=i;
      return diis_error_matrix(mask);
    }

    Vector<Tbase> diis_weights() const {
      // Only use reference points with error residuals that are sufficiently small
      std::vector<size_t> history_mask(orbital_history_.size());
      for(size_t i=0;i<history_mask.size();i++)
        history_mask[i]=i;
      Vector<Tbase> residuals(history_mask.size());
      for(Index i=0;i<residuals.size();i++)
        residuals(i) = diis_error_matrix_element(history_mask[i], history_mask[i]);
      Tbase min_residual = residuals.minCoeff();
      for(size_t i=history_mask.size()-1;i<history_mask.size();i--)
        // Criterion from Chupin et al, 2012
        if(residuals(i)*diis_restart_factor_ > min_residual)
          history_mask.erase(history_mask.begin()+i);
      size_t nrestart = orbital_history_.size()-history_mask.size();
      if(nrestart>0)
        log_(10, "Removed %i entries corresponding to large DIIS errors\n", (int) nrestart);

      // Set up the DIIS error matrix
      const size_t N=history_mask.size();
      Matrix<Tbase> B = Matrix<Tbase>::Constant(N+1, N+1, Tbase(-Tbase(1)));
      B.block(0, 0, N, N) = diis_error_matrix(history_mask);
      B(N,N)=Tbase(0);

      // Apply the diagonal damping
      B.block(0, 0, N, N).diagonal() *= Tbase(1)+diis_diagonal_damping_;

      // To improve numerical conditioning, scale entries of error
      // matrix such that the last diagonal element is one; Eckert et
      // al, J. Comput. Chem 18. 1473-1483 (1997)
      Vector<Tbase> Bdiag(B.diagonal());
      Tbase diagmin = Bdiag.head(N).minCoeff();
      if(diagmin != Tbase(0))
        B.block(0, 0, N, N) /= diagmin;

      // Right-hand side of equation is
      Vector<Tbase> rh = Vector<Tbase>::Zero(N+1);
      rh(N)=-Tbase(1);

      // Solve the equation
      Vector<Tbase> sol = B.colPivHouseholderQr().solve(rh);
      Vector<Tbase> diis_weights = sol.head(N);

      // Pad to full space
      Vector<Tbase> diis_weights_full = Vector<Tbase>::Zero(orbital_history_.size());
      for(size_t i=0;i<history_mask.size();i++)
        diis_weights_full[history_mask[i]] = diis_weights[i];

      return diis_weights_full;
    }
    size_t lciis_subspace_size_() const {
      size_t M = orbital_history_.size();
      if(lciis_maximum_history_ > 0)
        M = std::min(M, (size_t) lciis_maximum_history_);
      return M;
    }

    std::vector<Tbase> lciis_tensor_(size_t M) const {
      // Mixed commutators A[i*M + j] = [F_i, D_j], per block. This is
      // the memory high-water mark of LCIIS: M^2 blocks of n_basis^2,
      // which is why lciis_maximum_history exists as a separate cap
      // from maximum_history_length.
      std::vector<std::vector<Matrix<Torb>>> A(M * M);
      for(size_t i = 0; i < M; i++)
        for(size_t j = 0; j < M; j++) {
          auto & Aij = A[i * M + j];
          Aij.resize(number_of_blocks_);
          for(size_t iblock = 0; iblock < number_of_blocks_; iblock++) {
            if(empty_block(iblock))
              continue;
            Aij[iblock] = commutator_block_(i, j, iblock);
          }
        }

      // T_ijkl = tr(A_ij^dagger A_kl). The commutators are
      // anti-Hermitian, so A^dagger = -A and the Frobenius inner
      // product is -Re tr(A_ij A_kl) -- the same identity
      // diis_error_matrix_element uses on the diagonal.
      //
      // T_ijkl = T_klij because swapping the pairs conjugates the
      // trace and we keep only the real part, so half the pair
      // combinations come for free.
      const size_t M2 = M * M;
      std::vector<Tbase> T(M2 * M2, Tbase(0));
      for(size_t ij = 0; ij < M2; ij++)
        for(size_t kl = ij; kl < M2; kl++) {
          Tbase el = Tbase(0);
          for(size_t iblock = 0; iblock < number_of_blocks_; iblock++) {
            if(empty_block(iblock))
              continue;
            el += tr_of_adjoint_product_(A[ij][iblock], A[kl][iblock]);
          }
          T[ij * M2 + kl] = el;
          T[kl * M2 + ij] = el;
        }

      // Symmetrise over all 24 permutations of (i,j,k,l).
      static const int perm[24][4] = {
        {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
        {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
        {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
        {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}};
      std::vector<Tbase> S(T.size(), Tbase(0));
      size_t idx[4];
      for(idx[0] = 0; idx[0] < M; idx[0]++)
        for(idx[1] = 0; idx[1] < M; idx[1]++)
          for(idx[2] = 0; idx[2] < M; idx[2]++)
            for(idx[3] = 0; idx[3] < M; idx[3]++) {
              Tbase acc = Tbase(0);
              for(const auto & p : perm)
                acc += T[((idx[p[0]] * M + idx[p[1]]) * M
                          + idx[p[2]]) * M + idx[p[3]]];
              S[((idx[0] * M + idx[1]) * M + idx[2]) * M + idx[3]]
                  = acc / Tbase(24);
            }
      return S;
    }

    Vector<Tbase> lciis_weights() const {
      const Vector<Tbase> cdiis = diis_weights();
      const size_t M = lciis_subspace_size_();
      // With one entry the constraint fixes c entirely.
      if(M < 2)
        return cdiis;

      const std::vector<Tbase> S = lciis_tensor_(M);
      const size_t M2 = M * M;

      // Seed from CDIIS restricted to the leading M entries,
      // renormalised so the constraint holds exactly at the start.
      Vector<Tbase> c = cdiis.head(M);
      const Tbase csum = c.sum();
      if(!(std::abs(csum) > std::numeric_limits<Tbase>::epsilon()))
        return cdiis;
      c /= csum;

      auto quartic_value = [&](const Vector<Tbase> & x) {
        Tbase f = Tbase(0);
        for(size_t i = 0; i < M; i++)
          for(size_t j = 0; j < M; j++)
            for(size_t k = 0; k < M; k++)
              for(size_t l = 0; l < M; l++)
                f += S[((i * M + j) * M + k) * M + l]
                     * x(i) * x(j) * x(k) * x(l);
        return f;
      };

      Tbase lambda = Tbase(0);
      Tbase f_current = quartic_value(c);
      bool converged = false;

      for(int iter = 0; iter < lciis_maximum_iterations_; iter++) {
        // Contract S with c twice to get the Hessian, then once more
        // for the gradient: H_ij = 12 sum_kl S_ijkl c_k c_l and
        // g_i = (1/3) sum_j H_ij c_j, using Euler's identity for the
        // homogeneous quartic (H c = 3 g) so the gradient costs
        // O(M^2) rather than a third O(M^3) contraction.
        Matrix<Tbase> H = Matrix<Tbase>::Zero(M, M);
        for(size_t i = 0; i < M; i++)
          for(size_t j = 0; j < M; j++) {
            Tbase acc = Tbase(0);
            for(size_t k = 0; k < M; k++)
              for(size_t l = 0; l < M; l++)
                acc += S[((i * M + j) * M + k) * M + l] * c(k) * c(l);
            H(i, j) = Tbase(12) * acc;
          }
        const Vector<Tbase> g = (H * c) / Tbase(3);

        // Bordered KKT system, with the quartic block brought to the
        // border's scale.
        //
        // H is quartic in the error matrices and the border rows are
        // exactly one, so the two differ by whatever power of the DIIS
        // error the iteration currently sits at. ColPivHouseholderQR
        // measures its pivots against the largest of them: once
        // ||H|| drops below the working epsilon the whole H block falls
        // under a threshold set by the border, the rank test calls a
        // perfectly good system singular, and LCIIS hands every call
        // back to CDIIS from about ||r|| ~ eps^(1/4) down -- 1e-4 in
        // double, 1e-2 in float, which is the entire range it exists to
        // improve on.
        //
        // Dividing the first block row by that scale leaves the
        // solution untouched and puts the pivots on one footing. The
        // multiplier comes back in the same units, so it is scaled on
        // the way out.
        const Tbase Hscale = std::max(H.cwiseAbs().maxCoeff(),
                                      std::numeric_limits<Tbase>::min());
        Matrix<Tbase> K = Matrix<Tbase>::Zero(M + 1, M + 1);
        K.block(0, 0, M, M) = H / Hscale;
        K.block(0, M, M, 1) = Vector<Tbase>::Ones(M);
        K.block(M, 0, 1, M) = Vector<Tbase>::Ones(M).transpose();
        Vector<Tbase> rhs(M + 1);
        rhs.head(M) = -(g + lambda * Vector<Tbase>::Ones(M)) / Hscale;
        rhs(M) = -(c.sum() - Tbase(1));

        Eigen::ColPivHouseholderQR<Matrix<Tbase>> qr(K);
        if(qr.rank() < (Index) (M + 1))
          break;                       // singular KKT: keep CDIIS
        const Vector<Tbase> step = qr.solve(rhs);
        if(has_nan(step) || has_inf(step))
          break;

        c += step.head(M);
        lambda += Hscale * step(M);

        const Tbase f_new = quartic_value(c);
        const Tbase step_norm = step.head(M).norm();
        log_(10, "LCIIS iteration %i: f = %e, step norm %e\n",
             (int) iter, (double) f_new, (double) step_norm);
        if(step_norm <= lciis_convergence_threshold_) {
          converged = true;
          f_current = f_new;
          break;
        }
        f_current = f_new;
      }

      if(!converged) {
        log_(5, "LCIIS did not converge in %i iterations; "
                "falling back to CDIIS weights.\n",
             (int) lciis_maximum_iterations_);
        return cdiis;
      }
      if(has_nan(c) || has_inf(c)) {
        log_(5, "LCIIS produced a non-finite solution; "
                "falling back to CDIIS weights.\n");
        return cdiis;
      }
      // A negative minimum is numerically impossible for a squared
      // norm and signals that the quartic model has been corrupted.
      if(f_current < Tbase(0)) {
        log_(5, "LCIIS target function went negative (%e); "
                "falling back to CDIIS weights.\n", (double) f_current);
        return cdiis;
      }

      // Pad back to the full history length: entries beyond the LCIIS
      // subspace get zero weight.
      Vector<Tbase> weights = Vector<Tbase>::Zero(orbital_history_.size());
      weights.head(M) = c;
      return weights;
    }

    Vector<Tbase> aediis_weights(const Vector<Tbase> & b, const Matrix<Tbase> & A) const {
      if(b.size()==1) {
        // Nothing to optimize
        return Vector<Tbase>::Ones(b.size());
      }

      // Parameters
      const size_t max_iter = 1000000;
      const Tbase df_tol = Tbase(1e-8);

      std::function<Tbase(const Vector<Tbase> & x)> fx = [b, A](const Vector<Tbase> & x) {
        return Tbase(1)/Tbase(2)*(x.transpose()*A*x).value() + b.dot(x);
      };

      std::function<Tbase(const Vector<Tbase> &, const Vector<Tbase> &)> optimal_step = [b, A](const Vector<Tbase> & current_direction, const Vector<Tbase> & x) {
        return -((current_direction.transpose()*A*x).value() + b.dot(current_direction))
               / (current_direction.transpose()*A*current_direction).value();
      };

      std::vector<Vector<Tbase>> xguess;
      // Center point
      xguess.push_back(Vector<Tbase>::Constant(b.size(), Tbase(1)/b.size()));
      // "Gauss" points
      for(Index i=0;i<b.size();i++) {
        Vector<Tbase> xtr = Vector<Tbase>::Constant(b.size(), Tbase(1)/(b.size()+2));
        xtr(i) *= 3;
        xguess.push_back(xtr);
      }
      // End points
      for(Index i=0;i<b.size();i++) {
        Vector<Tbase> xtr = Vector<Tbase>::Zero(b.size());
        xtr(i) = Tbase(1);
        xguess.push_back(xtr);
      }

      // Find minimum
      Vector<Tbase> yguess(xguess.size());
      for(size_t i=0;i<xguess.size();i++)
        yguess[i] = fx(xguess[i]);

      IndexVector idx(sort_index_ascending(yguess));
      Vector<Tbase> x = xguess[idx[0]];

      Matrix<Tbase> search_directions = Matrix<Tbase>::Identity(b.size(), b.size());

      auto current_point = fx(x);
      auto old_x = x;

      // Powell algorithm
      for(size_t imacro=0; imacro<max_iter; imacro++) {
        Tbase curval(current_point);

        for(Index i=0; i<b.size(); i++) {
          Vector<Tbase> c_i(search_directions.col(i));
          // x -> (1-step)*x + step*c_i = x + step*(c_i-x)
          Tbase step = optimal_step(c_i-x, x);
          if(!std::isnormal(step))
            continue;
          //printf("Direction %i: optimal step %e\n",i,step);
          if(step > Tbase(0) and step <= Tbase(1)) {
            auto new_point = fx(x+step*(c_i-x));
            //printf("Direction %i: optimal step changes energy by %e\n",(int) i,new_point.first - current_point.first);
            if(new_point < current_point) {
              x += step*(c_i-x);
              current_point = new_point;
            }
          }
        }

        Tbase dE = current_point - curval;
        //printf("Macroiteration %i changed energy by %e\n", imacro, dE);

        // Update in x
        Vector<Tbase> dx = x - old_x;

        // Repeat line search along this direction
        Tbase step = optimal_step(dx, x);
        // The direction is a difference of two points of the simplex,
        // so it preserves their unit sum but not their signs: along it
        // every coordinate whose component is negative falls, and once
        // one has reached zero the next step carries it below. These
        // weights multiply densities, and a negative one asks the
        // extrapolation for a density no combination of the history can
        // produce, so the step stops at the first coordinate to reach
        // zero. ``optimal_step`` is the unconstrained minimiser of the
        // quadratic along the direction and knows nothing of the
        // bounds; the caller's own 0 < step <= 1 test bounds the
        // length, not the feasibility.
        for(Index i = 0; i < dx.size(); i++)
          if(dx(i) < Tbase(0))
            step = std::min(step, -x(i) / dx(i));
        if(std::isnormal(step) and step > Tbase(0) and step <= Tbase(1)) {
          auto new_point = fx(x+step*dx);
          if(new_point < current_point) {
            x += step*dx;
            //printf("Line search along dx changes energy by %e\n", new_point-current_point);
            current_point = new_point;
            dE = current_point - curval;
          }
        }
        old_x = x;

        if(dE > -df_tol) {
          log_(10, "A/EDIIS weights converged in %i macroiterations\n",(int) imacro);
          break;
        } else if(imacro==max_iter-1) {
          log_(10, "A/EDIIS weights did not converge in %i macroiterations, dE=%e\n", (int) imacro, (double) (dE));
        }

      }

      // Handle the edge case where the last matrix has zero norm
      if(x(0)==Tbase(0)) {
        x.setZero();
        x(0)=Tbase(1);
        // Reset search directions
        search_directions.setIdentity();
        for(Index i=0; i<b.size(); i++) {
          Vector<Tbase> c_i(search_directions.col(i));
          // x -> (1-step)*x + step*c_i = x + step*(c_i-x)
          Tbase step = optimal_step(c_i-x, x);
          if(!std::isnormal(step))
            continue;
          if(step > Tbase(0) and step < Tbase(1)) {
            auto new_point = fx(x+step*(c_i-x));
            if(new_point < current_point) {
              x += step*(c_i-x);
              current_point = new_point;
            }
          }
        }
      }

      //printf("Current energy %e\n",current_point);
      //throw std::logic_error("Stop");

      return x;
    }

    Vector<Tbase> adiis_linear_term() const {
      // 2 * (tr(D_i F_0) - tr(D_0 F_0)) per history entry -- both
      // primitives live in trace_DF_cache_ and are shared with the
      // ADIIS/EDIIS quadratic-term builders.
      const size_t nhist = orbital_history_.size();
      const Tbase tD0_F0 = trace_DF_cached_(0, 0);
      Vector<Tbase> ret(nhist);
      for(size_t ihist = 0; ihist < nhist; ihist++)
        ret(ihist) = Tbase(2) * (trace_DF_cached_(ihist, 0) - tD0_F0);
      return ret;
    }

    Vector<Tbase> ediis_linear_term() const {
      Vector<Tbase> ret = Vector<Tbase>::Zero(orbital_history_.size());
      for(size_t ihist=0;ihist<orbital_history_.size();ihist++) {
        ret(ihist) = get_energy(ihist);
      }
      return ret;
    }

    Matrix<Tbase> adiis_quadratic_term() const {
      // Expand: tr((D_i - D_0)(F_j - F_0)) = tr(D_i F_j) - tr(D_i F_0)
      //                                    - tr(D_0 F_j) + tr(D_0 F_0)
      // All four primitives are cached via trace_DF_cached_.
      const size_t nhist = orbital_history_.size();
      const Tbase tD0_F0 = trace_DF_cached_(0, 0);
      Matrix<Tbase> ret(nhist, nhist);
      for(size_t ihist=0; ihist<nhist; ihist++) {
        const Tbase tDi_F0 = trace_DF_cached_(ihist, 0);
        for(size_t jhist=0; jhist<nhist; jhist++) {
          const Tbase tD0_Fj = trace_DF_cached_(0, jhist);
          ret(ihist, jhist) = trace_DF_cached_(ihist, jhist)
                            - tDi_F0 - tD0_Fj + tD0_F0;
        }
      }
      // Only the symmetric part matters; we also multiply by two
      // since we define the quadratic model as 0.5*x^T A x + b x
      return ret+ret.adjoint();
    }

    Matrix<Tbase> ediis_quadratic_term() const {
      // Expand: tr((D_i - D_j)(F_i - F_j)) = tr(D_i F_i) - tr(D_i F_j)
      //                                    - tr(D_j F_i) + tr(D_j F_j)
      // Every primitive is cached via trace_DF_cached_ and shared
      // with the ADIIS terms.
      const size_t nhist = orbital_history_.size();
      Matrix<Tbase> ret(nhist, nhist);
      for(size_t ihist=0; ihist<nhist; ihist++) {
        const Tbase tDi_Fi = trace_DF_cached_(ihist, ihist);
        for(size_t jhist=0; jhist<nhist; jhist++) {
          const Tbase tDj_Fj = trace_DF_cached_(jhist, jhist);
          const Tbase tDi_Fj = trace_DF_cached_(ihist, jhist);
          const Tbase tDj_Fi = trace_DF_cached_(jhist, ihist);
          ret(ihist, jhist) =
            -(Tbase(1)/Tbase(2))*(tDi_Fi - tDi_Fj - tDj_Fi + tDj_Fj);
        }
      }
      // The expansion this term comes from,
      //   E(sum_i c_i D_i) = sum_i c_i E_i
      //     - (1/4) sum_ij c_i c_j tr((D_i - D_j)(F_i - F_j)),
      // is exact for an energy whose F is dE/dD. Against the base model
      // 0.5*c^T A c + b.c with b_i = E_i that makes
      // A_ij = -0.5*tr((D_i - D_j)(F_i - F_j)) -- the half carried on
      // each element above.
      //
      // Unlike the ADIIS term this one is already symmetric in its two
      // indices, so symmetrising cannot supply a factor of two; it only
      // clears the roundoff asymmetry left by summing the four traces
      // in different orders. ADIIS doubles both of its terms, which
      // leaves its minimiser where it was; doubling this one alone
      // moves it, over-weighting the mixing.
      return (Tbase(1)/Tbase(2))*(ret+ret.adjoint());
    }

    Vector<Tbase> adiis_weights() const {
      return aediis_weights(adiis_linear_term(), adiis_quadratic_term());
    }

    Vector<Tbase> ediis_weights() const {
      return aediis_weights(ediis_linear_term(), ediis_quadratic_term());
    }

    std::tuple<Vector<Tbase>,std::string> minimal_error_sampling_algorithm_weights(Tbase aediis_coeff) const {
      // Form the linear-extrapolation weights. LCIIS replaces Pulay's
      // CDIIS coefficients with the minimiser of the commutator norm
      // between the predicted Fock matrix and the predicted density;
      // everything downstream (the A/EDIIS mixing, the extrapolated
      // Fock build) is unchanged.
      const bool use_lciis = parse_method_string(methods_).lciis;
      Vector<Tbase> diis_w(use_lciis ? lciis_weights() : diis_weights());
      const std::string linear_step = use_lciis ? "LCIIS" : "DIIS";
      log_stream_(10) << linear_step << " weights: "
                      << diis_w.transpose() << std::endl;
      if(aediis_coeff == Tbase(0)) {
        return std::make_tuple(diis_w, linear_step);
      }

      // Get various extrapolation weights
      const size_t N = orbital_history_.size();
      Vector<Tbase> adiis_w(adiis_weights());
      log_stream_(10) << "ADIIS weights: " << adiis_w.transpose() << std::endl;
      Vector<Tbase> ediis_w(ediis_weights());
      log_stream_(10) << "EDIIS weights: " << ediis_w.transpose() << std::endl;

      // Candidates
      Matrix<Tbase> candidate_w = Matrix<Tbase>::Zero(N, 2);
      size_t icol=0;
      candidate_w.col(icol++) = adiis_w;
      candidate_w.col(icol++) = ediis_w;
      const std::vector<std::string> weight_legend({"ADIIS", "EDIIS"});
      std::string step;

      Vector<Tbase> density_projections = Vector<Tbase>::Zero(candidate_w.cols());
      for(Index iw=0;iw<candidate_w.cols();iw++) {
        density_projections(iw) = density_projection(Vector<Tbase>(candidate_w.col(iw)));
      }
      log_stream_(10) << "Density projections: " << density_projections.transpose() << std::endl;

      Index idx;
      density_projections.maxCoeff(&idx);
      log_(10, "Max density projection %e with %s weights\n",(double) (density_projections(idx)),weight_legend[idx].c_str());

      Vector<Tbase> aediis_w = candidate_w.col(idx);
      Vector<Tbase> weights(aediis_coeff * aediis_w + (Tbase(1) - aediis_coeff) * diis_w);
      if(aediis_coeff == Tbase(1)) {
        step = weight_legend[idx];
      } else {
        step = weight_legend[idx] + "+" + linear_step;
      }

      return std::make_tuple(weights,step);
    }

    Tbase density_projection(const Vector<Tbase> & weights) const {
      // Get the extrapolated Fock matrix
      auto fock(extrapolate_fock(weights));

      // Reference calculation
      const auto reference_orbitals = get_orbitals();
      const auto reference_occupations = get_orbital_occupations();

      // Diagonalize the extrapolated Fock matrix
      auto diagonalized_fock = compute_orbitals(fock);
      auto & new_orbitals = diagonalized_fock.first;
      auto & new_orbital_energies = diagonalized_fock.second;

      // Determine new occupations
      auto new_occupations = update_occupations(new_orbital_energies);

      return density_overlap(new_orbitals, new_occupations, reference_orbitals, reference_occupations);
    }

    Tbase occupation_difference(const OrbitalOccupations<Tbase> & old_occ, const OrbitalOccupations<Tbase> & new_occ) const {
      Tbase diff = Tbase(0);
      for(size_t iblock = 0; iblock<old_occ.size(); iblock++) {
        if(old_occ[iblock].size()==0)
          continue;
        Index n = std::min(new_occ[iblock].size(), old_occ[iblock].size());
        diff += (new_occ[iblock].head(n) - old_occ[iblock].head(n)).array().abs().sum();
        if(new_occ[iblock].size()>n)
          diff += new_occ[iblock].tail(new_occ[iblock].size()-n).array().abs().sum();
        else if(old_occ[iblock].size()>n)
          diff += old_occ[iblock].tail(old_occ[iblock].size()-n).array().abs().sum();
      }

      return diff;
    }

    FockMatrix<Torb> extrapolate_fock(const Vector<Tbase> & weights) const {
      if(weights.size() != (Index)orbital_history_.size()) {
        std::ostringstream oss;
        oss << "Inconsistent weights: " << weights.size() << " elements vs orbital history of size " << orbital_history_.size() << "!\n";
        throw std::logic_error(oss.str());
      }

      // Form DIIS extrapolated Fock matrix
      FockMatrix<Torb> extrapolated_fock(number_of_blocks_);
      for(size_t iblock = 0; iblock < extrapolated_fock.size(); iblock++) {
        if(empty_block(iblock))
          continue;
        // Apply the DIIS weight
        for(size_t ihist = 0; ihist < orbital_history_.size(); ihist++) {
          Matrix<Torb> block = weights(ihist) * get_fock_matrix_block(ihist, iblock);
          if(ihist==0) {
            extrapolated_fock[iblock] = block;
          } else {
            extrapolated_fock[iblock] += block;
          }
        }
      }

      return extrapolated_fock;
    }

    void natural_orbitals_(const Matrix<Torb> & dm_block,
                           Tbase zero_tol,
                           Matrix<Torb> & orbitals,
                           Vector<Tbase> & occupations) const {
      Matrix<Torb> neg_dm = -dm_block;
      sym_eig(neg_dm, occupations, orbitals, true);
      occupations *= Tbase{-1};
      for(Index k=0; k<occupations.size(); k++)
        if(std::abs(occupations(k)) <= zero_tol)
          occupations(k) = Tbase{0};
    }

    void sort_natural_orbitals_descending_(
        const Matrix<Torb> & C,
        const Vector<Tbase> & occ,
        Matrix<Torb> & orbitals_out,
        Vector<Tbase> & occupations_out) const {
      const Index n = occ.size();
      bool sorted = true;
      for(Index k = 1; k < n; k++) {
        if(occ(k) > occ(k - 1)) {
          sorted = false;
          break;
        }
      }
      if(sorted) {
        orbitals_out = C;
        occupations_out = occ;
        return;
      }
      std::vector<Index> perm(static_cast<size_t>(n));
      std::iota(perm.begin(), perm.end(), Index{0});
      std::stable_sort(perm.begin(), perm.end(),
                       [&](Index a, Index b) { return occ(a) > occ(b); });
      orbitals_out.resize(C.rows(), C.cols());
      occupations_out.resize(n);
      for(Index k = 0; k < n; k++) {
        const Index src = perm[static_cast<size_t>(k)];
        orbitals_out.col(k) = C.col(src);
        occupations_out(k) = occ(src);
      }
    }

    void natural_orbitals_lowrank_(
        const Matrix<Torb> & A,
        const Vector<Tbase> & signs,
        Tbase zero_tol,
        Matrix<Torb> & orbitals,
        Vector<Tbase> & occupations) const {
      const Index N = A.rows();
      const Index r = A.cols();
      Eigen::HouseholderQR<Matrix<Torb>> qr(A);
      Matrix<Torb> R = qr.matrixQR().topRows(r).template triangularView<Eigen::Upper>();
      Matrix<Torb> M = R * signs.asDiagonal() * R.adjoint();
      Matrix<Torb> neg_M = -(Tbase(1)/Tbase(2)) * (M + M.adjoint().eval());
      Vector<Tbase> evals_r;
      Matrix<Torb> V;
      sym_eig(neg_M, evals_r, V, true);
      evals_r *= Tbase(-1);

      for(Index k = 0; k < r; k++)
        if(std::abs(evals_r(k)) <= zero_tol)
          evals_r(k) = Tbase(0);

      Index npos = 0;
      while(npos < r && evals_r(npos) >= Tbase(0))
        ++npos;
      const Index nneg = r - npos;
      const Index nzero = N - r;

      occupations = Vector<Tbase>::Zero(N);
      if(npos > 0)
        occupations.head(npos) = evals_r.head(npos);
      if(nneg > 0)
        occupations.tail(nneg) = evals_r.tail(nneg);

      orbitals = Matrix<Torb>::Zero(N, N);
      if(npos > 0)
        orbitals.topLeftCorner(r, npos) = V.leftCols(npos);
      for(Index k = 0; k < nzero; k++)
        orbitals(r + k, npos + k) = Torb(Tbase(1));
      if(nneg > 0)
        orbitals.topRightCorner(r, nneg) = V.rightCols(nneg);

      qr.householderQ().applyThisOnTheLeft(orbitals);
    }

    void require_nonnegative_occupations_(
        const Vector<Tbase> & occupations, size_t iblock,
        Tbase fail_tol) const {
      if(occupations.minCoeff() < -fail_tol) {
        std::ostringstream oss;
        oss << "Negative natural occupation numbers in block " << iblock
            << "!\n" << occupations;
        throw std::logic_error(oss.str());
      }
    }

    void conserve_block_occupations_(Vector<Tbase> & occupations,
                                     Tbase target) const {
      for(Index k = 0; k < occupations.size(); k++)
        if(occupations(k) < Tbase(0))
          occupations(k) = Tbase(0);
      Tbase sum = occupations.sum();
      if(sum > std::numeric_limits<Tbase>::min())
        occupations *= target / sum;
    }

    DensityMatrix<Torb, Tbase> extrapolate_density(const Vector<Tbase> & weights) const {
      if(weights.size() != (Index)orbital_history_.size()) {
        std::ostringstream oss;
        oss << "Inconsistent weights: " << weights.size() << " elements vs orbital history of size " << orbital_history_.size() << "!\n";
        throw std::logic_error(oss.str());
      }

      // Form DIIS extrapolated density matrix
      std::vector<Matrix<Torb>> orbitals(number_of_blocks_);
      std::vector<Vector<Tbase>> occupations(number_of_blocks_);
      const Index nblocks = static_cast<Index>(number_of_blocks_);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks > 1)
#endif
      for(Index ib = 0; ib < nblocks; ib++) {
        const size_t iblock = static_cast<size_t>(ib);
        if(empty_block(iblock))
          continue;

        const Tbase zero_tol = Tbase(10) * maximum_occupation_(iblock)
                             * std::numeric_limits<Tbase>::epsilon();
        const Index N = std::get<0>(orbital_history_[0]).first[iblock].rows();
        const Tbase act_tol = zero_tol;
        Index total_active = 0;
        for(size_t ihist = 0; ihist < orbital_history_.size(); ihist++) {
          const Tbase w = weights(ihist);
          if(std::abs(w) <= std::numeric_limits<Tbase>::epsilon()) continue;
          const auto & occ_h = std::get<0>(orbital_history_[ihist]).second[iblock];
          for(Index k = 0; k < occ_h.size(); k++)
            if(std::abs(w * occ_h(k)) > act_tol)
              ++total_active;
        }

        if(total_active == 0) {
          orbitals[iblock] = Matrix<Torb>::Identity(N, N);
          occupations[iblock] = Vector<Tbase>::Zero(N);
        } else if(total_active * 3 < N) {
          Matrix<Torb> A(N, total_active);
          Vector<Tbase> signs(total_active);
          Index col = 0;
          for(size_t ihist = 0; ihist < orbital_history_.size(); ihist++) {
            const Tbase w = weights(ihist);
            if(std::abs(w) <= std::numeric_limits<Tbase>::epsilon()) continue;
            const auto & C_h = std::get<0>(orbital_history_[ihist]).first[iblock];
            const auto & occ_h = std::get<0>(orbital_history_[ihist]).second[iblock];
            for(Index k = 0; k < occ_h.size(); k++) {
              const Tbase wn = w * occ_h(k);
              if(std::abs(wn) > act_tol) {
                A.col(col) = std::sqrt(std::abs(wn)) * C_h.col(k);
                signs(col) = (wn >= Tbase(0)) ? Tbase(1) : Tbase(-1);
                ++col;
              }
            }
          }
          natural_orbitals_lowrank_(A, signs, zero_tol,
                                    orbitals[iblock], occupations[iblock]);
        } else {
          Matrix<Torb> dm_block;
          for(size_t ihist = 0; ihist < orbital_history_.size(); ihist++) {
            Matrix<Torb> block = weights(ihist) * get_density_matrix_block(ihist, iblock);
            if(ihist==0) {
              dm_block = block;
            } else {
              dm_block += block;
            }
          }

          // The extrapolation weights may be negative, so this is an
          // affine and not a convex combination: negative natural
          // occupations are legitimate here and are left alone.
          natural_orbitals_(dm_block, zero_tol,
                            orbitals[iblock], occupations[iblock]);
        }
      }

      return std::make_pair(orbitals,occupations);
    }

    Tbase density_overlap(const Orbitals<Torb> & lorb, const OrbitalOccupations<Tbase> & locc, const Orbitals<Torb> & rorb, const OrbitalOccupations<Tbase> & rocc) const {
      if(lorb.size() != rorb.size() or lorb.size() != locc.size() or lorb.size() != rocc.size())
        throw std::logic_error("Inconsistent orbitals!\n");

      Tbase ovl=Tbase(0);
      for(size_t iblock=0; iblock<lorb.size(); iblock++) {
        if(lorb[iblock].size()==0)
          continue;
        Matrix<Torb> Pl = build_density_block_(
            lorb[iblock], locc[iblock], maximum_occupation_(iblock));
        Matrix<Torb> Pr = build_density_block_(
            rorb[iblock], rocc[iblock], maximum_occupation_(iblock));
        ovl += tr_of_adjoint_product_(Pl, Pr);
      }
      return ovl;
    }

    bool attempt_extrapolation(const Vector<Tbase> & weights, bool density=false) {
      // Get the extrapolated Fock matrix
      if(not density) {
        auto fock(extrapolate_fock(weights));
        return attempt_fock(fock);
      } else {
        auto dm(extrapolate_density(weights));
        return add_entry(std::make_pair(dm.first, dm.second));
      }
    }

    bool attempt_fock(const FockMatrix<Torb> & fock) {
      // Diagonalize the Fock matrix
      auto diagonalized_fock = compute_orbitals(fock);
      auto new_orbitals = diagonalized_fock.first;
      auto new_orbital_energies = diagonalized_fock.second;

      // Determine new occupations
      auto new_occupations = update_occupations(new_orbital_energies);

      // Try out the new occupations
      return add_entry(std::make_pair(new_orbitals, new_occupations));
    }

    std::pair<Vector<Tbase>, Tbase> solve_polytope_qp_(
        const Matrix<Tbase> & H,
        const Vector<Tbase> & g,
        Tbase E_orig,
        const std::vector<size_t> & particle_off,
        const std::vector<size_t> & particle_len) const {
      const size_t npars = g.size();
      const size_t nparts = particle_off.size();
      const Tbase eps = std::numeric_limits<Tbase>::epsilon();
      const Tbase tol = 100 * eps;

      auto model_value = [&](const Vector<Tbase> & lam) {
        return E_orig + g.dot(lam)
                      + Tbase(1)/Tbase(2) * (lam.transpose() * H * lam).value();
      };

      // Per-axis -> particle map.
      std::vector<size_t> particle_of(npars, nparts);
      for(size_t p = 0; p < nparts; p++)
        for(size_t i = particle_off[p]; i < particle_off[p] + particle_len[p]; i++)
          particle_of[i] = p;

      // Initial state: lam = 0, all non-neg constraints active, no
      // sum-caps active. Iteratively drop / add constraints until KKT.
      Vector<Tbase> lam = Vector<Tbase>::Zero(npars);
      std::vector<bool> at_zero(npars, true);
      std::vector<bool> sum_active(nparts, false);
      Vector<Tbase> nu = Vector<Tbase>::Zero(nparts);  // sum-cap multipliers

      const int max_iter = 8 * int(npars + nparts) + 16;
      for(int iter = 0; iter < max_iter; iter++) {
        std::vector<size_t> free_axes;
        for(size_t i = 0; i < npars; i++)
          if(!at_zero[i]) free_axes.push_back(i);
        const size_t n_free = free_axes.size();
        std::vector<size_t> active_sum_p;
        for(size_t p = 0; p < nparts; p++)
          if(sum_active[p]) active_sum_p.push_back(p);
        const size_t n_eq = active_sum_p.size();

        Vector<Tbase> p_step = Vector<Tbase>::Zero(npars);
        nu.setZero();
        bool solved = true;
        // Slope and curvature of the model along the step that is about
        // to be taken, and whether that step is steepest descent rather
        // than the Newton step. Positive curvature means the model has a
        // one-dimensional minimum along the step; non-positive means it
        // falls all the way to the polytope boundary. Zero curvature
        // here is the no-free-axis case, where no step is taken at all.
        Tbase step_slope = 0;
        Tbase step_curvature = 0;
        bool steepest_descent = false;

        if(n_free > 0) {
          Matrix<Tbase> H_red(n_free, n_free);
          for(size_t r = 0; r < n_free; r++)
            for(size_t c = 0; c < n_free; c++)
              H_red(r, c) = H(free_axes[r], free_axes[c]);
          Vector<Tbase> g_red(n_free);
          Vector<Tbase> lam_red(n_free);
          for(size_t k = 0; k < n_free; k++) {
            g_red(k) = g(free_axes[k]);
            lam_red(k) = lam(free_axes[k]);
          }
          // Gradient of objective at lam, restricted to free axes
          // (at-zero axes contribute nothing since lam_i = 0 there).
          Vector<Tbase> grad_free = H_red * lam_red + g_red;

          Vector<Tbase> step_free;
          if(n_eq == 0) {
            try {
              step_free = H_red.colPivHouseholderQr().solve(-grad_free);
            } catch(...) { solved = false; }
            if(solved && !step_free.allFinite()) solved = false;
          } else {
            // Map each particle p with active sum-cap to its free-axis
            // local positions (rows of the constraint matrix).
            std::vector<std::vector<size_t>> particle_free(nparts);
            for(size_t k = 0; k < n_free; k++)
              particle_free[particle_of[free_axes[k]]].push_back(k);

            Matrix<Tbase> KKT = Matrix<Tbase>::Zero(n_free + n_eq, n_free + n_eq);
            Vector<Tbase> rhs = Vector<Tbase>::Zero(n_free + n_eq);
            KKT.block(0, 0, n_free, n_free) = H_red;
            rhs.segment(0, n_free) = -grad_free;
            for(size_t c = 0; c < n_eq; c++) {
              for(size_t local : particle_free[active_sum_p[c]]) {
                KKT(n_free + c, local) = 1;
                KKT(local, n_free + c) = 1;
              }
              // Step must preserve the active sum-cap equality, so
              // RHS for this constraint is 0 (not 1).
            }
            Vector<Tbase> sol;
            try {
              sol = KKT.colPivHouseholderQr().solve(rhs);
            } catch(...) { solved = false; }
            if(solved && !sol.allFinite()) solved = false;
            if(solved) {
              step_free = sol.segment(0, n_free);
              for(size_t c = 0; c < n_eq; c++)
                nu(active_sum_p[c]) = sol(n_free + c);
            }
          }
          // The Newton step descends only where the free block is
          // positive definite. On negative or indefinite curvature it
          // points uphill, and since every free axis was just dropped
          // from its lower bound, lam is still zero along it: the
          // feasibility walk below then reads alpha = -lam_i/p_i = 0,
          // moves nowhere, and re-adds the axis it just dropped. The
          // working set returns to what it was an iteration earlier, so
          // the search two-cycles until max_iter and reports lam = 0 --
          // no step at all on precisely the curvature where a step
          // helps most.
          //
          // Steepest descent is always a descent direction, and on the
          // active sum-caps it stays feasible once its component along
          // each of them is removed.
          steepest_descent = (solved && grad_free.dot(step_free) >= Tbase(0));
          if(steepest_descent) {
            step_free = -grad_free;
            for(size_t c = 0; c < n_eq; c++) {
              const size_t p = active_sum_p[c];
              Tbase sum = 0;
              size_t count = 0;
              for(size_t k = 0; k < n_free; k++)
                if(particle_of[free_axes[k]] == p) {
                  sum += step_free(k);
                  count++;
                }
              if(count > 0) {
                const Tbase mean = sum / Tbase(count);
                for(size_t k = 0; k < n_free; k++)
                  if(particle_of[free_axes[k]] == p) step_free(k) -= mean;
              }
            }
          }
          if(solved) {
            step_slope = grad_free.dot(step_free);
            step_curvature = (step_free.transpose() * H_red * step_free).value();
            for(size_t k = 0; k < n_free; k++)
              p_step(free_axes[k]) = step_free(k);
          }
        }

        if(!solved) break;  // singular KKT; keep best lam so far

        if(p_step.template lpNorm<Eigen::Infinity>() < tol) {
          // Step is zero -> we're at the QP optimum on the current
          // working set. Check Lagrange multipliers; drop the most-
          // negative active inequality, or stop if all multipliers are
          // non-negative.
          Vector<Tbase> grad_at_lam = g + H * lam;
          int    worst_kind = 0;   // 0 none, 1 non-neg axis, 2 sum-cap
          size_t worst_axis = npars;
          size_t worst_p    = nparts;
          Tbase  worst_val  = -tol;
          for(size_t i = 0; i < npars; i++) {
            if(!at_zero[i]) continue;
            Tbase mu = grad_at_lam(i)
                     + (sum_active[particle_of[i]]
                          ? nu(particle_of[i]) : Tbase(0));
            if(mu < worst_val) { worst_val = mu; worst_axis = i; worst_kind = 1; }
          }
          for(size_t p = 0; p < nparts; p++) {
            if(!sum_active[p]) continue;
            if(nu(p) < worst_val) { worst_val = nu(p); worst_p = p; worst_kind = 2; }
          }
          if(worst_kind == 0) break;  // KKT satisfied
          if(worst_kind == 1) at_zero[worst_axis] = false;
          else                sum_active[worst_p] = false;
          continue;
        }

        // Take the longest step alpha in [0, 1] that keeps lam feasible.
        Tbase alpha_max = std::numeric_limits<Tbase>::infinity();
        int    block_kind = 0;
        size_t block_axis = npars;
        size_t block_p    = nparts;
        for(size_t i = 0; i < npars; i++) {
          if(at_zero[i]) continue;
          if(p_step(i) < -tol) {
            Tbase a = -lam(i) / p_step(i);
            if(a < alpha_max) {
              alpha_max = a; block_axis = i; block_kind = 1;
            }
          }
        }
        for(size_t p = 0; p < nparts; p++) {
          if(sum_active[p]) continue;
          Tbase sum_lam = 0, sum_step = 0;
          for(size_t i = particle_off[p]; i < particle_off[p] + particle_len[p]; i++) {
            sum_lam += lam(i);
            sum_step += p_step(i);
          }
          if(sum_step > tol) {
            Tbase a = (Tbase(1) - sum_lam) / sum_step;
            if(a < alpha_max) {
              alpha_max = a; block_p = p; block_kind = 2;
            }
          }
        }

        // How far along the step the model stops falling. The Newton
        // step carries its own scale: on the free block it solves
        // H_red p = -grad_free while preserving every active sum-cap,
        // so p'H_red p = -grad_free'p identically and the
        // one-dimensional minimum -slope/curvature sits at unit length.
        // Steepest descent is in gradient units and carries no such
        // scale, so unit length means nothing along it and its minimum
        // has to be computed: on a stiff indefinite block the Rayleigh
        // quotient curvature/-slope runs well above two, and a unit
        // step then overshoots the minimum far enough to come out above
        // where it started -- an ODA step that raises the very model it
        // is minimising. Where the curvature is not positive the model
        // falls monotonically and its least value over the polytope is
        // on the boundary, so the step runs to the first constraint
        // rather than stopping at a length that means nothing here;
        // capping it at one reduces this search to steepest descent
        // with an arbitrary scale, which crawls, costing hundreds of
        // iterations on a concave model to cover what one boundary step
        // covers.
        Tbase alpha_1d = 1;
        if(step_curvature <= Tbase(0)) alpha_1d = alpha_max;
        else if(steepest_descent) alpha_1d = -step_slope / step_curvature;
        Tbase alpha = std::min(alpha_max, alpha_1d);
        // A descent ray that no constraint stops would leave the
        // polytope. It cannot arise here -- every axis is bounded below
        // and every particle's sum above -- but an unbounded alpha must
        // never reach lam.
        if(alpha >= std::numeric_limits<Tbase>::infinity()) alpha = 0;
        if(alpha < 0) alpha = 0;
        lam += alpha * p_step;
        for(size_t i = 0; i < npars; i++)
          if(lam(i) < 0 && lam(i) > -tol) lam(i) = 0;
        // Whatever stopped the step joins the working set. The test is
        // on the step having been cut short by a constraint rather than
        // on its length: a boundary step is exactly alpha_max and can
        // exceed one, and leaving its blocking constraint inactive would
        // let the next iteration propose the same direction again.
        if(block_kind != 0 && alpha_max <= alpha + tol) {
          if(block_kind == 1) at_zero[block_axis] = true;
          else                sum_active[block_p] = true;
        }
      }
      return std::make_pair(lam, model_value(lam));
    }

    bool optimal_damping_step(bool force_full = false) {
      std::pair<DensityMatrix<Torb, Tbase>, FockBuilderReturn<Torb, Tbase>>
        best_evaluated;
      return optimal_damping_step_(force_full, /*exclude_reference=*/false,
                                   best_evaluated);
    }

    bool optimal_damping_step_(bool force_full,
                               bool exclude_reference,
                               std::pair<DensityMatrix<Torb, Tbase>,
                                         FockBuilderReturn<Torb, Tbase>>
                                 & best_evaluated) {
      SkeletonOccupations unused_skeletons;
      return optimal_damping_step_impl_(force_full, exclude_reference,
                                        best_evaluated, unused_skeletons,
                                        /*keep_skeletons=*/false,
                                        /*enumerate_only=*/false);
    }

    bool optimal_damping_step_(bool force_full,
                               bool exclude_reference,
                               std::pair<DensityMatrix<Torb, Tbase>,
                                         FockBuilderReturn<Torb, Tbase>>
                                 & best_evaluated,
                               SkeletonOccupations & skeletons,
                               bool enumerate_only = false) {
      return optimal_damping_step_impl_(force_full, exclude_reference,
                                        best_evaluated, skeletons,
                                        /*keep_skeletons=*/true,
                                        enumerate_only);
    }

    bool optimal_damping_step_impl_(bool force_full,
                                    bool exclude_reference,
                                    std::pair<DensityMatrix<Torb, Tbase>,
                                              FockBuilderReturn<Torb, Tbase>>
                                      & best_evaluated,
                                    SkeletonOccupations & skeletons,
                                    bool keep_skeletons,
                                    bool enumerate_only) {
      auto particles_left = [](Tbase n) {
        return n >= 10*std::numeric_limits<Tbase>::epsilon();
      };

      auto reference_orbitals = get_orbitals();
      auto reference_occupations = get_orbital_occupations();
      auto reference_fock = get_fock_matrix();
      auto reference_energy = get_energy();

      // Roothaan step: diagonalize current Fock matrix
      auto diagonalized_fock = compute_orbitals(reference_fock);
      auto new_orbitals = diagonalized_fock.first;
      auto new_orbital_energies = diagonalized_fock.second;

      if(exclude_reference)
        reference_orbitals = new_orbitals;

      // Skeleton occupations per particle type: [iparticle][itrial][iblock_within_particle]
      const size_t n_particle_types = number_of_blocks_per_particle_type_.size();
      SkeletonOccupations full_skeletons(n_particle_types);
      SkeletonOccupations single_skeletons(n_particle_types);

      struct GroupOrb {
        size_t local_block;     // block_index - iblock_start
        size_t slot_offset;     // position among this block's group orbitals
        Tbase capacity;
      };
      struct BlockGroup {
        size_t local_block;
        size_t ifill;
        size_t n_group;
        Tbase capacity;
        Tbase num_left;
      };
      struct DegenerateGroupInfo {
        bool has_group = false;
        bool is_per_block = false;
        std::vector<Vector<Tbase>> base_occupations;
        IndexVector orbital_index;
        std::vector<GroupOrb> group_orbs;
        std::vector<BlockGroup> block_groups;
        Tbase num_left = Tbase(0);
        Tbase maximum_capacity = Tbase(0);
      };
      std::vector<DegenerateGroupInfo> group_info(n_particle_types);
      bool any_degenerate_group = false;

      const bool reuse_skeletons = keep_skeletons && !skeletons.empty();
      const bool caller_wants_skeletons = keep_skeletons && skeletons.empty();
      if(reuse_skeletons)
        full_skeletons = skeletons;

      // Enumerate the extremal vertices of a single degenerate cluster's
      // filling polytope V = { n in R^N : 0 <= n_k <= c_k, sum_k n_k = m }
      // via branch-and-bound DFS with O(K * N_group) compact-key
      // deduplication (no 63-orbital bitmask ceiling, no O(K^2) full-block
      // comparisons). Each vertex has a subset S fully filled (n_k = c_k)
      // and at most one residual index carrying m - sum_{k in S} c_k.
      auto enumerate_cluster_vertices = [&](const std::vector<Tbase> & capacities,
                                            Tbase cluster_particles,
                                            Tbase max_cap,
                                            auto && emit) {
        const size_t N_group = capacities.size();
        const Tbase tol = occupation_change_threshold_;
        const Tbase qstep = std::max(
            tol, Tbase(1e-12) * std::max(Tbase(1), max_cap));

        struct VecLongHash {
          size_t operator()(const std::vector<long long> & v) const noexcept {
            size_t h = 1469598103934665603ULL;
            for(long long x : v)
              h ^= static_cast<size_t>(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
          }
        };
        std::unordered_set<std::vector<long long>, VecLongHash> seen_fills;
        std::vector<long long> qkey(N_group);

        auto try_emit = [&](const std::vector<Tbase> & fills) {
          for(size_t k = 0; k < N_group; k++)
            qkey[k] = std::llround(static_cast<double>(fills[k] / qstep));
          if(!seen_fills.insert(qkey).second)
            return;
          emit(fills);
        };

        std::vector<Tbase> prefix_cap(N_group + 1, Tbase(0));
        for(size_t k = 0; k < N_group; k++)
          prefix_cap[k + 1] = prefix_cap[k] + capacities[k];

        std::vector<Tbase> fills(N_group, Tbase(0));
        std::vector<uint8_t> in_S(N_group, 0);

        auto dfs = [&](auto && self, size_t idx, Tbase filled,
                       Tbase max_excl_cap) -> void {
          if(idx == 0) {
            const Tbase residual = cluster_particles - filled;
            if(std::abs(residual) < tol) {
              try_emit(fills);
            } else if(residual >= tol) {
              // residual > 0: pick one orbital not in S to take it.
              // residual >= c_k is equivalent to flipping k into S, which is
              // visited by another branch, so skip it here.
              for(size_t k = 0; k < N_group; k++) {
                if(in_S[k]) continue;
                const Tbase cap_k = capacities[k];
                if(residual < cap_k - tol) {
                  fills[k] = residual;
                  try_emit(fills);
                  fills[k] = Tbase(0);
                }
              }
            }
            return;
          }
          // Lower-bound prune: remaining capacities plus the largest already-
          // excluded orbital cannot reach cluster_particles - tol.
          if(filled + prefix_cap[idx] + max_excl_cap < cluster_particles - tol)
            return;

          const size_t cur = idx - 1;
          const Tbase cap_cur = capacities[cur];

          // Branch 1: exclude cur
          self(self, cur, filled, std::max(max_excl_cap, cap_cur));

          // Branch 2: include cur (upper-bound prune if overfills)
          const Tbase next_filled = filled + cap_cur;
          if(next_filled <= cluster_particles + tol) {
            in_S[cur] = 1;
            fills[cur] = cap_cur;
            self(self, cur, next_filled, max_excl_cap);
            fills[cur] = Tbase(0);
            in_S[cur] = 0;
          }
        };
        dfs(dfs, N_group, Tbase(0), Tbase(0));
      };

      for(Index iparticle=0; !reuse_skeletons && iparticle<number_of_blocks_per_particle_type_.size(); iparticle++) {
        size_t iblock_start = particle_block_offset(iparticle);
        size_t nblocks_iparticle = number_of_blocks_per_particle_type_(iparticle);

        if(block_counts_fixed_()) {
          // Fill each block of this particle type independently with its
          // pinned particle count in ascending orbital-energy order. Only a
          // partially filled degenerate cluster inside a single block
          // produces more than one skeleton for that block, so ODA never
          // transfers charge between blocks. Degenerate clusters are recorded
          // lazily so the collapsed pass fills each block proportionally in
          // O(N_group) without enumerating vertices unless the full pass runs.
          bool has_particles = false;
          std::vector<Vector<Tbase>> base_occupations(nblocks_iparticle);
          auto & ginfo = group_info[iparticle];
          for(size_t iblock_local = 0; iblock_local < nblocks_iparticle; iblock_local++) {
            const size_t iblock = iblock_start + iblock_local;
            const size_t n_orb = (size_t) new_orbital_energies[iblock].size();
            Vector<Tbase> base_occ = Vector<Tbase>::Zero(n_orb);
            Tbase num_left = fixed_number_of_particles_per_block_(iblock);
            if(!particles_left(num_left) || n_orb == 0) {
              base_occupations[iblock_local] = std::move(base_occ);
              continue;
            }
            has_particles = true;
            const Tbase cap = maximum_occupation_(iblock);
            size_t ifill = 0;
            while(particles_left(num_left) && ifill < n_orb) {
              const size_t jfill = degenerate_cluster_end_(
                  ifill, n_orb,
                  [&](size_t k) { return new_orbital_energies[iblock](k); });
              const Tbase maximum_capacity = Tbase(jfill - ifill) * cap;
              if(num_left >= maximum_capacity || jfill - ifill == 1) {
                for(size_t iorb = ifill; iorb < jfill; iorb++) {
                  const Tbase fill = std::min(cap, num_left);
                  base_occ(iorb) = fill;
                  num_left -= fill;
                  if(!particles_left(num_left))
                    break;
                }
              } else {
                if(verbosity_ >= 5) {
                  log_(5, "Degenerate orbitals: iblock iorb E\n");
                  for(size_t iorb = ifill; iorb < jfill; iorb++)
                    log_(5, "%s %3i % .9f\n",
                         block_descriptions_[iblock].c_str(),
                         (int) iorb,
                         (double) (new_orbital_energies[iblock](iorb)));
                }
                ginfo.has_group = true;
                ginfo.is_per_block = true;
                ginfo.block_groups.push_back(
                    {iblock_local, ifill, jfill - ifill, cap, num_left});
                any_degenerate_group = true;
                num_left = Tbase(0);
              }
              ifill = jfill;
            }
            base_occupations[iblock_local] = std::move(base_occ);
          }
          if(has_particles) {
            if(ginfo.has_group)
              ginfo.base_occupations = std::move(base_occupations);
            else
              single_skeletons[iparticle].push_back(std::move(base_occupations));
          }
          continue;
        }

        std::vector<Vector<Tbase>> particle_occupations(nblocks_iparticle);
        for(size_t iblock=0; iblock<nblocks_iparticle; iblock++)
          particle_occupations[iblock] = Vector<Tbase>::Zero(new_orbital_energies[iblock_start+iblock].size());
        IndexVector orbital_index = IndexVector::Zero(nblocks_iparticle);

        Tbase num_left = number_of_particles_(iparticle);
        auto all_energies = order_orbitals_by_energy(new_orbital_energies, iparticle);

        size_t ifill=0;
        while(particles_left(num_left)) {
          // Find end of this degenerate group
          const size_t jfill = degenerate_cluster_end_(
              ifill, all_energies.size(),
              [&](size_t k) { return std::get<0>(all_energies[k]); });

          // Total capacity of the degenerate group
          Tbase maximum_capacity = Tbase(0);
          for(size_t iorb=ifill; iorb<jfill; iorb++)
            maximum_capacity += maximum_occupation_(std::get<1>(all_energies[iorb]));

          if(num_left >= maximum_capacity or jfill-ifill==1) {
            // Group is fully filled or only one orbital — single skeleton
            for(size_t iorb=ifill; iorb<jfill; iorb++) {
              auto block_index = std::get<1>(all_energies[iorb]);
              auto capacity = maximum_occupation_(block_index);
              auto fill = std::min(capacity, num_left);
              particle_occupations[block_index-iblock_start](orbital_index(block_index-iblock_start)++) = fill;
              num_left -= fill;
              if(not particles_left(num_left))
                break;
            }
            if(not particles_left(num_left))
              single_skeletons[iparticle].push_back(particle_occupations);
          } else {
            if(verbosity_>=5) {
              log_(5, "Degenerate orbitals: iblock iorb E\n");
              for(size_t iorb=ifill; iorb<jfill; iorb++)
                log_(5, "%s %3i % .9f\n",
                       block_descriptions_[std::get<1>(all_energies[iorb])].c_str(),
                       (int) std::get<2>(all_energies[iorb]),
                       (double) (std::get<0>(all_energies[iorb])));
            }

            // Record the degenerate cluster so the collapsed attempt can build
            // a single proportional filling in O(N_group) without enumerating
            // all extremal vertices unless the full-polytope pass is needed.
            auto & ginfo = group_info[iparticle];
            ginfo.has_group = true;
            ginfo.base_occupations = std::move(particle_occupations);
            ginfo.orbital_index = orbital_index;
            ginfo.num_left = num_left;
            ginfo.maximum_capacity = maximum_capacity;
            std::map<size_t, size_t> next_offset_per_block;
            for(size_t iorb_idx=ifill; iorb_idx<jfill; iorb_idx++) {
              auto block_index = std::get<1>(all_energies[iorb_idx]);
              size_t local_block = block_index - iblock_start;
              size_t offset = next_offset_per_block[local_block]++;
              ginfo.group_orbs.push_back({local_block, offset,
                                          maximum_occupation_(block_index)});
            }
            any_degenerate_group = true;
            num_left = Tbase(0);
          }

          ifill = jfill;
        }
      }

      // Lazy full-vertex enumeration, invoked only when force_full,
      // enumerate_only, or after the collapsed attempt fails to descend.
      bool full_enumerated = reuse_skeletons;
      auto enumerate_full_skeletons = [&]() {
        if(full_enumerated) return;
        full_enumerated = true;
        for(size_t iparticle = 0; iparticle < n_particle_types; iparticle++) {
          const auto & ginfo = group_info[iparticle];
          if(!ginfo.has_group) {
            full_skeletons[iparticle] = single_skeletons[iparticle];
            continue;
          }
          if(ginfo.is_per_block) {
            const size_t nblocks_iparticle = ginfo.base_occupations.size();
            std::vector<std::vector<Vector<Tbase>>> per_block_trials(nblocks_iparticle);
            for(size_t b = 0; b < nblocks_iparticle; b++)
              per_block_trials[b].push_back(ginfo.base_occupations[b]);
            for(const auto & bg : ginfo.block_groups) {
              per_block_trials[bg.local_block].clear();
              std::vector<Tbase> capacities(bg.n_group, bg.capacity);
              const Tbase max_cap = Tbase(bg.n_group) * bg.capacity;
              enumerate_cluster_vertices(
                  capacities, bg.num_left, max_cap,
                  [&](const std::vector<Tbase> & fills) {
                    Vector<Tbase> cand = ginfo.base_occupations[bg.local_block];
                    for(size_t k = 0; k < bg.n_group; k++)
                      cand(bg.ifill + k) = fills[k];
                    per_block_trials[bg.local_block].push_back(std::move(cand));
                  });
              if(per_block_trials[bg.local_block].empty())
                per_block_trials[bg.local_block].push_back(
                    ginfo.base_occupations[bg.local_block]);
            }
            std::vector<std::vector<Vector<Tbase>>> combined(1);
            combined[0].reserve(nblocks_iparticle);
            for(size_t b = 0; b < nblocks_iparticle; b++) {
              std::vector<std::vector<Vector<Tbase>>> next;
              next.reserve(combined.size() * per_block_trials[b].size());
              for(const auto & prefix : combined) {
                for(const auto & blk_occ : per_block_trials[b]) {
                  auto extended = prefix;
                  extended.push_back(blk_occ);
                  next.push_back(std::move(extended));
                }
              }
              combined = std::move(next);
            }
            full_skeletons[iparticle] = std::move(combined);
            continue;
          }

          const size_t N_group = ginfo.group_orbs.size();
          std::vector<Tbase> capacities(N_group);
          for(size_t k = 0; k < N_group; k++)
            capacities[k] = ginfo.group_orbs[k].capacity;
          enumerate_cluster_vertices(
              capacities, ginfo.num_left, ginfo.maximum_capacity,
              [&](const std::vector<Tbase> & fills) {
                auto iter_occupations = ginfo.base_occupations;
                for(size_t k = 0; k < N_group; k++) {
                  const auto & g = ginfo.group_orbs[k];
                  iter_occupations[g.local_block](
                      ginfo.orbital_index(g.local_block) + g.slot_offset) = fills[k];
                }
                full_skeletons[iparticle].push_back(std::move(iter_occupations));
              });
        }
      };

      // Everything past this point evaluates densities. A caller that
      // only wanted to know the shape of the polytope enumerates and stops here.
      if(enumerate_only) {
        enumerate_full_skeletons();
        if(caller_wants_skeletons)
          skeletons = full_skeletons;
        return false;
      }

      // Skeleton-set attempts. When the full enumeration would yield
      // more skeletons than there are particle types (i.e. at least
      // one particle has a degenerate group whose integer occupation
      // patterns produce multiple vertices), first try a "smudged"
      // pass with one collapsed skeleton per particle (built lazily in
      // O(N_group) without enumerating 2^N_group vertices when skeletons
      // are not reused). Only if the collapsed attempt fails to descend
      // do we enumerate and run the full-skeleton pass. Trust-region
      // refits are only enabled on the fallback full-skeleton pass.
      bool try_collapsed = false;
      if(!force_full) {
        if(reuse_skeletons) {
          size_t full_npars = 0;
          for(const auto & trial : full_skeletons)
            full_npars += trial.size();
          try_collapsed = (full_npars > n_particle_types);
        } else {
          try_collapsed = any_degenerate_group;
        }
      }
      const size_t n_attempts = try_collapsed ? 2 : 1;

      SkeletonOccupations trial_occupations_per_particle(n_particle_types);
      last_oda_via_collapsed_ = false;
      bool overall_succ = false;
      for(size_t iattempt = 0; iattempt < n_attempts && !overall_succ; iattempt++) {
        const bool this_attempt_is_collapsed = (try_collapsed && iattempt == 0);
        const bool refits_enabled = (iattempt == n_attempts - 1);

        if(this_attempt_is_collapsed) {
          if(reuse_skeletons) {
            trial_occupations_per_particle = full_skeletons;
            for(auto & particle : trial_occupations_per_particle) {
              if(particle.size() < 2) continue;
              auto avg = particle[0];
              for(size_t s = 1; s < particle.size(); s++)
                for(size_t b = 0; b < avg.size(); b++)
                  avg[b] += particle[s][b];
              for(size_t b = 0; b < avg.size(); b++)
                avg[b] /= Tbase(particle.size());
              particle = { std::move(avg) };
            }
          } else {
            trial_occupations_per_particle.assign(n_particle_types, {});
            for(size_t iparticle = 0; iparticle < n_particle_types; iparticle++) {
              const auto & ginfo = group_info[iparticle];
              if(!ginfo.has_group) {
                trial_occupations_per_particle[iparticle] = single_skeletons[iparticle];
              } else if(ginfo.is_per_block) {
                // Proportional interior filling within each block's own
                // degenerate cluster: preserves every block's pinned count
                // exactly while avoiding full vertex enumeration.
                auto smudged = ginfo.base_occupations;
                for(const auto & bg : ginfo.block_groups) {
                  const Tbase occ_each = bg.num_left / Tbase(bg.n_group);
                  for(size_t k = 0; k < bg.n_group; k++)
                    smudged[bg.local_block](bg.ifill + k) = occ_each;
                }
                trial_occupations_per_particle[iparticle].push_back(std::move(smudged));
              } else {
                // Proportional interior filling n_k = c_k * num_left / max_cap:
                // strictly inside the polytope, exact particle conservation,
                // and identical to the vertex centroid for equal capacities.
                auto smudged = ginfo.base_occupations;
                const Tbase frac = ginfo.num_left / ginfo.maximum_capacity;
                for(size_t k = 0; k < ginfo.group_orbs.size(); k++) {
                  const auto & g = ginfo.group_orbs[k];
                  smudged[g.local_block](
                      ginfo.orbital_index(g.local_block) + g.slot_offset) =
                      g.capacity * frac;
                }
                trial_occupations_per_particle[iparticle].push_back(std::move(smudged));
              }
            }
          }
        } else {
          enumerate_full_skeletons();
          if(caller_wants_skeletons)
            skeletons = full_skeletons;
          trial_occupations_per_particle = std::move(full_skeletons);
        }

        if(exclude_reference) {
          // Reparametrise the polytope so the current density drops
          // out of it. One skeleton is promoted to the lambda = 0
          // vertex and removed from the axes, which leaves n skeletons
          // described by n-1 parameters -- the simplex they span,
          // exactly. Promoting a skeleton without removing it would
          // describe the same simplex with n parameters, and the extra
          // one does nothing: raising its lambda while the slack
          // 1 - sum(lambda) falls moves no density, so the model
          // Hessian would carry a zero mode and the axis vertex would
          // cost a Fock build to re-evaluate the reference.
          //
          // The polytope keeps its shape, {lambda >= 0,
          // sum(lambda) <= 1}, so the QP, the cubic rays and the
          // backoff scaling need no special case. Every vertex is then
          // an Aufbau filling of one common set of orbitals, so every
          // point in it is a convex combination of those and has them
          // as its natural orbitals. Mixing densities that carry
          // *different* orbitals is what makes natural occupations
          // depart from Aufbau, and the current density is the only
          // ingredient that would.
          for(size_t iparticle = 0;
              iparticle < trial_occupations_per_particle.size(); iparticle++) {
            auto & trials = trial_occupations_per_particle[iparticle];
            if(trials.empty()) continue;
            const size_t offset = particle_block_offset(iparticle);
            for(size_t iblock = 0; iblock < trials[0].size(); iblock++)
              reference_occupations[offset + iblock] = trials[0][iblock];
            trials.erase(trials.begin());
          }
          auto reference_build = fock_builder_(
              std::make_pair(reference_orbitals, reference_occupations));
          number_of_fock_evaluations_++;
          reference_energy = reference_build.first;
          // The Fock matrix has to move with the energy. Everything
          // below expands about the reference point: the gradient is
          // tr(F_orig * (P_i - P_orig)) and the off-diagonal curvature
          // tr((F_j - F_orig) * (P_i - P_orig)). Leaving F_orig on the
          // density this vertex replaced pairs one point's energy with
          // another point's Fock matrix, so the expansion is about
          // neither of them.
          reference_fock = reference_build.second;
          // The promoted vertex is a genuine density; let it compete
          // for the solution like any other trial this step evaluates.
          add_entry(std::make_pair(reference_orbitals, reference_occupations),
                    reference_build);
          best_evaluated = std::make_pair(
              std::make_pair(reference_orbitals, reference_occupations),
              reference_build);
          log_(5, "Aufbau cleanup: lambda = 0 vertex set to a skeleton, "
                  "energy % .10f\n", (double) (reference_energy));
        }

        if(iattempt > 0)
          log_(5, "Collapsed polytope did not descend; retrying with full skeleton set.\n");
        size_t npars = 0;
        for(auto & trial: trial_occupations_per_particle)
          npars += trial.size();
        // Record the polytope dimension so the outer SCF state machine
        // can size its post-ODA orbital-rotation burst when the user has not overridden
        // orbital_rotation_steps_after_oda_.
        last_polytope_dimension_ = npars;
        log_(5, "%i parameters in optimal damping (attempt %s)\n", (int) npars,
             n_attempts > 1
               ? (iattempt == 0 ? "collapsed" : "full")
               : "full");
        log_flush_();
        if(npars==0)
          continue;

        // Build mixed density from a parameter vector lambda. Per
        // particle type, the lambda subvector has one entry per skeleton;
        // the residual (1 - sum) goes to the reference density.
        auto interpolate_density = [this, exclude_reference, &reference_orbitals, &reference_occupations, &new_orbitals, &trial_occupations_per_particle](const Vector<Tbase> & lambda) {
          Orbitals<Torb> interp_orbs(reference_orbitals.size());
          OrbitalOccupations<Tbase> interp_occs(reference_orbitals.size());

          size_t iparam=0;
          for(Index iparticle=0; iparticle<number_of_blocks_per_particle_type_.size(); iparticle++) {
            size_t ntrial = trial_occupations_per_particle[iparticle].size();
            if(ntrial==0) {
              // No axes for this particle, so its density is the
              // lambda = 0 vertex and nothing interpolates. Copy the
              // reference across rather than falling through, which
              // would leave this particle's blocks default-constructed
              // and hand back a density with holes in it.
              for(size_t iblock_particle = 0;
                  iblock_particle < (size_t)number_of_blocks_per_particle_type_(iparticle);
                  iblock_particle++) {
                size_t iblock = iblock_particle + particle_block_offset(iparticle);
                interp_orbs[iblock] = reference_orbitals[iblock];
                interp_occs[iblock] = reference_occupations[iblock];
              }
              continue;
            }
            // Project this particle's lambda block onto its simplex
            // {lambda >= 0, sum(lambda) <= 1} before using it.
            //
            // The QP solver enforces that simplex only to the accuracy
            // of its constrained linear solve, so an ill-conditioned
            // reduced Hessian -- exactly what a starting density
            // projected between two different basis sets produces --
            // can leave sum(lambda) above 1 by of order cond * eps.
            // Any overshoot hands old_dm a negative weight and makes
            // the mixed density non-positive-semidefinite, which then
            // surfaces far downstream as a negative natural occupation.
            // Nothing in the algorithm wants lambda outside the
            // simplex: the trial loop only ever scales candidates
            // *down*, so clamping here loses no intended step.
            Vector<Tbase> lam_p = lambda.segment(iparam, ntrial);
            HelperRoutines::project_onto_unit_simplex<Tbase>(lam_p);
            const Tbase lambda_sum = lam_p.sum();
            const Tbase simplex_tol =
                std::max<Tbase>(Tbase(10), Tbase(ntrial))
                * std::numeric_limits<Tbase>::epsilon();
            const Tbase w_old = std::max(Tbase(0), Tbase(1) - lambda_sum);
            const bool at_new_vertex = (Tbase(1) - lambda_sum <= simplex_tol);
            const bool at_old_vertex = (lambda_sum <= simplex_tol);
            const Index nblocks_p = number_of_blocks_per_particle_type_(iparticle);
            const size_t block_offset_p = particle_block_offset(iparticle);
            std::vector<std::string> block_errors(static_cast<size_t>(nblocks_p));

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks_p > 1)
#endif
            for(Index ibp = 0; ibp < nblocks_p; ibp++) {
              const size_t iblock_particle = static_cast<size_t>(ibp);
              size_t iblock = iblock_particle + block_offset_p;
              if(empty_block(iblock))
                continue;

              Vector<Tbase> new_occ = lam_p(0)*trial_occupations_per_particle[iparticle][0][iblock_particle];
              for(size_t itrial=1; itrial<ntrial; itrial++)
                new_occ += lam_p(itrial)*trial_occupations_per_particle[iparticle][itrial][iblock_particle];

              const Tbase eps_occ   = std::numeric_limits<Tbase>::epsilon();
              const Tbase occ_scale = std::max(Tbase(1), maximum_occupation_(iblock));
              const Tbase fail_tol  = std::sqrt(std::sqrt(eps_occ)) * occ_scale;
              const Tbase target_trace =
                  w_old * reference_occupations[iblock].sum() + new_occ.sum();

              // Fast path when the mixed density is already diagonal in a
              // single orthonormal basis: canonical ODA axis vertices
              // (1 - lambda_sum == 0), lambda == 0, or exclude_reference
              // (where reference_orbitals == new_orbitals).
              if(at_new_vertex &&
                 new_orbitals[iblock].rows() == new_orbitals[iblock].cols()) {
                sort_natural_orbitals_descending_(
                    new_orbitals[iblock], new_occ,
                    interp_orbs[iblock], interp_occs[iblock]);
              } else if(at_old_vertex &&
                        reference_orbitals[iblock].rows() == reference_orbitals[iblock].cols()) {
                sort_natural_orbitals_descending_(
                    reference_orbitals[iblock], reference_occupations[iblock],
                    interp_orbs[iblock], interp_occs[iblock]);
              } else if(exclude_reference &&
                        new_orbitals[iblock].rows() == new_orbitals[iblock].cols()) {
                Vector<Tbase> comb_occ =
                    w_old * reference_occupations[iblock] + new_occ;
                sort_natural_orbitals_descending_(
                    new_orbitals[iblock], comb_occ,
                    interp_orbs[iblock], interp_occs[iblock]);
              } else {
                // Interior mixture of two distinct orbital bases. Use the
                // low-rank QR + r x r eigensolve path whenever total active
                // rank r < N / 3, falling back to dense natural_orbitals_
                // otherwise.
                const Index N = new_orbitals[iblock].rows();
                const Tbase act_tol = Tbase(10) * maximum_occupation_(iblock) * eps_occ;
                const auto & ref_occ_b = reference_occupations[iblock];
                Index k_old = 0;
                for(Index k = 0; k < ref_occ_b.size(); k++)
                  if(std::abs(w_old * ref_occ_b(k)) > act_tol) ++k_old;
                Index k_new = 0;
                for(Index k = 0; k < new_occ.size(); k++)
                  if(std::abs(new_occ(k)) > act_tol) ++k_new;
                const Index r = k_old + k_new;

                if(r == 0) {
                  if(new_orbitals[iblock].rows() == new_orbitals[iblock].cols())
                    interp_orbs[iblock] = new_orbitals[iblock];
                  else
                    interp_orbs[iblock] = Matrix<Torb>::Identity(N, N);
                  interp_occs[iblock] = Vector<Tbase>::Zero(N);
                } else if(r * 3 < N) {
                  Matrix<Torb> A(N, r);
                  Vector<Tbase> signs(r);
                  Index col = 0;
                  for(Index k = 0; k < ref_occ_b.size(); k++) {
                    const Tbase wn = w_old * ref_occ_b(k);
                    if(std::abs(wn) > act_tol) {
                      A.col(col) = std::sqrt(std::abs(wn)) * reference_orbitals[iblock].col(k);
                      signs(col) = (wn >= Tbase(0)) ? Tbase(1) : Tbase(-1);
                      ++col;
                    }
                  }
                  for(Index k = 0; k < new_occ.size(); k++) {
                    const Tbase wn = new_occ(k);
                    if(std::abs(wn) > act_tol) {
                      A.col(col) = std::sqrt(std::abs(wn)) * new_orbitals[iblock].col(k);
                      signs(col) = (wn >= Tbase(0)) ? Tbase(1) : Tbase(-1);
                      ++col;
                    }
                  }
                  natural_orbitals_lowrank_(A, signs, Tbase(0),
                                            interp_orbs[iblock], interp_occs[iblock]);
                } else {
                  Matrix<Torb> old_dm = build_density_block_(
                      reference_orbitals[iblock], reference_occupations[iblock],
                      maximum_occupation_(iblock));
                  Matrix<Torb> new_dm = build_density_block_(
                      new_orbitals[iblock], new_occ, maximum_occupation_(iblock));
                  Matrix<Torb> mix_dm = w_old * old_dm + new_dm;
                  // Nothing is snapped to zero here: see
                  // conserve_block_occupations_ for why discarding small
                  // occupations is not free.
                  natural_orbitals_(mix_dm, Tbase(0),
                                    interp_orbs[iblock], interp_occs[iblock]);
                }
              }

              // Capture non-negativity violation rather than throwing across
              // an OpenMP barrier; rethrow deterministically after the loop.
              if(interp_occs[iblock].size() > 0 &&
                 interp_occs[iblock].minCoeff() < -fail_tol) {
                std::ostringstream oss;
                oss << "Negative natural occupation numbers in block " << iblock
                    << "!\n" << interp_occs[iblock];
                block_errors[iblock_particle] = oss.str();
                continue;
              }
              // The target trace comes from the ingredients, not from
              // mix_dm: the orbitals are orthonormal, so each block's
              // density has the trace its occupation vector sums to,
              // and reading it off the inputs keeps the target free of
              // the very roundoff being corrected for.
              conserve_block_occupations_(interp_occs[iblock], target_trace);
            }
            for(Index ibp = 0; ibp < nblocks_p; ibp++) {
              if(!block_errors[static_cast<size_t>(ibp)].empty())
                throw std::logic_error(block_errors[static_cast<size_t>(ibp)]);
            }
            iparam += ntrial;
          }
          if(iparam != (size_t)lambda.size())
            throw std::logic_error("Indexing inconsistency in optimal_damping_step\n");

          return std::make_pair(interp_orbs, interp_occs);
        };

        auto evaluate = [this, &interpolate_density](const Vector<Tbase> & lambda) {
          auto dm = interpolate_density(lambda);
          auto fock = fock_builder_(dm);
          return std::make_pair(dm, fock);
        };

        // Trace of ``(D_a - D_b) F`` over blocks [b_begin, b_end) given
        // pre-materialised Hermitian density blocks: since D_a - D_b is
        // Hermitian, Re(tr((D_a - D_b) F)) equals Re(vec(D_a - D_b)^dagger
        // vec(F)), evaluated as a contiguous unit-stride dot product with
        // zero temporary matrix allocation.
        auto trace_diff_range = [this](const std::vector<Matrix<Torb>> & D_a,
                                       const std::vector<Matrix<Torb>> & D_b,
                                       const FockMatrix<Torb> & fock,
                                       size_t b_begin, size_t b_end) {
          Tbase tr = Tbase(0);
          for(size_t iblock = b_begin; iblock < b_end; iblock++) {
            if(empty_block(iblock))
              continue;
            const Index sz = fock[iblock].size();
            const Eigen::Map<const Vector<Torb>> va(D_a[iblock].data(), sz);
            const Eigen::Map<const Vector<Torb>> vb(D_b[iblock].data(), sz);
            const Eigen::Map<const Vector<Torb>> vf(fock[iblock].data(), sz);
            tr += std::real((va - vb).dot(vf));
          }
          return tr;
        };
        auto trace_diff = [&trace_diff_range](
                              const std::vector<Matrix<Torb>> & D_a,
                              const std::vector<Matrix<Torb>> & D_b,
                              const FockMatrix<Torb> & fock) {
          return trace_diff_range(D_a, D_b, fock, 0, fock.size());
        };

        Vector<Tbase> x0 = Vector<Tbase>::Zero(npars);
        const Tbase E_orig = reference_energy;
        const auto & F_orig = reference_fock;
        const DensityMatrix<Torb,Tbase> P_orig = std::make_pair(reference_orbitals, reference_occupations);

        // Evaluate each canonical vertex (one lambda_i = 1, others 0).
        // The axis-vertex densities all share the same orbitals
        // (new_orbitals) and differ only in their occupation vectors,
        // so they go through the batched Fock-builder helper which the
        // caller can override to amortise integral / grid setup.
        std::vector<DensityMatrix<Torb,Tbase>> axis_densities(npars);
        for(size_t idim=0; idim<npars; idim++) {
          x0.setZero();
          x0(idim) = Tbase(1);
          axis_densities[idim] = interpolate_density(x0);
        }
        auto axis_fock = evaluate_batch_(axis_densities);

        std::vector<std::pair<DensityMatrix<Torb,Tbase>,FockBuilderReturn<Torb,Tbase>>> evaluations(npars);
        for(size_t idim=0; idim<npars; idim++) {
          evaluations[idim] = std::make_pair(std::move(axis_densities[idim]),
                                             std::move(axis_fock[idim]));
          log_(5, "Roothaan step in dimension %i yields energy % .10f change %e\n",
                 (int) idim, (double) (evaluations[idim].second.first), (double) (evaluations[idim].second.first - E_orig));
        }

        // Build a second-order Taylor model of the energy on the product
        // of per-particle simplices around lambda = 0:
        //   E(lambda) ~= E_orig + g^T lambda + 0.5 lambda^T H lambda.
        // Gradient: g_i = tr(F_orig * (P_i - P_orig)).
        // Diagonal Hessian: H_ii = 2*(E_i - E_orig - g_i), the Hermite
        //   quadratic fit through (0, E_orig, g_i) and (1, E_i).
        // Off-diagonal Hessian: H_ij ~= tr((F_j - F_orig) * (P_i - P_orig)),
        //   exact when the energy is quadratic in P (Hartree-Fock) and a
        //   second-order finite difference otherwise; symmetrized over (i,j).
        // No additional Fock evaluations beyond the npars axis vertices.
        //
        // Materialise D_orig and each D_axis[i] once; the trace-diff
        // helper then does O(npars^2) elementwise-product traces on
        // those cached blocks rather than rebuilding a density matrix
        // per call.
        const std::vector<Matrix<Torb>> D_orig = build_density_blocks_(P_orig);
        std::vector<std::vector<Matrix<Torb>>> D_axis(npars);
        for(size_t i=0; i<npars; i++)
          D_axis[i] = build_density_blocks_(evaluations[i].first);

        // Map each axis parameter to its owning particle type, local trial
        // index, and block slice [b_begin, b_end). Because axis i leaves all
        // other particle types at D_orig, D_axis[i] - D_orig vanishes outside
        // that particle's blocks.
        std::vector<size_t> axis_particle(npars);
        std::vector<size_t> axis_trial(npars);
        std::vector<size_t> axis_b_begin(npars);
        std::vector<size_t> axis_b_end(npars);
        {
          size_t idx_ax = 0;
          for(size_t p = 0; p < n_particle_types; p++) {
            const size_t b0 = static_cast<size_t>(particle_block_offset(p));
            const size_t b1 = b0 + static_cast<size_t>(number_of_blocks_per_particle_type_(p));
            for(size_t t = 0; t < trial_occupations_per_particle[p].size(); t++) {
              axis_particle[idx_ax] = p;
              axis_trial[idx_ax] = t;
              axis_b_begin[idx_ax] = b0;
              axis_b_end[idx_ax] = b1;
              ++idx_ax;
            }
          }
        }

        Vector<Tbase> grad(npars);
        const Index npars_idx = static_cast<Index>(npars);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(npars_idx > 1)
#endif
        for(Index ii = 0; ii < npars_idx; ii++) {
          const size_t i = static_cast<size_t>(ii);
          grad(i) = trace_diff_range(D_axis[i], D_orig, F_orig,
                                     axis_b_begin[i], axis_b_end[i]);
        }
        // Precompute T_mat(i, j) = tr((D_axis[i] - D_orig) * F_j) once in
        // parallel (summed only over axis i's particle blocks). This supplies
        // both the off-diagonal Hessian entries and all 1D axis slopes at t=1
        // in npars^2 traces total without loss of precision.
        Matrix<Tbase> T_mat(npars, npars);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(npars_idx > 1)
#endif
        for(Index ii = 0; ii < npars_idx; ii++) {
          const size_t i = static_cast<size_t>(ii);
          for(size_t j = 0; j < npars; j++)
            T_mat(i, j) = trace_diff_range(D_axis[i], D_orig,
                                           evaluations[j].second.second,
                                           axis_b_begin[i], axis_b_end[i]);
        }
        Matrix<Tbase> hess(npars, npars);
        for(size_t i = 0; i < npars; i++) {
          Tbase E_i = evaluations[i].second.first;
          hess(i, i) = 2*(E_i - E_orig - grad(i));
          for(size_t j = i + 1; j < npars; j++) {
            Tbase from_j = T_mat(i, j) - grad(i);
            Tbase from_i = T_mat(j, i) - grad(j);
            hess(i, j) = (Tbase(1)/Tbase(2))*(from_j + from_i);
            hess(j, i) = hess(i, j);
          }
        }

        // Particle layout for the polytope: each active particle's lambda
        // sub-vector lives on its own simplex {lambda >= 0, sum(lambda) <= 1}.
        std::vector<size_t> particle_off, particle_len;
        {
          size_t off = 0;
          for(Index p=0; p<number_of_blocks_per_particle_type_.size(); p++) {
            size_t nt = trial_occupations_per_particle[p].size();
            if(nt > 0) {
              particle_off.push_back(off);
              particle_len.push_back(nt);
            }
            off += nt;
          }
        }
        // Minimise the quadratic model on the product-of-simplices
        // polytope via the active-set QP solver. The previous code
        // enumerated every face of the polytope (product over particles
        // of 2^(n_p+1)-1 faces), which is intractable when degenerate
        // groups span several blocks and produce npars in the tens.
        const Tbase eps = std::numeric_limits<Tbase>::epsilon();
        auto model_value = [&](const Vector<Tbase> & lam) {
          return E_orig + grad.dot(lam) + (Tbase(1)/Tbase(2))*(lam.transpose()*hess*lam).value();
        };
        (void) model_value;
        Vector<Tbase> lam_opt;
        Tbase model_min;
        std::tie(lam_opt, model_min) = solve_polytope_qp_(
            hess, grad, E_orig, particle_off, particle_len);
        log_(5, "Quadratic model minimum at lambda = (");
        for(Index i=0; i<lam_opt.size(); i++)
          log_(5, "%s%g", i ? "," : "", (double) (lam_opt(i)));
        log_(5, "), model energy change %e\n", (double) (model_min - E_orig));

        // Candidate list: (lambda, tag, model-predicted energy at lambda).
        // The QP model gives one; along each 1D axis and each pair-
        // diagonal edge we also fit a cubic Hermite polynomial through
        // the two endpoint energies and the two endpoint slopes. Those
        // four data exactly determine a cubic and cost no Fock builds
        // beyond the npars axis vertices already evaluated. Interior
        // minima of each 1D cubic become candidates, scored by that
        // polynomial's own value at the root (the multi-dimensional
        // quadratic underestimates 1D non-linearity along the ray).
        //
        // A quartic is deliberately NOT used. Along a linear ray in
        // density space the Hartree-Fock energy is exactly quadratic, so
        // the cubic already carries a spare order for the
        // exchange-correlation non-linearity. More to the point, no
        // genuinely independent fifth datum is available for free:
        //   * H_ii = 2 (E_1 - E_0 - g_0) is itself the Hermite quadratic
        //     through the same three data, so imposing it makes the
        //     quartic's residual vanish identically -- it adds nothing.
        //   * E'(1) - E'(0) is a function of two constraints the fit
        //     already carries; its residual equals -a3/2 of this very
        //     cubic, i.e. the same information redistributed.
        // Both would also form that residual as a difference of two
        // total energies, so near convergence they amplify roundoff into
        // spurious stationary points. A real fifth datum would need a
        // midpoint energy (an extra Fock build per ray) or the
        // exchange-correlation kernel, which the Fock-builder interface
        // does not expose.
        struct Candidate {
          Vector<Tbase> lam;
          std::string tag;
          Tbase model_score;
        };
        std::vector<Candidate> candidates;
        if(lam_opt.template lpNorm<Eigen::Infinity>() > 100*eps)
          candidates.push_back({lam_opt, "model min", model_min});

        // Fit the cubic through (0, E0, dE0) and (1, E1, dE1) and emit a
        // candidate at each interior minimum. ``place`` writes the root
        // into the lambda vector for the ray being probed.
        auto add_cubic_candidates =
            [&](Tbase E0, Tbase dE0, Tbase E1, Tbase dE1,
                const std::string & tag, auto && place) {
          auto c = HelperRoutines::fit_cubic_polynomial_with_derivatives<Tbase>(
                       E0, dE0, Tbase(1), E1, dE1);
          std::pair<Tbase, Tbase> zeros;
          try {
            zeros = std::apply(HelperRoutines::cubic_polynomial_zeros<Tbase>, c);
          } catch(std::logic_error &) {
            return;   // constant derivative, or no real stationary point
          }
          const std::array<Tbase, 4> coeffs = {std::get<0>(c), std::get<1>(c),
                                               std::get<2>(c), std::get<3>(c)};
          bool emitted = false;
          Tbase first_root = Tbase(0);
          for(Tbase z : {zeros.first, zeros.second}) {
            if(!(z > 100*eps && z < Tbase(1) - 100*eps))
              continue;
            // Keep minima only: f''(z) = 2 a2 + 6 a3 z > 0. The other
            // root of the derivative is a maximum and is never a useful
            // trial step. This is the same test the sigma line search
            // applies to its cubic fits.
            if(!(Tbase(2)*coeffs[2] + Tbase(6)*coeffs[3]*z > Tbase(0)))
              continue;
            // cubic_polynomial_zeros returns a doubled root when the
            // cubic degenerates to a quadratic; do not emit it twice.
            if(emitted && std::abs(z - first_root) <= 100*eps)
              continue;
            Vector<Tbase> xc = Vector<Tbase>::Zero(npars);
            place(z, xc);
            candidates.push_back({std::move(xc), tag,
                                  HelperRoutines::evaluate_polynomial<Tbase, 4>(coeffs, z)});
            emitted = true;
            first_root = z;
          }
        };

        for(size_t i=0; i<npars; i++) {
          Tbase E_i = evaluations[i].second.first;
          Tbase g_i = grad(i);
          add_cubic_candidates(E_orig, g_i, E_i, T_mat(i, i),
                               std::string("cubic axis ") + std::to_string(i),
                               [i](Tbase z, Vector<Tbase> & xc) { xc(i) = z; });
        }
        // Pair-diagonal cubics along each edge from vertex e_i to vertex
        // e_j, parameterised by t with lambda = (1-t) e_i + t e_j.
        //
        // For intra-particle edges (axis_particle[i] == axis_particle[j]),
        // both vertices share the exact same orthonormal basis new_orbitals
        // and differ only on the small set of varying orbitals (typically the
        // degenerate cluster). Computing
        //   tr((D_j - D_i) * F) = sum_v (n_j(v) - n_i(v)) * Re(c_v^dag F c_v)
        // differences the occupations directly (preserving full relative
        // accuracy even for coalescing skeletons, with zero core-orbital
        // cancellation) in O(npars * N_var * N^2 + npars^2 * N_var) instead
        // of npars*(npars-1) full N^2 traces. Inter-particle edges use
        // direct trace_diff(D_axis[j], D_axis[i], F) in parallel.
        bool all_new_orbs_square = true;
        for(size_t b = 0; b < new_orbitals.size(); b++) {
          if(!empty_block(b) && new_orbitals[b].rows() != new_orbitals[b].cols()) {
            all_new_orbs_square = false;
            break;
          }
        }
        using VaryingOrb = std::tuple<size_t, size_t, Index>; // (iblock, local_block, iorb)
        std::vector<std::vector<VaryingOrb>> varying_orbs(n_particle_types);
        std::vector<std::vector<Tbase>> eps_var(npars);
        if(all_new_orbs_square) {
          for(size_t p = 0; p < n_particle_types; p++) {
            const auto & trials_p = trial_occupations_per_particle[p];
            if(trials_p.size() < 2) continue;
            const size_t b0 = static_cast<size_t>(particle_block_offset(p));
            const size_t nb = static_cast<size_t>(number_of_blocks_per_particle_type_(p));
            for(size_t bp = 0; bp < nb; bp++) {
              const size_t iblock = b0 + bp;
              if(empty_block(iblock)) continue;
              const Index norb = trials_p[0][bp].size();
              for(Index iorb = 0; iorb < norb; iorb++) {
                const Tbase n0 = trials_p[0][bp](iorb);
                bool varies = false;
                for(size_t t = 1; t < trials_p.size(); t++) {
                  if(trials_p[t][bp](iorb) != n0) {
                    varies = true;
                    break;
                  }
                }
                if(varies)
                  varying_orbs[p].emplace_back(iblock, bp, iorb);
              }
            }
          }
          // Evaluate Re(c_v^dag F_k c_v) once per vertex k for its particle's
          // varying orbitals.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(npars_idx > 1)
#endif
          for(Index ki = 0; ki < npars_idx; ki++) {
            const size_t k = static_cast<size_t>(ki);
            const size_t p = axis_particle[k];
            const auto & vorbs = varying_orbs[p];
            eps_var[k].resize(vorbs.size());
            const auto & F_k = evaluations[k].second.second;
            for(size_t v = 0; v < vorbs.size(); v++) {
              const size_t iblock = std::get<0>(vorbs[v]);
              const Index iorb = std::get<2>(vorbs[v]);
              const auto c_v = new_orbitals[iblock].col(iorb);
              eps_var[k][v] = std::real(c_v.dot(F_k[iblock] * c_v));
            }
          }
        }

        std::vector<std::pair<size_t, size_t>> edge_pairs;
        edge_pairs.reserve(npars * (npars > 0 ? npars - 1 : 0) / 2);
        for(size_t i = 0; i < npars; i++)
          for(size_t j = i + 1; j < npars; j++)
            edge_pairs.emplace_back(i, j);
        std::vector<std::pair<Tbase, Tbase>> edge_slopes(edge_pairs.size());
        const Index nedges_idx = static_cast<Index>(edge_pairs.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nedges_idx > 1)
#endif
        for(Index ei = 0; ei < nedges_idx; ei++) {
          const size_t e = static_cast<size_t>(ei);
          const size_t i = edge_pairs[e].first;
          const size_t j = edge_pairs[e].second;
          if(all_new_orbs_square && axis_particle[i] == axis_particle[j]) {
            const size_t p = axis_particle[i];
            const size_t ti = axis_trial[i];
            const size_t tj = axis_trial[j];
            const auto & vorbs = varying_orbs[p];
            Tbase s_i = Tbase(0);
            Tbase s_j = Tbase(0);
            for(size_t v = 0; v < vorbs.size(); v++) {
              const size_t bp = std::get<1>(vorbs[v]);
              const Index iorb = std::get<2>(vorbs[v]);
              const Tbase dn =
                  trial_occupations_per_particle[p][tj][bp](iorb)
                  - trial_occupations_per_particle[p][ti][bp](iorb);
              s_i += dn * eps_var[i][v];
              s_j += dn * eps_var[j][v];
            }
            edge_slopes[e].first = s_i;
            edge_slopes[e].second = s_j;
          } else {
            const auto & F_i = evaluations[i].second.second;
            const auto & F_j = evaluations[j].second.second;
            edge_slopes[e].first = trace_diff(D_axis[j], D_axis[i], F_i);
            edge_slopes[e].second = trace_diff(D_axis[j], D_axis[i], F_j);
          }
        }
        for(size_t e = 0; e < edge_pairs.size(); e++) {
          const size_t i = edge_pairs[e].first;
          const size_t j = edge_pairs[e].second;
          Tbase E_i = evaluations[i].second.first;
          Tbase E_j = evaluations[j].second.first;
          add_cubic_candidates(E_i, edge_slopes[e].first, E_j, edge_slopes[e].second,
                               std::string("cubic edge ") + std::to_string(i) + "-" + std::to_string(j),
                               [i,j](Tbase z, Vector<Tbase> & xc) {
                                 xc(i) = Tbase(1) - z;
                                 xc(j) = z;
                               });
        }

        // Rank candidates by their model-predicted energy so the trial
        // loop tries the most-promising step first. For HF the model
        // is exact along any linear ray, so the top candidate is the
        // true minimum and a single Fock build lands the ODA step; for
        // DFT the ordering is still an accurate heuristic near
        // convergence, cutting the trial loop from O(N) Fock builds to
        // one whenever the model doesn't lie.
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate & a, const Candidate & b) {
                    return a.model_score < b.model_score;
                  });

        if(verbosity_ >= 5) {
          size_t n_model = 0, n_axis = 0, n_edge = 0;
          for(const auto & cand : candidates) {
            if(cand.tag == "model min") n_model++;
            else if(cand.tag.rfind("cubic axis", 0) == 0) n_axis++;
            else if(cand.tag.rfind("cubic edge", 0) == 0) n_edge++;
          }
          log_(5, "Trial loop: %zu candidates (%zu quadratic-model + "
                 "%zu cubic-axis + %zu cubic-edge); ordered by "
                 "predicted energy so the first Fock build usually "
                 "lands the ODA step.\n",
                 candidates.size(), n_model, n_axis, n_edge);
        }

        // Trial loop: at each backoff scale, evaluate candidates in
        // ranked order and stop at the first descent step. When the
        // model is accurate (always for HF along a linear ray, and
        // typically for DFT near convergence) the first candidate wins
        // and only a single Fock build runs per ODA step. Rejected
        // candidates still feed the orbital history via add_entry, so
        // subsequent DIIS iterations see the trial densities.
        //
        // The loop is deliberately not gated on the model's own
        // predicted gain, the way the refit below is. It looks like it
        // should be: near convergence a polytope whose quadratic model
        // predicts 3.5e-10 Eh can run eight candidates over six
        // backoff scales and spend 67 Fock builds to arrive back at
        // the energy it started from. But those builds are not idle --
        // the rejected trials enter the history, and the extrapolation
        // then has iterates to work with that it otherwise would not.
        // Gating the loop on a predicted gain below
        // minimum_useful_descent_() saved a third of the builds on La+
        // M=3 and cost convergence on Fe M=5 and La+ M=3 outright, on
        // both core types.
        bool succ = false;
        Vector<Tbase> x_accepted;
        std::pair<DensityMatrix<Torb,Tbase>,FockBuilderReturn<Torb,Tbase>> eval_accepted;
        for(int scalefac=0; scalefac<=5; scalefac++) {
          Tbase scale = std::pow(Tbase(2), -scalefac);
          for(const auto & cand : candidates) {
            Vector<Tbase> x_scaled = scale * cand.lam;
            auto eval = evaluate(x_scaled);
            number_of_fock_evaluations_++;
            // Only the excluded-reference path wants this, and there
            // best_evaluated was seeded from the promoted vertex above,
            // so the comparison always has something to compare to.
            if(exclude_reference
               && eval.second.first < best_evaluated.second.first)
              best_evaluated = eval;
            bool ok = add_entry(eval.first, eval.second);
            if(ok) {
              succ = true;
              x_accepted = x_scaled;
              eval_accepted = std::move(eval);
            }
            log_(10, "ODA %s at scale %g gives E = % .10f, change %e%s\n",
                   cand.tag.c_str(), (double) (scale), (double) (ok ? eval_accepted.second.first : eval.second.first),
                   (double) ((ok ? eval_accepted.second.first : eval.second.first) - E_orig),
                   ok ? " (accepted)" : "");
            if(ok) break;
          }
          if(succ) break;
        }

        // Trust-region refinement: after the initial descent, re-anchor
        // the polytope quadratic model at the accepted iterate using
        // the gradient observed there (free -- F_accepted has just been
        // computed) and re-solve the QP. Along a linear ray in density
        // space the Hartree-Fock energy is exactly quadratic, so this
        // converges in one refit; for DFT a few iterations catch the
        // residual non-quadraticity that the initial axis-vertex data
        // missed. Each refit costs one Fock build. The refined
        // densities also flow through add_entry so DIIS sees them.
        //
        // Refinement stops when any of:
        //   (a) the QP anchor barely moves (|dlambda|_inf < 100 eps);
        //   (b) the actual energy drop this refit is below one tenth
        //       of the SCF convergence threshold (further Fock builds
        //       cannot influence the outer SCF stopping decision);
        //   (c) the refit fails to descend;
        //   (d) max_oda_refits_ iterations have been taken.
        if(succ && refits_enabled && max_oda_refits_ > 0) {
          // Anchor for the "worth refining" test: use the improvement
          // achieved by the accepted initial trial-loop step. Refits
          // that squeeze at most one-tenth of the convergence threshold
          // out of it cannot change the outer SCF's stopping decision.
          const Tbase refit_progress_tol = minimum_useful_descent_();
          for(int refit=0; refit < max_oda_refits_; refit++) {
            const auto & F_at_x = eval_accepted.second.second;
            Tbase E_at_x = eval_accepted.second.first;
            Vector<Tbase> g_at_x(npars);
            for(size_t i=0; i<npars; i++)
              g_at_x(i) = trace_diff(D_axis[i], D_orig, F_at_x);
            // Re-express the model anchored at x_accepted in the QP's
            // canonical (E_const + g*lambda + 0.5 lambda^T H lambda)
            // form. Expanding the Taylor around x_accepted:
            //   E(lambda) = E_at_x + g_at_x . (lambda - x_accepted)
            //             + 0.5 (lambda - x_accepted)^T H (lambda - x_accepted).
            Vector<Tbase> g_eff = g_at_x - hess * x_accepted;
            Tbase E_eff = E_at_x - g_at_x.dot(x_accepted)
                        + Tbase(1)/Tbase(2) * (x_accepted.transpose() * hess * x_accepted).value();
            Vector<Tbase> lam_new;
            Tbase model_min_new;
            std::tie(lam_new, model_min_new) = solve_polytope_qp_(
                hess, g_eff, E_eff, particle_off, particle_len);
            Vector<Tbase> delta = lam_new - x_accepted;
            Tbase delta_inf = delta.template lpNorm<Eigen::Infinity>();
            if(delta_inf < Tbase(100) * eps) {
              log_(10, "ODA refit %i: |dlambda|_inf = %e below noise, model has "
                       "converged at the accepted iterate.\n", refit + 1, (double) (delta_inf));
              break;
            }
            // Predicted improvement pre-check: if the QP's own model
            // says the new anchor barely lowers the energy, we can bail
            // without building the Fock. The model is exact for HF
            // along a linear ray and typically accurate for DFT near
            // convergence, so trusting its prediction here saves a Fock
            // per idle refit call.
            Tbase model_delta = model_min_new - E_at_x;
            if(-model_delta < refit_progress_tol) {
              log_(10, "ODA refit %i: model predicts progress %e below %e; "
                       "skipping Fock build and exiting refinement.\n",
                       refit + 1, (double) (-model_delta), (double) (refit_progress_tol));
              break;
            }
            auto eval_new = evaluate(lam_new);
            number_of_fock_evaluations_++;
            bool ok = add_entry(eval_new.first, eval_new.second);
            Tbase E_new = eval_new.second.first;
            Tbase delta_E = E_new - E_at_x;
            log_(10, "ODA refit %i: |dlambda|_inf = %e, model E = % .10f, "
                     "actual E = % .10f, change %e%s\n",
                     refit + 1, (double) (delta_inf), (double) (model_min_new), (double) (E_new), (double) (delta_E),
                     ok ? " (accepted)" : "");
            if(!ok) {
              // Refined step didn't improve on the previously accepted
              // one. Keep the previous accept and stop refining.
              break;
            }
            x_accepted = lam_new;
            eval_accepted = std::move(eval_new);
            if(-delta_E < refit_progress_tol) {
              // Improvement is smaller than a fraction of the SCF
              // convergence threshold; further refits cannot influence
              // the outer stopping decision. Take the last accepted
              // iterate and let DIIS spend its Fock builds instead.
              log_(10, "ODA refit %i: further refit progress %e below "
                       "%e; exiting refinement loop.\n",
                       refit + 1, (double) (-delta_E), (double) (refit_progress_tol));
              break;
            }
          }
        }

        if(succ && this_attempt_is_collapsed)
          last_oda_via_collapsed_ = true;
        overall_succ = succ;
      }  // end for(iattempt)

      if(overall_succ) {
        // ODA has globally rearranged the orbital basis (and possibly
        // the occupation pattern), so the orbital-rotation history no
        // longer describes the current iterate.
        // The end-of-iteration cleanup() in run() runs the density-
        // matrix-difference pruning; doing it here too would print the
        // "Density matrix difference ..." line twice per ODA iteration.
        clear_orbital_rotation_history_();
      }
      // Honour the skeletons out-parameter contract whenever the caller passed
      // an empty SkeletonOccupations reference, even if the collapsed pass succeeded.
      if(caller_wants_skeletons && skeletons.empty()) {
        enumerate_full_skeletons();
        skeletons = full_skeletons;
      }
      // Update the active-rotation count seen at the new iterate so the
      // outer state machine can size its orbital-rotation burst from it.
      last_active_rotation_count_ = compute_active_rotation_count();
      return overall_succ;
    }

    void cleanup() {
      // Pruning compares every entry against the lowest-energy one, so
      // with fewer than two there is nothing to compare and nothing to
      // remove. Leaving early also keeps the unsigned ``size()-1``
      // below from wrapping on an empty history, and the reads of
      // ``density_differences(0)`` and ``idx(0)`` from running off the
      // end of a vector that would have no entries. A one-entry
      // history reaches here whenever a step declines to evaluate any
      // density -- which needs the method set to leave the stall exit
      // unreachable, as ``ODA + CG`` and ``ODA + LBFGS`` do, DIIS
      // being absent.
      if(orbital_history_.size() < 2)
        return;

      Vector<Tbase> density_differences = Vector<Tbase>::Zero(orbital_history_.size()-1);
      for(size_t ihist=1;ihist<orbital_history_.size();ihist++) {
        density_differences(ihist-1)=density_matrix_difference(ihist, 0);
      }
      if(verbosity_ >= 10) {
        log_stream_(10) << "Density differences: " << density_differences.transpose() << std::endl;
      } else if(verbosity_>=5) {
        log_(5, "Density matrix difference %e between lowest-energy and newest entry\n",(double) (density_differences(0)));
      }

      // Sort the differences
      IndexVector idx(sort_index_ascending(density_differences));
      // Pick the indices that don't satisfy the criterion
      Tbase ref_diff = density_differences(idx(0));
      IndexVector sub_idx = find_indices_where(idx, [&](Index k){
        return density_restart_factor_*density_differences(k) > ref_diff;
      });
      if(sub_idx.size()) {
        IndexVector filtered_idx(sub_idx.size());
        for(Index k=0;k<sub_idx.size();k++)
          filtered_idx(k) = idx(sub_idx(k));
        // Sort descending
        std::sort(filtered_idx.data(), filtered_idx.data()+filtered_idx.size(), std::greater<Index>());
        log_(10, "Removing %i entries corresponding to large change in density matrix\n",(int) filtered_idx.size());
        for(Index k=0;k<filtered_idx.size();k++) {
          Index ihistm1 = filtered_idx(k);
          // Remember the off-by-one in the indices
          orbital_history_.erase(orbital_history_.begin()+ihistm1+1);
        }
        prune_diis_caches_();
      }
    }

    // --- Orbital-rotation step infrastructure ----------------------
    //
    // scaled_steepest_descent_step() (PR+ CG) and lbfgs_step()
    // (limited-memory BFGS, follow-up) both follow the same outline:
    //
    //   1. Pseudo-diagonalise F within equal-occupation sub-blocks to
    //      get a canonical orbital basis and orbital energies eps.
    //   2. Collect orbital-rotation degrees of freedom (b, i, j) with
    //      different occupations.
    //   3. Compute the gradient g_alpha and diagonal Hessian h_alpha.
    //   4. Build a descent direction d, possibly with curvature
    //      correction (PR+ CG or L-BFGS).
    //   5. Run a sigma-line-search along C(t) = C_pseudo * exp(t K).
    //
    // Steps 1-3 and the K, t_max, evaluate-at, slope-at-trial pieces
    // of step 5 are shared. The two algorithms differ only in how
    // step 4 builds the trial-1 direction (PR+ CG mix vs L-BFGS two-
    // loop recursion) and in what state they carry between calls.
    struct RotationStepContext {
      Orbitals<Torb> C_pseudo;
      OrbitalOccupations<Tbase> n_ref;
      std::vector<Vector<Tbase>> eps;
      std::vector<OrbitalRotation> dofs;
      Vector<Tbase> g;
      Vector<Tbase> h;
      Tbase E_ref = 0;
      size_t n_dof = 0;
      size_t n_par = 0;
      bool is_complex = false;

      std::vector<size_t> occupation_offset;
      std::vector<size_t> occupation_block;
      size_t n_occ = 0;
      Vector<Tbase> g_occ;
    };

    bool build_rotation_step_context_(RotationStepContext & ctx) const {
      if(orbital_history_.empty()) return false;

      ctx.n_ref = get_orbital_occupations();
      ctx.E_ref = get_energy();
      size_t nblocks = ctx.n_ref.size();
      ctx.is_complex = Eigen::NumTraits<Torb>::IsComplex;

      // Step 1: pseudo-diagonalise F within equal-occupation sub-blocks
      // (reusing the per-iterate cache and returning F_pseudo directly
      // without recomputing C_pseudo^dag F_ref C_pseudo).
      FockMatrix<Torb> F_pseudo;
      pseudo_canonicalise_current_(ctx.C_pseudo, ctx.eps, F_pseudo);

      // Step 2: collect orbital-rotation degrees of freedom (i > j
      // pairs within the same block, with non-trivially different
      // occupations). Equal-occupation pairs are gauge directions
      // and excluded.
      for(size_t b = 0; b < nblocks; b++) {
        if(empty_block(b) || ctx.C_pseudo[b].cols() == 0) {
          continue;
        }
        Index n_b = ctx.C_pseudo[b].cols();
        for(Index i = 0; i < n_b; i++)
          for(Index j = 0; j < i; j++)
            if(std::abs(ctx.n_ref[b](i) - ctx.n_ref[b](j)) >= occupation_change_threshold_)
              ctx.dofs.emplace_back(b, i, j);
      }
      if(ctx.dofs.empty()) {
        log_(5, "Rotation step: no orbital rotation degrees of freedom.\n");
        return false;
      }

      // Step 3: gradient g_alpha = 2 Re(F_ij)(n_j - n_i) and diagonal
      // Hessian estimate h_alpha = 2 (eps_i - eps_j)(n_j - n_i). For
      // complex orbitals the real and imaginary parts of K_ij are
      // independent DOFs sharing h.
      ctx.n_dof = ctx.dofs.size();
      ctx.n_par = ctx.is_complex ? 2 * ctx.n_dof : ctx.n_dof;
      ctx.g = Vector<Tbase>::Zero(ctx.n_par);
      ctx.h = Vector<Tbase>::Zero(ctx.n_par);
      for(size_t a = 0; a < ctx.n_dof; a++) {
        const auto & dof = ctx.dofs[a];
        size_t b = std::get<0>(dof);
        Index i = std::get<1>(dof);
        Index j = std::get<2>(dof);
        Tbase dn = ctx.n_ref[b](j) - ctx.n_ref[b](i);
        Tbase de = ctx.eps[b](i) - ctx.eps[b](j);
        Torb Fij = F_pseudo[b](i, j);
        ctx.g(a) = 2 * std::real(Fij) * dn;
        ctx.h(a) = 2 * de * dn;
        if(ctx.is_complex) {
          ctx.g(ctx.n_dof + a) = 2 * std::imag(Fij) * dn;
          ctx.h(ctx.n_dof + a) = ctx.h(a);
        }
      }

      // Step 4: occupation coordinates and the Janak gradient on
      // them. Cheap, and built whether or not the step will use them,
      // so that the curvature pairs can be laid out the same way
      // without asking which step is being taken.
      ctx.occupation_offset.assign(nblocks, 0);
      ctx.n_occ = 0;
      for(size_t b = 0; b < nblocks; b++) {
        ctx.occupation_offset[b] = ctx.n_occ;
        const Index n_b = ctx.C_pseudo[b].cols();
        for(Index k = 0; k < n_b; k++)
          ctx.occupation_block.push_back(b);
        ctx.n_occ += (size_t) n_b;
      }
      ctx.g_occ = Vector<Tbase>::Zero((Index) ctx.n_occ);
      for(size_t b = 0; b < nblocks; b++)
        for(Index k = 0; k < ctx.C_pseudo[b].cols(); k++)
          ctx.g_occ((Index) ctx.occupation_offset[b] + k) = ctx.eps[b](k);
      return true;
    }

    size_t particle_type_of_block_(size_t iblock) const {
      size_t offset = 0;
      for(Index p = 0; p < number_of_blocks_per_particle_type_.size(); p++) {
        offset += (size_t) number_of_blocks_per_particle_type_(p);
        if(iblock < offset) return (size_t) p;
      }
      std::ostringstream oss;
      oss << "Block " << iblock << " belongs to no particle type!\n";
      throw std::logic_error(oss.str());
    }

    Vector<Tbase> preconditioned_sd_direction_(
        const RotationStepContext & ctx, Tbase sigma) const {
      Vector<Tbase> d(ctx.n_par);
      for(size_t k = 0; k < ctx.n_par; k++)
        d(k) = -ctx.g(k) / (sigma + std::max(Tbase(0), ctx.h(k)));
      return d;
    }

    Orbitals<Torb> build_K_(const Vector<Tbase> & d,
                            const RotationStepContext & ctx) const {
      Orbitals<Torb> K(ctx.C_pseudo.size());
      for(size_t b = 0; b < ctx.C_pseudo.size(); b++)
        if(ctx.C_pseudo[b].cols() > 0)
          K[b] = Matrix<Torb>::Zero(ctx.C_pseudo[b].cols(), ctx.C_pseudo[b].cols());
      for(size_t a = 0; a < ctx.n_dof; a++) {
        const auto & dof = ctx.dofs[a];
        size_t b = std::get<0>(dof);
        Index i = std::get<1>(dof);
        Index j = std::get<2>(dof);
        if constexpr (!Eigen::NumTraits<Torb>::IsComplex) {
          K[b](i, j) = d(a);
          K[b](j, i) = -d(a);
        } else {
          Torb val(d(a), d(ctx.n_dof + a));
          K[b](i, j) = val;
          K[b](j, i) = -std::conj(val);
        }
      }
      return K;
    }

    Tbase t_max_for_K_(const Orbitals<Torb> & K) const {
      const Index nblocks = static_cast<Index>(K.size());
      std::vector<Tbase> block_max_abs(K.size(), Tbase(0));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks > 1)
#endif
      for(Index b = 0; b < nblocks; b++) {
        const size_t ub = static_cast<size_t>(b);
        if(K[ub].size() == 0) continue;
        block_max_abs[ub] = spectral_norm_antihermitian(K[ub]);
      }
      Tbase t_max = std::numeric_limits<Tbase>::max();
      for(size_t b = 0; b < K.size(); b++) {
        if(block_max_abs[b] > Tbase(0))
          t_max = std::min(t_max, Tbase(M_PI / 2) / block_max_abs[b]);
      }
      return t_max;
    }

    void partition_rotation_orbitals_(
        const OrbitalBlockOccupations<Tbase> & n_b,
        Tbase max_occ,
        std::vector<Index> & active_idx,
        std::vector<Index> & passive_idx) const {
      const Index n = n_b.size();
      const Tbase half_tol = occupation_change_threshold_ / Tbase(2);
      Index cnt_zero = 0;
      Index cnt_full = 0;
      for(Index i = 0; i < n; i++) {
        if(std::abs(n_b(i)) < half_tol) ++cnt_zero;
        if(std::abs(n_b(i) - max_occ) < half_tol) ++cnt_full;
      }
      const Tbase anchor = (cnt_zero >= cnt_full) ? Tbase(0) : max_occ;
      active_idx.clear();
      passive_idx.clear();
      active_idx.reserve(static_cast<size_t>(n));
      passive_idx.reserve(static_cast<size_t>(n));
      for(Index i = 0; i < n; i++) {
        if(std::abs(n_b(i) - anchor) < half_tol)
          passive_idx.push_back(i);
        else
          active_idx.push_back(i);
      }
    }

    std::pair<DensityMatrix<Torb, Tbase>, FockBuilderReturn<Torb, Tbase>>
    evaluate_rotation_at_(const Orbitals<Torb> & K, Tbase t,
                          const RotationStepContext & ctx,
                          const OrbitalOccupations<Tbase> & occupations) {
      size_t nblocks = ctx.C_pseudo.size();
      Orbitals<Torb> C_new(nblocks);
      const Index nblocks_idx = static_cast<Index>(nblocks);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks_idx > 1)
#endif
      for(Index bi = 0; bi < nblocks_idx; bi++) {
        const size_t b = static_cast<size_t>(bi);
        if(ctx.C_pseudo[b].cols() == 0) {
          C_new[b] = ctx.C_pseudo[b];
          continue;
        }
        std::vector<Index> active_idx, passive_idx;
        partition_rotation_orbitals_(ctx.n_ref[b], maximum_occupation_(b),
                                     active_idx, passive_idx);
        Matrix<Torb> tK = t * K[b];
        C_new[b] = apply_expm_antihermitian_lowrank(
            ctx.C_pseudo[b], tK, active_idx, passive_idx);
      }
      DensityMatrix<Torb, Tbase> dm = std::make_pair(C_new, occupations);
      auto fock = fock_builder_(dm);
      number_of_fock_evaluations_++;
      return std::make_pair(dm, fock);
    }

    void gradient_at_trial_(const RotationStepContext & ctx,
                            const Orbitals<Torb> & C_trial,
                            const FockMatrix<Torb> & F_trial,
                            const OrbitalOccupations<Tbase> & n_trial,
                            Vector<Tbase> & g_rot,
                            Vector<Tbase> & g_occ,
                            bool need_g_occ = true) const {
      const size_t nblocks = C_trial.size();
      std::vector<Matrix<Torb>> F_MO(nblocks);
      std::vector<Vector<Tbase>> diag_F_MO(nblocks);
      std::vector<uint8_t> use_full(nblocks, 0);
      std::vector<std::vector<Index>> active_row(nblocks);

      const Index nblocks_idx = static_cast<Index>(nblocks);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks_idx > 1)
#endif
      for(Index bi = 0; bi < nblocks_idx; bi++) {
        const size_t b = static_cast<size_t>(bi);
        const Index n_b = C_trial[b].cols();
        if(n_b == 0) continue;
        std::vector<Index> active_idx, passive_idx;
        partition_rotation_orbitals_(ctx.n_ref[b], maximum_occupation_(b),
                                     active_idx, passive_idx);
        const Index k = static_cast<Index>(active_idx.size());
        if(k == 0 && !need_g_occ) continue;
        // Symmetrise F_trial before projecting, matching compute_orbitals,
        // commutator_block_, and pseudo_canonicalise_, so grid-based Fock
        // builders with a small anti-Hermitian residual yield identical
        // gradients regardless of whether i or j falls in the active set.
        Matrix<Torb> F_sym =
            (Tbase(1)/Tbase(2)) * (F_trial[b] + F_trial[b].adjoint());
        if(k * 2 < n_b) {
          Matrix<Torb> C_act;
          if(k > 0) {
            active_row[b].assign(static_cast<size_t>(n_b), Index{-1});
            C_act.resize(C_trial[b].rows(), k);
            for(Index r = 0; r < k; r++) {
              const Index idx = active_idx[static_cast<size_t>(r)];
              active_row[b][static_cast<size_t>(idx)] = r;
              C_act.col(r) = C_trial[b].col(idx);
            }
          }
          if(need_g_occ) {
            const Matrix<Torb> FC = F_sym * C_trial[b];
            diag_F_MO[b] =
                C_trial[b].conjugate().cwiseProduct(FC).colwise().sum().real().transpose();
            if(k > 0)
              F_MO[b] = C_act.adjoint() * FC;
          } else {
            F_MO[b] = (C_act.adjoint() * F_sym) * C_trial[b];
          }
        } else {
          use_full[b] = 1;
          F_MO[b] = C_trial[b].adjoint() * F_sym * C_trial[b];
          if(need_g_occ)
            diag_F_MO[b] = F_MO[b].diagonal().real();
        }
      }
      g_rot = Vector<Tbase>::Zero(ctx.n_par);
      for(size_t a = 0; a < ctx.n_dof; a++) {
        const auto & dof = ctx.dofs[a];
        size_t b = std::get<0>(dof);
        Index i = std::get<1>(dof);
        Index j = std::get<2>(dof);
        Torb Fij;
        if(use_full[b]) {
          Fij = F_MO[b](i, j);
        } else {
          const Index ri = active_row[b][static_cast<size_t>(i)];
          if(ri >= 0) {
            Fij = F_MO[b](ri, j);
          } else {
            const Index rj = active_row[b][static_cast<size_t>(j)];
            const Torb Fji = F_MO[b](rj, i);
            if constexpr (Eigen::NumTraits<Torb>::IsComplex)
              Fij = std::conj(Fji);
            else
              Fij = Fji;
          }
        }
        Tbase dn = n_trial[b](j) - n_trial[b](i);
        g_rot(a) = 2 * std::real(Fij) * dn;
        if(ctx.is_complex)
          g_rot(ctx.n_dof + a) = 2 * std::imag(Fij) * dn;
      }
      if(need_g_occ) {
        g_occ = Vector<Tbase>::Zero((Index) ctx.n_occ);
        for(size_t k = 0; k < ctx.n_occ; k++) {
          const size_t b = ctx.occupation_block[k];
          const Index i = (Index) (k - ctx.occupation_offset[b]);
          g_occ((Index) k) = diag_F_MO[b](i);
        }
      } else {
        g_occ.resize(0);
      }
    }

    Tbase joint_slope_(const RotationStepContext & ctx,
                       const Vector<Tbase> & d_rot,
                       const Vector<Tbase> & g_rot,
                       const Vector<Tbase> & d_occ,
                       const Vector<Tbase> & g_occ) const {
      Tbase slope = d_rot.dot(g_rot);
      if(d_occ.size() > 0) slope += d_occ.dot(g_occ);
      return slope;
    }

    OrbitalOccupations<Tbase> occupations_at_(const RotationStepContext & ctx,
                                              const Vector<Tbase> & d_occ,
                                              Tbase t) const {
      if(d_occ.size() == 0) return ctx.n_ref;
      OrbitalOccupations<Tbase> n = ctx.n_ref;
      for(size_t k = 0; k < ctx.n_occ; k++) {
        const size_t b = ctx.occupation_block[k];
        const Index i = (Index) (k - ctx.occupation_offset[b]);
        n[b](i) = std::min(maximum_occupation_((Index) b),
                           std::max(Tbase(0),
                                    n[b](i) + t * d_occ((Index) k)));
      }
      return n;
    }

    template<typename Trial0DirectionFunc>
    bool sigma_line_search_(const RotationStepContext & ctx,
                            Trial0DirectionFunc trial_0_direction,
                            Vector<Tbase> & d_accepted,
                            Tbase & t_accepted,
                            const char * tag) {
      const Tbase sigma_0 = initial_level_shift_;
      const int max_sigma_trials = 3;
      const int max_t_trials = 8;
      const Tbase t_floor_ratio = Tbase(1e-6);
      const Tbase gnorm2 = ctx.g.dot(ctx.g);
      const Tbase slope_u_at_0 = -gnorm2 / sigma_0;

      Tbase sigma = sigma_0;
      bool first_sigma = true;
      bool have_sigma_cubic = false;
      Tbase E_first_sigma_trial = ctx.E_ref;
      Tbase slope_u_at_1 = 0;

      bool success = false;
      for(int sigma_trial = 0; sigma_trial < max_sigma_trials && !success; sigma_trial++) {
        Vector<Tbase> d_occ;
        Vector<Tbase> d = first_sigma
          ? trial_0_direction(sigma, d_occ)
          : preconditioned_sd_direction_(ctx, sigma);

        Tbase slope_0 = joint_slope_(ctx, d, ctx.g, d_occ, ctx.g_occ);
        if(!std::isfinite(slope_0) || slope_0 >= 0) {
          log_(5, "%s: direction at sigma = %e is not descent (g.d = %e).\n",
                 tag, (double) (sigma), (double) (slope_0));
          sigma *= 2;
          first_sigma = false;
          continue;
        }

        Orbitals<Torb> K = build_K_(d, ctx);
        const Tbase t_max = t_max_for_K_(K);
        if(!std::isfinite(t_max) || t_max <= 0) {
          log_(5, "%s: t_max not well-defined at sigma = %e.\n", tag, (double) (sigma));
          sigma *= 2;
          first_sigma = false;
          continue;
        }

        // Inner t-walk: cubic-Hermite-refined Armijo line search.
        Tbase t = std::min(Tbase(1), t_max);
        const Tbase t_floor = t_max * t_floor_ratio;
        bool first_t_trial_in_sigma = true;
        for(int t_trial = 0; t_trial < max_t_trials && !success; t_trial++) {
          const OrbitalOccupations<Tbase> n_t = occupations_at_(ctx, d_occ, t);
          auto trial_result = evaluate_rotation_at_(K, t, ctx, n_t);
          Tbase E_t = trial_result.second.first;
          log_(5, "%s: trial sigma %e t %e, energy % .10f, change %e\n",
                 tag, (double) (sigma), (double) (t), (double) (E_t), (double) (E_t - ctx.E_ref));

          if(E_t < ctx.E_ref) {
            add_entry(trial_result.first, trial_result.second);
            d_accepted = d;
            t_accepted = t;
            success = true;
            break;
          }

          // Failed t-trial: gather slope at the trial point so we can
          // predict either where the slope flips sign (overshoot) or
          // where the interior minimum of a non-monotonic profile sits.
          Vector<Tbase> g_t, g_occ_t;
          gradient_at_trial_(ctx, trial_result.first.first,
                             trial_result.second.second, n_t, g_t, g_occ_t,
                             /*need_g_occ=*/d_occ.size() > 0);
          Tbase slope_t = joint_slope_(ctx, d, g_t, d_occ, g_occ_t);

          // Record info for the outer sigma cubic Hermite (only the
          // very first trial in this sigma-trial provides it).
          if(first_sigma && first_t_trial_in_sigma) {
            Tbase dEdsigma = 0;
            for(size_t k = 0; k < ctx.n_par; k++) {
              Tbase denom = sigma_0 + std::max(Tbase(0), ctx.h(k));
              dEdsigma += g_t(k) * ctx.g(k) / (denom * denom);
            }
            slope_u_at_1 = -sigma_0 * dEdsigma;
            E_first_sigma_trial = E_t;
            have_sigma_cubic = true;
          }
          first_t_trial_in_sigma = false;

          if(t <= t_floor) break;

          // Predict next t from the cubic Hermite fit on [0, t] with
          // E(0) = E_ref, E'(0) = slope_0, E(t) = E_t, E'(t) = slope_t.
          Tbase t_next = t * Tbase(1)/Tbase(2);
          try {
            auto cubic = HelperRoutines::fit_cubic_polynomial_with_derivatives<Tbase>(
                ctx.E_ref, slope_0, t, E_t, slope_t);
            Tbase a2 = std::get<2>(cubic);
            Tbase a3 = std::get<3>(cubic);
            auto roots = HelperRoutines::cubic_polynomial_zeros<Tbase>(
                std::get<0>(cubic), std::get<1>(cubic), a2, a3);
            Tbase t_star = std::numeric_limits<Tbase>::quiet_NaN();
            for(Tbase r : {roots.first, roots.second}) {
              if(!(r > 0 && r < t)) continue;
              if(2*a2 + 6*a3*r > 0) { t_star = r; break; }
            }
            if(std::isfinite(t_star) && t_star > 0 && t_star < t) {
              t_next = t_star;
              log_(5, "%s: cubic Hermite predicts t = %e (in [0, %e]).\n",
                     tag, (double) (t_next), (double) (t));
            }
          } catch(const std::logic_error &) {
            // Cubic derivative has no real roots; fall through to halving.
          }
          if(t_next < t_floor) t_next = t_floor;
          if(t_next >= t)      t_next = t * Tbase(1)/Tbase(2);  // ensure progress
          t = t_next;
        }
        if(success) break;

        first_sigma = false;
        if(sigma_trial + 1 == max_sigma_trials) break;

        // Outer sigma fallback: predict the next sigma from a cubic
        // Hermite fit in u = sigma_0/sigma using slope_u data, or fall
        // back to geometric doubling.
        Tbase sigma_next = sigma * 2;
        if(have_sigma_cubic) {
          auto cubic = HelperRoutines::fit_cubic_polynomial_with_derivatives<Tbase>(
              ctx.E_ref, slope_u_at_0, Tbase(1), E_first_sigma_trial, slope_u_at_1);
          Tbase a2 = std::get<2>(cubic);
          Tbase a3 = std::get<3>(cubic);
          try {
            auto roots = HelperRoutines::cubic_polynomial_zeros<Tbase>(
                std::get<0>(cubic), std::get<1>(cubic), a2, a3);
            Tbase u_star = std::numeric_limits<Tbase>::quiet_NaN();
            for(Tbase u : {roots.first, roots.second}) {
              if(!(u > 0 && u < 1)) continue;
              if(2*a2 + 6*a3*u > 0) { u_star = u; break; }
            }
            if(std::isfinite(u_star) && u_star > 0 && u_star < 1) {
              Tbase predicted = sigma_0 / u_star;
              if(std::isfinite(predicted) && predicted > sigma
                 && predicted < sigma * 100) {
                sigma_next = predicted;
                log_(5, "%s: cubic Hermite predicts sigma = %e (u* = %e).\n",
                       tag, (double) (sigma_next), (double) (u_star));
              }
            }
          } catch(const std::logic_error &) {
            // Cubic derivative has no real roots; fall through to geometric.
          }
        }
        sigma = sigma_next;
      }
      return success;
    }

    void apply_pr_plus_cg_mix_(Vector<Tbase> & d,
                               const RotationStepContext & ctx) const {
      if(previous_orbital_gradient_.size() != ctx.g.size()
         || previous_orbital_direction_.size() != ctx.g.size()
         || previous_orbital_dofs_ != ctx.dofs)
        return;
      Tbase denom = previous_orbital_gradient_.dot(previous_orbital_gradient_);
      if(denom <= std::numeric_limits<Tbase>::min()) return;
      Tbase beta_PR = ctx.g.dot(ctx.g - previous_orbital_gradient_) / denom;
      Tbase beta = std::max(beta_PR, Tbase(0));
      Vector<Tbase> d_cg = d + beta * previous_orbital_direction_;
      if(d_cg.dot(ctx.g) < 0) {
        log_(5, "Scaled SD: CG update with beta = %e (PR = %e).\n", (double) (beta), (double) (beta_PR));
        d = d_cg;
      } else if(verbosity_ >= 5) {
        log_(5, "Scaled SD: CG direction not descent, resetting to preconditioned SD.\n");
      }
    }

    bool scaled_steepest_descent_step() {
      RotationStepContext ctx;
      if(!build_rotation_step_context_(ctx)) return false;

      Vector<Tbase> d_accepted;
      Tbase t_accepted = 0;
      bool success = sigma_line_search_(
          ctx,
          [&](Tbase sigma, Vector<Tbase> &) {
            Vector<Tbase> d = preconditioned_sd_direction_(ctx, sigma);
            apply_pr_plus_cg_mix_(d, ctx);
            return d;
          },
          d_accepted,
          t_accepted,
          "Scaled SD");

      if(success) {
        previous_orbital_gradient_ = ctx.g;
        previous_orbital_direction_ = d_accepted;
        previous_orbital_dofs_ = ctx.dofs;
      } else {
        previous_orbital_gradient_.resize(0);
        previous_orbital_direction_.resize(0);
        previous_orbital_dofs_.clear();
      }
      return success;
    }

    void clear_orbital_rotation_history_() {
      previous_orbital_gradient_.resize(0);
      previous_orbital_direction_.resize(0);
      previous_orbital_dofs_.clear();
      lbfgs_ = LBFGSState();
    }

    Vector<Tbase> lbfgs_direction_(
        const RotationStepContext & ctx, Tbase sigma) const {
      const auto & s = lbfgs_.s;
      const auto & y = lbfgs_.y;
      const auto & rho = lbfgs_.rho;
      Vector<Tbase> q = ctx.g;
      size_t m = s.size();
      std::vector<Tbase> alpha(m);
      for(size_t i = m; i-- > 0;) {
        alpha[i] = rho[i] * s[i].dot(q);
        q -= alpha[i] * y[i];
      }
      Vector<Tbase> r(ctx.n_par);
      for(size_t k = 0; k < ctx.n_par; k++)
        r(k) = q(k) / (sigma + std::max(Tbase(0), ctx.h(k)));
      for(size_t i = 0; i < m; i++) {
        Tbase beta = rho[i] * y[i].dot(r);
        r += (alpha[i] - beta) * s[i];
      }
      return -r;
    }

    static constexpr Tbase lbfgs_minimum_relative_descent_ = Tbase(0.5);

    void apply_lbfgs_correction_(Vector<Tbase> & d,
                                 const RotationStepContext & ctx) const {
      if(lbfgs_.s.empty()) return;
      if(lbfgs_.history_dofs != ctx.dofs) return;
      Vector<Tbase> d_lbfgs = lbfgs_direction_(ctx, initial_level_shift_);
      Tbase rate_lbfgs = -d_lbfgs.dot(ctx.g) / d_lbfgs.norm();
      Tbase rate_sd = -d.dot(ctx.g) / d.norm();
      if(rate_lbfgs >= lbfgs_minimum_relative_descent_ * rate_sd) {
        log_(5, "L-BFGS: applying two-loop direction (history size %zu).\n",
               lbfgs_.s.size());
        d = d_lbfgs;
      } else if(verbosity_ >= 5) {
        log_(5, "L-BFGS: two-loop direction descends at %e per unit length "
                "against preconditioned SD's %e, keeping SD.\n",
             (double) (rate_lbfgs), (double) (rate_sd));
      }
    }

    bool lbfgs_step() {
      RotationStepContext ctx;
      if(!build_rotation_step_context_(ctx)) return false;
      LBFGSState & st = lbfgs_;

      // Promote the pending (s, g_prev) into a full (s, y) history
      // pair using the current gradient, but only if the DOF set is
      // unchanged since the pair was recorded.
      if(st.pending_s.size() == (Index)ctx.n_par
         && st.pending_g.size() == (Index)ctx.n_par
         && st.history_dofs == ctx.dofs) {
        Vector<Tbase> y = ctx.g - st.pending_g;
        Tbase ys = y.dot(st.pending_s);
        if(ys > std::numeric_limits<Tbase>::min()) {
          st.s.push_back(st.pending_s);
          st.y.push_back(y);
          st.rho.push_back(Tbase(1) / ys);
          while(st.s.size() > (size_t) maximum_history_length_) {
            st.s.pop_front();
            st.y.pop_front();
            st.rho.pop_front();
          }
        } else if(verbosity_ >= 5) {
          log_(5, "L-BFGS: curvature condition violated (y.s = %e), pair dropped.\n", (double) (ys));
        }
      } else if(!st.history_dofs.empty() && st.history_dofs != ctx.dofs) {
        st = LBFGSState();
      }
      // Pending pair has been consumed; clear it before this step.
      st.pending_s.resize(0);
      st.pending_g.resize(0);

      Vector<Tbase> d_accepted;
      Tbase t_accepted = 0;
      bool success = sigma_line_search_(
          ctx,
          [&](Tbase sigma, Vector<Tbase> &) {
            Vector<Tbase> d = preconditioned_sd_direction_(ctx, sigma);
            apply_lbfgs_correction_(d, ctx);
            return d;
          },
          d_accepted,
          t_accepted,
          "L-BFGS");

      if(success) {
        // s is the displacement the step actually made, t*d, not the
        // direction d: the gradient difference y that pairs with it was
        // measured across exp(t*K), and the line search routinely
        // accepts t several orders of magnitude away from 1.
        st.pending_s = t_accepted * d_accepted;
        st.pending_g = ctx.g;
        st.history_dofs = ctx.dofs;
      } else {
        st = LBFGSState();
      }
      return success;
    }

    struct ARHModel {
      Matrix<Tbase> Q, W, B;
      size_t n_rotation = 0;
      size_t n_occupation = 0;
      Tbase occupation_scale = 1;
      Tbase rotation_curvature = 0;

      ARHModel rotation_block() const {
        ARHModel block;
        block.Q = Q.topRows((Index) n_rotation);
        block.W = W.topRows((Index) n_rotation);
        block.B = B;
        block.n_rotation = n_rotation;
        block.occupation_scale = occupation_scale;
        block.rotation_curvature = rotation_curvature;
        return block;
      }
    };

    size_t arh_curvature_pairs_(const RotationStepContext & ctx,
                                Matrix<Tbase> & S, Matrix<Tbase> & Y,
                                size_t & skipped_incommensurate,
                                Tbase & occupation_scale,
                                Tbase & rotation_curvature) const {
      skipped_incommensurate = 0;
      occupation_scale = 1;
      rotation_curvature = 0;
      const size_t nhist = orbital_history_.size();
      const size_t nblocks = ctx.C_pseudo.size();
      if(nhist < 2) return 0;

      std::vector<Matrix<Torb>> D0(nblocks), F0(nblocks), F0_mo(nblocks);
      for(size_t b = 0; b < nblocks; b++) {
        if(ctx.C_pseudo[b].cols() == 0) continue;
        D0[b] = get_density_matrix_block(0, b);
        F0[b] = get_fock_matrix_block(0, b);
        F0_mo[b] = ctx.C_pseudo[b].adjoint() * F0[b] * ctx.C_pseudo[b];
      }

      // Coordinate layout: the rotation amplitudes, followed by one
      // occupation coordinate per orbital, as
      // build_rotation_step_context_ laid them out. Sharing the layout
      // is what lets the joint step solve the model the pairs are
      // built in without a second accounting of which coordinate is
      // which.
      const size_t n_occupation = ctx.n_occ;
      const size_t n_extended = ctx.n_par + n_occupation;

      const size_t max_pairs =
        std::min(nhist - 1, (size_t) maximum_history_length_);
      S.resize(n_extended, max_pairs);
      Y.resize(n_extended, max_pairs);

      size_t npairs = 0;
      for(size_t ihist = 1; ihist < nhist && npairs < max_pairs; ihist++) {
        // An entry whose orbital count differs cannot be projected on
        // the current DOF set at all; one taken at different
        // occupations can, the occupation change being carried by the
        // extra coordinates below.
        bool commensurate = true;
        for(size_t b = 0; b < nblocks && commensurate; b++) {
          if(ctx.C_pseudo[b].cols() == 0) continue;
          if(get_orbital_occupation_block(ihist, b).size()
               != ctx.n_ref[b].size())
            commensurate = false;
        }
        if(!commensurate) {
          skipped_incommensurate++;
          continue;
        }

        // Density and Fock differences in the reference MO basis. The
        // pseudo-canonicalisation only mixes orbitals of equal
        // occupation, so D_0 is diag(n_ref) in this basis and the
        // difference is the displacement from it.
        std::vector<Matrix<Torb>> dD(nblocks), dF(nblocks);
        for(size_t b = 0; b < nblocks; b++) {
          if(ctx.C_pseudo[b].cols() == 0) continue;
          const auto & Cp = ctx.C_pseudo[b];
          dD[b] = Cp.adjoint()
            * (get_density_matrix_block(ihist, b) - D0[b]) * Cp;
          dF[b] = Cp.adjoint()
            * (get_fock_matrix_block(ihist, b) - F0[b]) * Cp;
        }

        Vector<Tbase> s = Vector<Tbase>::Zero(n_extended);
        Vector<Tbase> y = Vector<Tbase>::Zero(n_extended);
        for(size_t a = 0; a < ctx.n_dof; a++) {
          const auto & dof = ctx.dofs[a];
          size_t b = std::get<0>(dof);
          Index i = std::get<1>(dof);
          Index j = std::get<2>(dof);
          // Occupation differences of the two points. They coincide
          // unless the entry was taken at different occupations, and
          // which one belongs where is not a free choice.
          //
          // Writing U = C_0^dag C_i = exp(kappa), the density
          // difference in the reference MO basis is
          //     (U n_i U^dag)_ij ~ kappa_ij (n_i,j - n_i,i)
          // off the diagonal, carrying the occupations of the *entry*.
          // Dividing by the reference's instead scales the
          // displacement by the ratio of the two, which does not
          // vanish as the step shrinks: measured at 90% error, flat in
          // the step length, against an error linear in it for the
          // entry's.
          //
          // The gradient follows the same rule. In the reference chart
          // the derivative at the displaced point is
          // tr(F_i . dD/dx_a) with dD/dx_a = C_0 [T_a, n_i] C_0^dag,
          // so it too is weighted by the entry's occupations, and the
          // change is the difference of two differently weighted
          // terms rather than one weighting of the Fock difference.
          const Tbase dn_ref = ctx.n_ref[b](j) - ctx.n_ref[b](i);
          const auto & n_entry = get_orbital_occupation_block(ihist, b);
          const Tbase dn_entry = n_entry(j) - n_entry(i);
          if(!(std::abs(dn_entry) >= occupation_change_threshold_)) continue;

          const Torb dDij = dD[b](i, j);
          const Torb F0ij = F0_mo[b](i, j);
          const Torb Fiij = F0ij + dF[b](i, j);
          s(a) = std::real(dDij) / dn_entry;
          y(a) = 2 * (std::real(Fiij) * dn_entry - std::real(F0ij) * dn_ref);
          if(ctx.is_complex) {
            s(ctx.n_dof + a) = std::imag(dDij) / dn_entry;
            y(ctx.n_dof + a) =
              2 * (std::imag(Fiij) * dn_entry - std::imag(F0ij) * dn_ref);
          }
        }
        // Occupation coordinates. An occupation change is diagonal in
        // the reference MO basis and a rotation is off-diagonal, so
        // the two read off disjoint parts of the very same matrices:
        // the displacement is the diagonal of dD and the gradient
        // change the diagonal of dF, the derivative of the energy
        // with respect to an occupation being that orbital's energy
        // (Janak), which is what the ODA occupation gradient uses.
        //
        // Including them is what makes the pair *consistent* when the
        // occupations moved between the two entries: the Fock
        // difference responds to the whole move, so pairing it with a
        // displacement that described only the rotation would charge
        // occupation-driven curvature to rotation directions.
        //
        // The check on all this is that the extended inner product is
        // s.y = tr(dD dF) in the reference MO basis, with off-diagonal
        // pairs counted twice and the diagonal once -- which is where
        // the factor of 2 on the rotation coordinates comes from.
        for(size_t b = 0; b < nblocks; b++) {
          if(ctx.C_pseudo[b].cols() == 0) continue;
          for(Index k = 0; k < ctx.C_pseudo[b].cols(); k++) {
            const size_t idx = ctx.n_par + ctx.occupation_offset[b] + (size_t) k;
            s(idx) = std::real(dD[b](k, k));
            y(idx) = std::real(dF[b](k, k));
          }
        }

        if(!s.allFinite() || !y.allFinite()) continue;
        if(!(s.norm() > 0)) continue;
        S.col(npairs) = s;
        Y.col(npairs) = y;
        npairs++;
      }
      S.conservativeResize(n_extended, npairs);
      Y.conservativeResize(n_extended, npairs);
      if(npairs > 0 && n_occupation > 0)
        rescale_occupation_coordinates_(ctx.n_par, S, Y, occupation_scale,
                                        rotation_curvature);
      return npairs;
    }

    void rescale_occupation_coordinates_(size_t n_rotation,
                                         Matrix<Tbase> & S,
                                         Matrix<Tbase> & Y,
                                         Tbase & scale_out,
                                         Tbase & rotation_curvature) const {
      scale_out = 1;
      rotation_curvature = 0;
      const Index n_occ = S.rows() - (Index) n_rotation;
      const auto S_rot = S.topRows((Index) n_rotation);
      const auto Y_rot = Y.topRows((Index) n_rotation);
      const Tbase norm_rot = S_rot.squaredNorm();
      if(norm_rot > 0) {
        const Tbase curvature_rot =
          S_rot.cwiseProduct(Y_rot).sum() / norm_rot;
        if(curvature_rot > 0) rotation_curvature = curvature_rot;
      }

      Tbase scale = arh_occupation_scale_;
      if(!(scale > 0)) {
        const auto S_occ = S.bottomRows(n_occ);
        const auto Y_occ = Y.bottomRows(n_occ);
        const Tbase norm_occ = S_occ.squaredNorm();
        if(!(rotation_curvature > 0) || !(norm_occ > 0)) return;
        const Tbase curvature_occ =
          S_occ.cwiseProduct(Y_occ).sum() / norm_occ;
        if(!(curvature_occ > 0)) return;
        scale = std::sqrt(curvature_occ / rotation_curvature);
        if(!std::isfinite((double) scale) || !(scale > 0)) return;
        log_(5, "ARH: occupation coordinates scaled by %e"
                " (curvature %e against %e).\n", (double) scale,
             (double) curvature_occ, (double) rotation_curvature);
      }
      S.bottomRows(n_occ) *= scale;
      Y.bottomRows(n_occ) /= scale;
      scale_out = scale;
    }

    bool arh_model_(const RotationStepContext & ctx, ARHModel & model) const {
      Matrix<Tbase> S, Y;
      size_t skipped = 0;
      const size_t npairs =
        arh_curvature_pairs_(ctx, S, Y, skipped, model.occupation_scale,
                             model.rotation_curvature);
      if(skipped > 0)
        log_(5, "ARH: %zu history entries skipped, their orbital counts"
                " differing from the current ones.\n", skipped);
      if(npairs == 0) return false;

      // Orthonormalise through the Gram matrix rather than by an SVD
      // of the tall factor: S^T S is npairs x npairs with npairs at
      // most the history depth, so this is one small symmetric
      // eigendecomposition instead of a decomposition of an
      // n_par x npairs matrix. Squaring the condition number is
      // acceptable precisely because the directions that squaring
      // hurts are the ones being dropped.
      const Matrix<Tbase> gram = S.transpose() * S;
      Vector<Tbase> ev;
      Matrix<Tbase> gram_evecs;
      sym_eig(gram, ev, gram_evecs, true);
      if(ev.size() == 0) return false;
      const Tbase ev_max = ev.maxCoeff();
      if(!(ev_max > 0)) return false;
      // Eigenvalues of S^T S are squared singular values, so a
      // relative cutoff on the singular values squares here too.
      const Tbase cut =
        arh_subspace_threshold_ * arh_subspace_threshold_ * ev_max;

      std::vector<Index> keep;
      for(Index k = 0; k < ev.size(); k++)
        if(ev(k) > cut) keep.push_back(k);
      if(keep.empty()) return false;

      const Index nkeep = (Index) keep.size();
      Matrix<Tbase> scale(npairs, nkeep);
      for(Index c = 0; c < nkeep; c++)
        scale.col(c) =
          gram_evecs.col(keep[c]) / std::sqrt(ev(keep[c]));
      // S = Q A with A = diag(sigma) V^T, so Q = S V diag(1/sigma) and
      // the secant data carries over to the orthonormal basis with the
      // same factor. When directions have been dropped A is not square
      // and A^+ makes W the least-squares fit to the curvature the
      // retained directions actually carry.
      // Orthonormalise and impose the secant in the *extended* space,
      // so that a history entry whose occupations moved contributes
      // the curvature it actually carries rather than a rotation-only
      // caricature of it.
      model.Q = S * scale;
      model.W = Y * scale;
      const Matrix<Tbase> QtW = model.Q.transpose() * model.W;
      model.B = Tbase(0.5) * (QtW + QtW.transpose());
      model.n_rotation = ctx.n_par;
      model.n_occupation = ctx.n_occ;

      log_(5, "ARH: %zu curvature pairs, %i subspace directions retained.\n",
           npairs, (int) nkeep);
      return true;
    }

    bool solve_arh_model_(const ARHModel & model,
                          const Vector<Tbase> & diagonal_inverse,
                          const Vector<Tbase> & rhs,
                          Vector<Tbase> & solution) const {
      const Vector<Tbase> Dirhs = diagonal_inverse.cwiseProduct(rhs);
      const Index nk = model.Q.cols();
      if(nk == 0) { solution = Dirhs; return true; }

      Matrix<Tbase> U(diagonal_inverse.size(), 2 * nk);
      U.leftCols(nk) = model.Q;
      U.rightCols(nk) = model.W;
      Matrix<Tbase> Minv = Matrix<Tbase>::Zero(2 * nk, 2 * nk);
      Minv.topRightCorner(nk, nk).setIdentity();
      Minv.bottomLeftCorner(nk, nk).setIdentity();
      Minv.bottomRightCorner(nk, nk) = model.B;

      const Matrix<Tbase> DiU = diagonal_inverse.asDiagonal() * U;
      const Matrix<Tbase> core = Minv + U.transpose() * DiU;
      const Vector<Tbase> w = core.partialPivLu().solve(U.transpose() * Dirhs);
      if(!w.allFinite()) return false;
      solution = Dirhs - DiU * w;
      return solution.allFinite();
    }

    Vector<Tbase> rotation_diagonal_inverse_(const RotationStepContext & ctx,
                                             Tbase sigma) const {
      Vector<Tbase> Dinv(ctx.n_par);
      for(size_t k = 0; k < ctx.n_par; k++)
        Dinv(k) = Tbase(1) / (sigma + std::max(Tbase(0), ctx.h(k)));
      return Dinv;
    }

    Vector<Tbase> arh_direction_(const RotationStepContext & ctx, Tbase sigma,
                                 const ARHModel & model) const {
      const Vector<Tbase> Dinv = rotation_diagonal_inverse_(ctx, sigma);
      Vector<Tbase> step;
      if(!solve_arh_model_(model.rotation_block(), Dinv, ctx.g, step))
        return -Dinv.cwiseProduct(ctx.g);
      return -step;
    }

    enum class OccupationBound { free, lower, upper };

    std::vector<OccupationBound>
    initial_occupation_active_set_(const RotationStepContext & ctx) const {
      const size_t n_types =
        (size_t) number_of_blocks_per_particle_type_.size();
      const Tbase tol = occupation_change_threshold_;

      // Chemical potential of every particle type.
      std::vector<Tbase> mu(n_types, 0);
      std::vector<size_t> n_fractional(n_types, 0);
      std::vector<Tbase> highest_full(n_types,
                                      -std::numeric_limits<Tbase>::max());
      std::vector<Tbase> lowest_empty(n_types,
                                      std::numeric_limits<Tbase>::max());
      for(size_t k = 0; k < ctx.n_occ; k++) {
        const size_t b = ctx.occupation_block[k];
        const size_t p = particle_type_of_block_(b);
        const Tbase n_k = ctx.n_ref[b]((Index) (k - ctx.occupation_offset[b]));
        const Tbase eps_k = ctx.g_occ((Index) k);
        if(n_k <= tol) {
          lowest_empty[p] = std::min(lowest_empty[p], eps_k);
        } else if(n_k >= maximum_occupation_((Index) b) - tol) {
          highest_full[p] = std::max(highest_full[p], eps_k);
        } else {
          mu[p] += eps_k;
          n_fractional[p]++;
        }
      }
      for(size_t p = 0; p < n_types; p++) {
        if(n_fractional[p] > 0) {
          mu[p] /= Tbase(n_fractional[p]);
        } else if(highest_full[p] > -std::numeric_limits<Tbase>::max()
                  && lowest_empty[p] < std::numeric_limits<Tbase>::max()) {
          mu[p] = (Tbase(1) / Tbase(2)) * (highest_full[p] + lowest_empty[p]);
        } else if(highest_full[p] > -std::numeric_limits<Tbase>::max()) {
          mu[p] = highest_full[p];
        } else {
          mu[p] = lowest_empty[p];
        }
      }

      std::vector<OccupationBound> held(ctx.n_occ, OccupationBound::free);
      for(size_t k = 0; k < ctx.n_occ; k++) {
        const size_t b = ctx.occupation_block[k];
        const size_t p = particle_type_of_block_(b);
        const Tbase n_k = ctx.n_ref[b]((Index) (k - ctx.occupation_offset[b]));
        const Tbase reduced = ctx.g_occ((Index) k) - mu[p];
        if(n_k <= tol && reduced >= 0)
          held[k] = OccupationBound::lower;
        else if(n_k >= maximum_occupation_((Index) b) - tol && reduced <= 0)
          held[k] = OccupationBound::upper;
      }
      return held;
    }

    bool arh_joint_direction_at_shift_(const RotationStepContext & ctx,
                                       Tbase sigma, Tbase sigma_occupation,
                                       const ARHModel & model,
                                       Vector<Tbase> & d_rot,
                                       Vector<Tbase> & d_occ) const {
      const Index n_ext = (Index) (ctx.n_par + ctx.n_occ);
      const Tbase alpha = model.occupation_scale;
      if(ctx.n_occ == 0 || !(alpha > 0)) return false;

      // Extended gradient, the occupation half expressed in the
      // model's coordinates.
      Vector<Tbase> g_ext(n_ext);
      g_ext.head((Index) ctx.n_par) = ctx.g;
      g_ext.tail((Index) ctx.n_occ) = ctx.g_occ / alpha;

      // Extended level-shifted diagonal. After the metric has
      // equalised the two blocks' average curvature, the occupation
      // coordinates carry the rotation block's -- which is what makes
      // one level shift mean the same thing on both halves. Where the
      // history reported no curvature the level shift stands alone,
      // which is the occupation analogue of a steepest-descent step.
      Vector<Tbase> Dinv(n_ext);
      Dinv.head((Index) ctx.n_par) = rotation_diagonal_inverse_(ctx, sigma);
      Dinv.tail((Index) ctx.n_occ)
        .setConstant(Tbase(1)
                     / (sigma_occupation
                        + std::max(Tbase(0), model.rotation_curvature)));

      const Index n_types =
        (Index) number_of_blocks_per_particle_type_.size();

      // Active set. A fixed coordinate does not merely stop moving: it
      // is placed *on* the bound it is being driven to and held there,
      // ``fixed_step`` recording the displacement that takes it the
      // rest of the way. Holding it at its current value instead is
      // what makes the step unusable on an optimal-damping iterate,
      // whose mixing leaves a core orbital at 0.998 of its capacity
      // with an orbital energy twenty hartrees below the chemical
      // potential: as a free coordinate it asks for twenty electrons
      // it has room for a thousandth of, and the bound it runs into
      // cuts the step length -- and with it the rotations, which
      // travel along the same t -- by four orders of magnitude.
      // Snapped to its bound it costs one thousandth of an electron
      // and leaves the conditioning to the Fermi-level cluster, which
      // is the only place a fractional occupation belongs.
      std::vector<bool> fixed(ctx.n_occ, false);
      Vector<Tbase> fixed_step = Vector<Tbase>::Zero((Index) ctx.n_occ);
      auto fix_at_bound = [&](size_t k, bool upper) {
        const size_t b = ctx.occupation_block[k];
        const Index i = (Index) (k - ctx.occupation_offset[b]);
        fixed[k] = true;
        fixed_step((Index) k) = upper
          ? maximum_occupation_((Index) b) - ctx.n_ref[b](i)
          : -ctx.n_ref[b](i);
        Dinv((Index) ctx.n_par + (Index) k) = 0;
      };
      const std::vector<OccupationBound> initial =
        initial_occupation_active_set_(ctx);
      for(size_t k = 0; k < ctx.n_occ; k++)
        if(initial[k] != OccupationBound::free)
          fix_at_bound(k, initial[k] == OccupationBound::upper);

      for(size_t pass = 0; pass <= ctx.n_occ; pass++) {
        // Constraint indicators over the coordinates still free, and
        // the particle number the fixed ones have already spent.
        Matrix<Tbase> A = Matrix<Tbase>::Zero(n_ext, n_types);
        Vector<Tbase> spent = Vector<Tbase>::Zero(n_types);
        for(size_t k = 0; k < ctx.n_occ; k++) {
          const Index q =
            (Index) particle_type_of_block_(ctx.occupation_block[k]);
          if(fixed[k])
            spent(q) += fixed_step((Index) k);
          else
            A((Index) ctx.n_par + (Index) k, q) = 1;
        }

        Vector<Tbase> d;
        if(!solve_arh_model_(model, Dinv, g_ext, d)) return false;
        d = -d;

        // Impose the particle-number constraints on the free
        // coordinates. A type whose coordinates are all fixed
        // contributes no constraint, there being nothing left of it to
        // conserve -- and if what the fixed ones spent does not then
        // balance, the model has nothing feasible to offer.
        //
        // What the fixed ones spent is then applied as it stands, with
        // no free coordinate left to absorb it, so the balance has to
        // hold to roundoff rather than merely to the threshold at
        // which two occupations count as equal: anything coarser is a
        // particle-number leak of that size.
        std::vector<Index> live;
        Matrix<Tbase> Z(n_ext, n_types);
        for(Index q = 0; q < n_types; q++) {
          if(!(A.col(q).squaredNorm() > 0)) {
            const Tbase balance_tol =
              Tbase(100) * std::numeric_limits<Tbase>::epsilon()
              * std::max(Tbase(1), number_of_particles_(q));
            if(std::abs(spent(q)) > balance_tol) return false;
            continue;
          }
          Vector<Tbase> z;
          if(!solve_arh_model_(model, Dinv, A.col(q), z)) return false;
          Z.col(q) = z;
          live.push_back(q);
        }
        if(!live.empty()) {
          const Index nlive = (Index) live.size();
          Matrix<Tbase> M(nlive, nlive);
          Vector<Tbase> r(nlive);
          for(Index i = 0; i < nlive; i++) {
            // The free coordinates have to absorb what the fixed ones
            // spent, so the constraint is inhomogeneous.
            r(i) = A.col(live[i]).dot(d) + spent(live[i]) * alpha;
            for(Index j = 0; j < nlive; j++)
              M(i, j) = A.col(live[i]).dot(Z.col(live[j]));
          }
          const Vector<Tbase> lambda = M.partialPivLu().solve(r);
          if(!lambda.allFinite()) return false;
          for(Index i = 0; i < nlive; i++)
            d -= lambda(i) * Z.col(live[i]);
        }
        if(!d.allFinite()) return false;

        // Back to electrons, the fixed coordinates taking the step
        // that puts them on their bound.
        d_rot = d.head((Index) ctx.n_par);
        d_occ = d.tail((Index) ctx.n_occ) / alpha;
        for(size_t k = 0; k < ctx.n_occ; k++)
          if(fixed[k]) d_occ((Index) k) = fixed_step((Index) k);

        bool added = false;
        for(size_t k = 0; k < ctx.n_occ; k++) {
          if(fixed[k]) continue;
          const size_t b = ctx.occupation_block[k];
          const Index i = (Index) (k - ctx.occupation_offset[b]);
          const Tbase reached = ctx.n_ref[b](i) + d_occ((Index) k);
          if(reached < 0) { fix_at_bound(k, false); added = true; }
          else if(reached > maximum_occupation_((Index) b)) {
            fix_at_bound(k, true);
            added = true;
          }
        }
        if(!added) {
          if(verbosity_ >= 15) {
            log_(15, "ARH joint: free occupation coordinates at"
                     " occupation shift %e:\n", (double) sigma_occupation);
            for(size_t k = 0; k < ctx.n_occ; k++) {
              const size_t b = ctx.occupation_block[k];
              const Index i = (Index) (k - ctx.occupation_offset[b]);
              if(fixed[k] && !(std::abs(d_occ((Index) k)) > 0)) continue;
              log_(15, "  block %zu orbital %i%s: n %e eps %e step %e\n",
                   b, (int) i, fixed[k] ? " (on its bound)" : "",
                   (double) ctx.n_ref[b](i),
                   (double) ctx.g_occ((Index) k),
                   (double) d_occ((Index) k));
            }
          }
          return true;
        }
      }
      return false;
    }

    bool arh_joint_direction_(const RotationStepContext & ctx, Tbase sigma,
                              const ARHModel & model,
                              Vector<Tbase> & d_rot,
                              Vector<Tbase> & d_occ) const {
      const Tbase radius = arh_occupation_trust_radius_;
      // The radius divides the predicted shift, so a non-positive one
      // has no step that satisfies it.
      if(radius <= 0) {
        log_(5, "ARH: occupation trust radius %e is not positive; holding"
                " the occupations.\n", (double) radius);
        return false;
      }
      const Tbase omega = std::max(Tbase(0), model.rotation_curvature);
      const int max_trims = 12;
      Tbase sigma_occupation = sigma;
      for(int trim = 0; trim < max_trims; trim++) {
        if(!arh_joint_direction_at_shift_(ctx, sigma, sigma_occupation, model,
                                          d_rot, d_occ))
          return false;
        const Tbase longest = d_occ.cwiseAbs().maxCoeff();
        if(!(longest > radius)) {
          if(trim > 0)
            log_(5, "ARH: occupation level shift %e brings the step to %e"
                    " electrons, inside the %e trust radius.\n",
                 (double) sigma_occupation, (double) longest,
                 (double) radius);
          return true;
        }
        const Tbase predicted =
          (sigma_occupation + omega) * (longest / radius) - omega;
        sigma_occupation = std::max(predicted, 2 * sigma_occupation);
        if(!std::isfinite((double) sigma_occupation)) return false;
      }
      log_(5, "ARH: occupation step still above the %e trust radius after"
              " %i level-shift raises; holding the occupations.\n",
           (double) radius, max_trims);
      return false;
    }

    void apply_arh_correction_(Vector<Tbase> & d,
                               const RotationStepContext & ctx, Tbase sigma,
                               const ARHModel & model) const {
      const Vector<Tbase> d_arh = arh_direction_(ctx, sigma, model);
      const Tbase norm_arh = d_arh.norm();
      if(!(norm_arh > 0) || !d_arh.allFinite()) return;
      const Tbase rate_arh = -d_arh.dot(ctx.g) / norm_arh;
      const Tbase rate_sd = -d.dot(ctx.g) / d.norm();
      if(rate_arh >= lbfgs_minimum_relative_descent_ * rate_sd) {
        log_(5, "ARH: applying augmented Roothaan-Hall direction"
                " (subspace dimension %i).\n", (int) model.Q.cols());
        d = d_arh;
      } else if(verbosity_ >= 5) {
        log_(5, "ARH: direction descends at %e per unit length against"
                " preconditioned SD's %e, keeping SD.\n",
             (double) (rate_arh), (double) (rate_sd));
      }
    }

    void apply_joint_occupation_correction_(Vector<Tbase> & d,
                                            Vector<Tbase> & d_occ,
                                            const RotationStepContext & ctx,
                                            Tbase sigma,
                                            const ARHModel & model) const {
      Vector<Tbase> d_joint, occ;
      if(!arh_joint_direction_(ctx, sigma, model, d_joint, occ)) {
        log_(5, "ARH: no joint rotation-occupation direction at sigma = %e;"
                " holding the occupations.\n", (double) sigma);
        return;
      }
      // An occupation move the solver would not call a move is not
      // worth a Fock build. Every coordinate on the bound it belongs
      // on is the KKT inequalities all holding, and what is left is
      // the round-off between an occupation and its capacity -- 1e-15
      // electrons, measured on open-shell oxygen, which cost a Fock
      // build apiece for nothing. Below the threshold at which the
      // solver treats two occupations as equal there is nothing to
      // gain, and the joint solve has in any case already reduced to
      // the rotation-only one, a zero diagonal entry removing those
      // coordinates rather than merely damping them.
      const Tbase longest = occ.cwiseAbs().maxCoeff();
      if(!(longest > occupation_change_threshold_)) {
        log_(10, "ARH: largest occupation move %e is below the %e at which"
                 " occupations count as equal; holding them.\n",
             (double) longest, (double) occupation_change_threshold_.get());
        return;
      }
      const Tbase alpha = model.occupation_scale;
      const Tbase length =
        std::sqrt(d_joint.squaredNorm() + alpha * alpha * occ.squaredNorm());
      const Tbase norm_d = d.norm();
      if(!(length > 0)) return;
      const Tbase rate_joint =
        -joint_slope_(ctx, d_joint, ctx.g, occ, ctx.g_occ) / length;
      // A vanishing rotation direction is the case the joint step
      // exists for: at a Fock-diagonal iterate the commutator is zero
      // and only occupation transfers move the energy. There is then
      // no rotation rate to measure the joint one against, so the
      // comparison below reduces to asking that the joint direction
      // descend at all.
      const Tbase rate_rotation =
        norm_d > 0 ? -d.dot(ctx.g) / norm_d : Tbase(0);
      log_(15, "ARH joint: slope %e on the rotations, %e on the"
               " occupations, joint length %e.\n",
           (double) d_joint.dot(ctx.g), (double) occ.dot(ctx.g_occ),
           (double) length);
      if(rate_joint <= 0
         || !(rate_joint >= lbfgs_minimum_relative_descent_ * rate_rotation)) {
        log_(5, "ARH: joint direction descends at %e per unit length against"
                " the rotation-only %e, holding the occupations.\n",
             (double) rate_joint, (double) rate_rotation);
        return;
      }
      log_(5, "ARH: joint step carries %e electrons, the largest single"
              " occupation moving by %e.\n",
           (double) occ.template lpNorm<1>(),
           (double) occ.cwiseAbs().maxCoeff());
      d = d_joint;
      d_occ = occ;
    }

    bool arh_step() {
      RotationStepContext ctx;
      if(!build_rotation_step_context_(ctx)) return false;

      ARHModel model;
      const bool have_model = arh_model_(ctx, model);
      if(!have_model)
        log_(5, "ARH: no usable curvature in the history, taking a"
                " preconditioned steepest-descent step.\n");
      // The occupations move with the rotations only where there is a
      // model to move them by: without one there is no curvature at
      // all on a coordinate that carries no first-order information
      // either, and the step would be arbitrary.
      //
      // Pinned per-block counts are held out as well. The joint
      // direction conserves particles per particle type, which is a
      // coarser constraint than one count per block, so it is free to
      // pay for a block it fills by emptying another of the same type.
      const bool joint = have_model && arh_joint_occupations_ != 0
        && !frozen_occupations_ && !block_counts_fixed_() && ctx.n_occ > 0;
      const ARHModel rotation_only =
        have_model ? model.rotation_block() : ARHModel();

      Vector<Tbase> d_accepted;
      Tbase t_accepted = 0;
      return sigma_line_search_(
          ctx,
          [&](Tbase sigma, Vector<Tbase> & d_occ) {
            Vector<Tbase> d = preconditioned_sd_direction_(ctx, sigma);
            if(have_model)
              apply_arh_correction_(d, ctx, sigma, rotation_only);
            if(joint)
              apply_joint_occupation_correction_(d, d_occ, ctx, sigma, model);
            return d;
          },
          d_accepted,
          t_accepted,
          "ARH");
    }

    Tbase perturbative_relaxation_energy_() const {
      RotationStepContext ctx;
      if(!const_cast<SCFSolver *>(this)->build_rotation_step_context_(ctx))
        return Tbase(0);
      if(ctx.n_par == 0) return Tbase(0);

      ARHModel model;
      Vector<Tbase> step;
      const bool have_model = arh_model_(ctx, model);
      if(!have_model
         || !solve_arh_model_(model.rotation_block(),
                              rotation_diagonal_inverse_(ctx,
                                                         initial_level_shift_),
                              ctx.g, step)) {
        // Diagonal fallback: the Roothaan-Hall denominators alone.
        step.resize(ctx.n_par);
        for(size_t k = 0; k < ctx.n_par; k++)
          step(k) = ctx.g(k)
                    / (initial_level_shift_ + std::max(Tbase(0), ctx.h(k)));
      }

      // Decline to estimate where the model does not reach.
      //
      // This is second order in the rotation, so it is only worth
      // anything while the step it predicts is small enough for a
      // quadratic to describe the surface. The callers do not all
      // respect that: the polytope search asks for an estimate at
      // skeleton *vertices*, which can sit a hartree above the relaxed
      // point, and the orbitals there are as far from stationary as
      // they get in the whole calculation. What comes back is not a
      // poor estimate but a meaningless one, and it is then differenced
      // to build a curvature.
      //
      // Gating on the predicted step rather than on the gradient is
      // the direct condition -- a large gradient against a
      // correspondingly large curvature still gives a short, honest
      // step -- and returning zero leaves the caller with the
      // uncorrected energy, which is a quantity it can trust. The
      // same substitution, made for the occupation curvature, is what
      // stopped that one coming out with the wrong sign.
      const Tbase longest = step.cwiseAbs().maxCoeff();
      if(!(longest <= perturbative_relaxation_max_step_)) {
        log_(10, "Perturbative relaxation: predicted step %e exceeds %e;"
                 " declining to estimate.\n", (double) longest,
             (double) perturbative_relaxation_max_step_.get());
        return Tbase(0);
      }

      const Tbase lowering = Tbase(-0.5) * ctx.g.dot(step);
      if(!std::isfinite((double) lowering) || lowering > 0) return Tbase(0);
      return lowering;
    }

    bool orbital_rotation_step_(const AllowedMethods & allowed) {
      if(allowed.arh) return arh_step();
      return allowed.lbfgs ? lbfgs_step() : scaled_steepest_descent_step();
    }

    static const char * orbital_rotation_name_(const AllowedMethods & allowed) {
      if(allowed.arh) return "ARH";
      return allowed.lbfgs ? "L-BFGS" : "Scaled steepest descent";
    }

    static const char * orbital_rotation_token_(const AllowedMethods & allowed) {
      if(allowed.arh) return "ARH";
      return allowed.lbfgs ? "LBFGS" : "CG";
    }

    std::vector<FockBuilderReturn<Torb, Tbase>>
    evaluate_batch_(const std::vector<DensityMatrix<Torb, Tbase>> & densities) {
      if(batched_fock_builder_) {
        auto results = batched_fock_builder_(densities);
        if(results.size() != densities.size()) {
          std::ostringstream oss;
          oss << "Batched Fock builder returned " << results.size()
              << " entries for " << densities.size() << " densities.\n";
          throw std::logic_error(oss.str());
        }
        number_of_fock_evaluations_ += (int) densities.size();
        return results;
      }
      std::vector<FockBuilderReturn<Torb, Tbase>> results;
      results.reserve(densities.size());
      for(const auto & dm: densities) {
        results.push_back(fock_builder_(dm));
        number_of_fock_evaluations_++;
      }
      return results;
    }

    std::vector<IndexVector> occupied_orbitals(const OrbitalOccupations<Tbase> & occupations) {
      std::vector<IndexVector> occ_idx(occupations.size());
      for(size_t l=0;l<occupations.size();l++) {
        occ_idx[l]=find_indices_where(occupations[l], [this](Tbase v){ return v >= occupied_threshold_; });
      }
      return occ_idx;
    }

    std::vector<IndexVector> unoccupied_orbitals(const OrbitalOccupations<Tbase> & occupations) {
      std::vector<IndexVector> virt_idx(occupations.size());
      for(size_t l=0;l<occupations.size();l++) {
        virt_idx[l]=find_indices_where(occupations[l], [this](Tbase v){ return v < occupied_threshold_; });
      }
      return virt_idx;
    }

    void pseudo_canonicalise_impl_(const Orbitals<Torb> & C_ref,
                                   const FockMatrix<Torb> & F_ref,
                                   const OrbitalOccupations<Tbase> & n_ref,
                                   Orbitals<Torb> & C_pseudo,
                                   OrbitalEnergies<Tbase> & eps_out,
                                   FockMatrix<Torb> & F_pseudo_out,
                                   bool need_vectors,
                                   bool need_F_pseudo) const {
      const size_t nblocks = C_ref.size();
      const bool build_vecs = need_vectors || need_F_pseudo;
      if(build_vecs)
        C_pseudo.assign(nblocks, Matrix<Torb>());
      eps_out.assign(nblocks, Vector<Tbase>());
      if(need_F_pseudo)
        F_pseudo_out.assign(nblocks, Matrix<Torb>());

      const Index nblocks_idx = static_cast<Index>(nblocks);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks_idx > 1)
#endif
      for(Index bi = 0; bi < nblocks_idx; bi++) {
        const size_t b = static_cast<size_t>(bi);
        if(empty_block(b) || C_ref[b].cols() == 0) {
          if(build_vecs)
            C_pseudo[b] = C_ref[b];
          eps_out[b].resize(0);
          if(need_F_pseudo)
            F_pseudo_out[b].resize(0, 0);
          continue;
        }
        const Index nrows = C_ref[b].rows();
        const Index n_b = C_ref[b].cols();
        Matrix<Torb> F_MO = C_ref[b].adjoint() * F_ref[b] * C_ref[b];
        // Enforce exact Hermiticity once for both sub-block eigensolves and
        // off-diagonal transforms; the unsymmetric residual is O(eps).
        F_MO = (Tbase(1)/Tbase(2)) * (F_MO + F_MO.adjoint().eval());
        eps_out[b] = Vector<Tbase>::Zero(n_b);
        if(build_vecs)
          C_pseudo[b].resize(nrows, n_b);
        Matrix<Torb> F_p;
        if(need_F_pseudo)
          F_p = F_MO;

        std::vector<uint8_t> used(static_cast<size_t>(n_b), 0);
        for(Index i = 0; i < n_b; i++) {
          if(used[static_cast<size_t>(i)]) continue;
          std::vector<Index> grp;
          grp.push_back(i);
          used[static_cast<size_t>(i)] = 1;
          for(Index j = i + 1; j < n_b; j++) {
            if(!used[static_cast<size_t>(j)] &&
               std::abs(n_ref[b](i) - n_ref[b](j)) < occupation_change_threshold_) {
              grp.push_back(j);
              used[static_cast<size_t>(j)] = 1;
            }
          }
          const Index m = static_cast<Index>(grp.size());
          if(m == 1) {
            eps_out[b](i) = std::real(F_MO(i, i));
            if(build_vecs)
              C_pseudo[b].col(i) = C_ref[b].col(i);
            continue;
          }

          bool contiguous = true;
          for(Index k = 1; k < m; k++) {
            if(grp[static_cast<size_t>(k)] != grp[0] + k) {
              contiguous = false;
              break;
            }
          }

          Matrix<Torb> F_sub(m, m);
          if(contiguous) {
            F_sub = F_MO.block(grp[0], grp[0], m, m);
          } else {
            for(Index c = 0; c < m; c++)
              for(Index r = 0; r < m; r++)
                F_sub(r, c) = F_MO(grp[static_cast<size_t>(r)],
                                   grp[static_cast<size_t>(c)]);
          }

          Vector<Tbase> eps_sub;
          Matrix<Torb> U_sub;
          sym_eig(F_sub, eps_sub, U_sub, build_vecs);

          for(Index k = 0; k < m; k++)
            eps_out[b](grp[static_cast<size_t>(k)]) = eps_sub(k);

          if(build_vecs) {
            if(contiguous) {
              C_pseudo[b].middleCols(grp[0], m).noalias() =
                  C_ref[b].middleCols(grp[0], m) * U_sub;
            } else {
              Matrix<Torb> C_grp(nrows, m);
              for(Index k = 0; k < m; k++)
                C_grp.col(k) = C_ref[b].col(grp[static_cast<size_t>(k)]);
              Matrix<Torb> C_rot = C_grp * U_sub;
              for(Index k = 0; k < m; k++)
                C_pseudo[b].col(grp[static_cast<size_t>(k)]) = C_rot.col(k);
            }

            if(need_F_pseudo) {
              // Transform the off-diagonal blocks touching this group:
              //   F_p(grp, other) <- U_sub^dag * F_p(grp, other)
              //   F_p(other, grp) <- (F_p(grp, other))^dag
              // and set the diagonal block to diag(eps_sub). Doing this per
              // group costs O(sum_g m_g^2 (N - m_g)) = O(N^2 k) instead of
              // 2 N^3 for C_pseudo^dag F_ref C_pseudo.
              std::vector<uint8_t> in_grp(static_cast<size_t>(n_b), 0);
              for(Index k = 0; k < m; k++)
                in_grp[static_cast<size_t>(grp[static_cast<size_t>(k)])] = 1;
              std::vector<Index> other;
              other.reserve(static_cast<size_t>(n_b - m));
              for(Index idx_o = 0; idx_o < n_b; idx_o++)
                if(!in_grp[static_cast<size_t>(idx_o)])
                  other.push_back(idx_o);
              const Index n_other = static_cast<Index>(other.size());
              if(n_other > 0) {
                Matrix<Torb> F_go(m, n_other);
                for(Index c = 0; c < n_other; c++) {
                  const Index oc = other[static_cast<size_t>(c)];
                  for(Index r = 0; r < m; r++)
                    F_go(r, c) = F_p(grp[static_cast<size_t>(r)], oc);
                }
                Matrix<Torb> T_go = U_sub.adjoint() * F_go;
                for(Index c = 0; c < n_other; c++) {
                  const Index oc = other[static_cast<size_t>(c)];
                  for(Index r = 0; r < m; r++) {
                    const Index gr = grp[static_cast<size_t>(r)];
                    const Torb val = T_go(r, c);
                    F_p(gr, oc) = val;
                    if constexpr (Eigen::NumTraits<Torb>::IsComplex)
                      F_p(oc, gr) = std::conj(val);
                    else
                      F_p(oc, gr) = val;
                  }
                }
              }
              for(Index c = 0; c < m; c++) {
                const Index gc = grp[static_cast<size_t>(c)];
                for(Index r = 0; r < m; r++)
                  F_p(grp[static_cast<size_t>(r)], gc) =
                      (r == c) ? Torb(eps_sub(r)) : Torb(Tbase(0));
              }
            }
          }
        }
        if(need_F_pseudo)
          F_pseudo_out[b] = std::move(F_p);
      }
    }

    void pseudo_canonicalise_(const Orbitals<Torb> & C_ref,
                              const FockMatrix<Torb> & F_ref,
                              const OrbitalOccupations<Tbase> & n_ref,
                              Orbitals<Torb> & C_pseudo,
                              OrbitalEnergies<Tbase> & eps_out) const {
      FockMatrix<Torb> F_unused;
      pseudo_canonicalise_impl_(C_ref, F_ref, n_ref, C_pseudo, eps_out,
                                F_unused, /*need_vectors=*/true,
                                /*need_F_pseudo=*/false);
    }

    void ensure_pseudo_canon_cache_(bool need_vecs, bool need_F) const {
      const size_t idx = get_index(0);
      const Tbase tol = occupation_change_threshold_;
      const bool hit = pseudo_canon_cache_.valid
                       && pseudo_canon_cache_.history_index == idx
                       && pseudo_canon_cache_.occ_tol == tol
                       && (!need_vecs || pseudo_canon_cache_.has_vectors)
                       && (!need_F || pseudo_canon_cache_.has_F_pseudo);
      if(hit) return;

      const auto C = get_orbitals();
      const auto F = get_fock_matrix();
      const auto n = get_orbital_occupations();
      Orbitals<Torb> C_tmp;
      OrbitalEnergies<Tbase> eps_tmp;
      FockMatrix<Torb> F_tmp;
      pseudo_canonicalise_impl_(C, F, n, C_tmp, eps_tmp, F_tmp,
                                need_vecs, need_vecs);
      pseudo_canon_cache_.valid = true;
      pseudo_canon_cache_.history_index = idx;
      pseudo_canon_cache_.occ_tol = tol;
      pseudo_canon_cache_.has_vectors = need_vecs;
      pseudo_canon_cache_.has_F_pseudo = need_vecs;
      pseudo_canon_cache_.eps = std::move(eps_tmp);
      if(need_vecs) {
        pseudo_canon_cache_.C_pseudo = std::move(C_tmp);
        pseudo_canon_cache_.F_pseudo = std::move(F_tmp);
      } else {
        pseudo_canon_cache_.C_pseudo.clear();
        pseudo_canon_cache_.F_pseudo.clear();
      }
    }

    void pseudo_canonicalise_current_(OrbitalEnergies<Tbase> & eps_out) const {
      ensure_pseudo_canon_cache_(/*need_vecs=*/false, /*need_F=*/false);
      eps_out = pseudo_canon_cache_.eps;
    }

    void pseudo_canonicalise_current_(Orbitals<Torb> & C_pseudo_out,
                                      OrbitalEnergies<Tbase> & eps_out) const {
      ensure_pseudo_canon_cache_(/*need_vecs=*/true, /*need_F=*/false);
      eps_out = pseudo_canon_cache_.eps;
      C_pseudo_out = pseudo_canon_cache_.C_pseudo;
    }

    void pseudo_canonicalise_current_(Orbitals<Torb> & C_pseudo_out,
                                      OrbitalEnergies<Tbase> & eps_out,
                                      FockMatrix<Torb> & F_pseudo_out) const {
      ensure_pseudo_canon_cache_(/*need_vecs=*/true, /*need_F=*/true);
      eps_out = pseudo_canon_cache_.eps;
      C_pseudo_out = pseudo_canon_cache_.C_pseudo;
      F_pseudo_out = pseudo_canon_cache_.F_pseudo;
    }

    size_t compute_active_rotation_count() const {
      const auto C  = get_orbitals();
      const auto n  = get_orbital_occupations();
      OrbitalEnergies<Tbase> eps;
      pseudo_canonicalise_current_(eps);

      // Aufbau-fill these energies and take the upper window edge per block.
      auto aufbau = update_occupations(eps);
      const Tbase inf = std::numeric_limits<Tbase>::infinity();
      Vector<Tbase> window_edge(C.size());
      window_edge.setConstant(-inf);
      for(size_t b = 0; b < C.size(); b++) {
        if(eps[b].size() == 0) continue;
        Tbase max_occ_eps = -inf;
        for(Index i = 0; i < eps[b].size(); i++)
          if(aufbau[b](i) > occupation_change_threshold_ && eps[b](i) > max_occ_eps)
            max_occ_eps = eps[b](i);
        if(std::isfinite(max_occ_eps))
          window_edge(b) = max_occ_eps + optimal_damping_degeneracy_threshold_;
      }

      size_t total = 0;
      for(size_t b = 0; b < C.size(); b++) {
        if(empty_block(b) || C[b].cols() == 0) continue;
        Index n_b = C[b].cols();
        Tbase edge = window_edge(b);

        // Sort orbital indices by energy (ascending).
        std::vector<size_t> order(n_b);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t bb) { return eps[b](a) < eps[b](bb); });

        // Walk sorted orbitals and identify ODA-style clusters.
        size_t start = 0;
        while(start < (size_t)n_b) {
          const Tbase eps_start = eps[b](order[start]);
          const size_t end = degenerate_cluster_end_(
              start, (size_t)n_b,
              [&](size_t k) { return eps[b](order[k]); });

          // Skip clusters whose lowest energy is above the window
          // edge, and singletons, which carry no rotation pair.
          if(eps_start <= edge && end - start >= 2) {
            Tbase min_n = n[b](order[start]);
            Tbase max_n = min_n;
            for(size_t k = start + 1; k < end; k++) {
              Tbase nk = n[b](order[k]);
              if(nk < min_n) min_n = nk;
              if(nk > max_n) max_n = nk;
            }
            if(max_n - min_n >= occupation_change_threshold_)
              total++;
          }
          start = end;
        }
      }
      return total;
    }

    bool has_integer_occupations() const {
      const auto occupations = get_orbital_occupations();
      for(const auto & occ_block : occupations) {
        for(Index i = 0; i < occ_block.size(); i++) {
          Tbase n = occ_block(i);
          Tbase rounded = std::round(n);
          if(std::abs(n - rounded) >= occupation_change_threshold_)
            return false;
        }
      }
      return true;
    }

  public:
    SCFSolver() = default;

  public:
    SCFSolver(const IndexVector & number_of_blocks_per_particle_type, const Vector<Tbase> & maximum_occupation, const Vector<Tbase> & number_of_particles, const FockBuilder<Torb, Tbase> & fock_builder, const std::vector<std::string> & block_descriptions) : number_of_blocks_per_particle_type_(number_of_blocks_per_particle_type), maximum_occupation_(maximum_occupation), number_of_particles_(number_of_particles), fock_builder_(fock_builder), block_descriptions_(block_descriptions) {
      // Run sanity checks
      number_of_blocks_ = number_of_blocks_per_particle_type_.sum();
      if((size_t)maximum_occupation_.size() != number_of_blocks_) {
        std::ostringstream oss;
        oss << "Vector of maximum occupation is not of expected length! Got " << maximum_occupation_.size() << " elements, expected " << number_of_blocks_ << "!\n";
        throw std::logic_error(oss.str());
      }
      if(number_of_particles_.size() != number_of_blocks_per_particle_type_.size()) {
        std::ostringstream oss;
        oss << "Vector of number of particles is not of expected length! Got " << number_of_particles_.size() << " elements, expected " << number_of_blocks_per_particle_type_.transpose() << "!\n";
        throw std::logic_error(oss.str());
      }
      if(block_descriptions_.size() != number_of_blocks_) {
        std::ostringstream oss;
        oss << "Vector of block descriptions is not of expected length! Got " << block_descriptions_.size() << " elements, expected " << number_of_blocks_ << "!\n";
        throw std::logic_error(oss.str());
      }
    }

    void initialize_with_fock(const FockMatrix<Torb> & fock_guess) {
      if(fock_guess.size() != number_of_blocks_)
        throw std::logic_error("Fed in Fock matrix does not have the required number of blocks!\n");

      // Compute orbitals
      auto diagonalized_fock = compute_orbitals(fock_guess);
      const auto & orbitals = diagonalized_fock.first;
      const auto & orbital_energies = diagonalized_fock.second;

      // Compute the occupations
      orbital_occupations_ = update_occupations(orbital_energies);
      // This routine handles the rest
      initialize_with_orbitals(orbitals, orbital_occupations_);
    }

    void initialize_with_orbitals(const Orbitals<Torb> & orbitals, const OrbitalOccupations<Tbase> & orbital_occupations) {
      if(orbitals.size() != orbital_occupations.size())
        throw std::logic_error("Fed in orbitals and orbital occupations are not consistent!\n");
      if(orbitals.size() != number_of_blocks_)
        throw std::logic_error("Fed in orbitals and orbital occupations do not have the required number of blocks!\n");

      // Refuse a basis that cannot hold the particles it is being asked
      // to hold. Every occupation rule in the solver fills orbitals in
      // energy order until the particles run out, so with too few
      // orbitals the fill runs off the end of the list. Detecting that
      // here rather than there is the difference between naming the
      // problem and failing deep inside an occupation walk with no
      // indication of why -- and silently filling what orbitals there
      // are would be worse still, since the answer would then be a
      // system with the wrong number of particles in it.
      for(Index iparticle = 0;
          iparticle < number_of_blocks_per_particle_type_.size(); iparticle++) {
        const size_t offset = particle_block_offset(iparticle);
        Tbase capacity = 0;
        for(size_t iblock = offset;
            iblock < offset + (size_t) number_of_blocks_per_particle_type_(iparticle);
            iblock++)
          capacity += Tbase(orbitals[iblock].cols()) * maximum_occupation_(iblock);
        if(capacity < number_of_particles_(iparticle)) {
          std::ostringstream oss;
          oss << "Particle type " << iparticle << " has " << (double) capacity
              << " orbital capacity but is asked to hold "
              << (double) number_of_particles_(iparticle) << " particles!\n";
          throw std::logic_error(oss.str());
        }
      }

      orbital_history_.clear();
      clear_diis_caches_();

      // Reset the per-run state. last_oda_via_collapsed_ matters:
      // left set from an earlier run it would make the convergence-
      // time full-polytope check fire on a run that never took a
      // collapsed ODA step at all.
      // A caller that is only relocating the iterate -- moving to trial
      // occupations and back, say -- is not starting a new calculation,
      // and the builds it spends are real work that a benchmark has to
      // see. Zeroing the counter under it makes every later iteration
      // line report only the builds since the last relocation, which
      // understated the cost of the occupation refinement by more than
      // an order of magnitude before this was noticed.
      if(!relocating_iterate_)
        number_of_fock_evaluations_ = 0;
      last_oda_via_collapsed_ = false;
      last_polytope_dimension_ = 0;
      add_entry(std::make_pair(orbitals, orbital_occupations));

      // Check that dimensions are consistent
      bool consistent=true;
      for(size_t iblock=0;iblock<number_of_blocks_;iblock++) {
        if(empty_block(iblock))
          continue;
        if(get_orbital_block(0,iblock).cols() != get_fock_matrix_block(0,iblock).cols()) {
          // Unconditional -- this always indicated a consistency
          // problem the caller needed to see.
          log_(0, "get_orbital_block(0,iblock).cols()=%i != get_fock_matrix_block(0,iblock).cols())=%i\n",(int) get_orbital_block(0,iblock).cols(),(int) get_fock_matrix_block(0,iblock).cols());
          consistent=false;
        }
        if(get_orbital_occupation_block(0,iblock).size() != get_fock_matrix_block(0,iblock).cols()) {
          log_(10, "get_orbital_occupation_block(0,iblock).size()=%i != get_fock_matrix_block(0,iblock).cols()=%i\n",(int) get_orbital_occupation_block(0,iblock).size(),(int) get_fock_matrix_block(0,iblock).cols());
          consistent=false;
        }
      }
      // If they are not consistent (e.g. when a read-in guess has been used)
      if(not consistent) {
        log_(5, "Fed-in orbitals are not consistent with Fock matrix, recomputing orbitals\n");

        // Diagonalize the Fock matrix we just computed
        auto new_orbitals = compute_orbitals(get_fock_matrix());
        // Determine new occupations
        auto new_occupations = update_occupations(new_orbitals.second);

        // Clear out the old history
        orbital_history_.clear();
      clear_diis_caches_();
        // and add the new entry
        add_entry(std::make_pair(new_orbitals.first, new_occupations));
      }
    }

    void fixed_number_of_particles_per_block(const Vector<Tbase> & number_of_particles_per_block) {
      fixed_number_of_particles_per_block_ = number_of_particles_per_block;
    }

    // === Settings façade ==================================================
    //
    // Type-tagged set / get / options catalog. Every knob the solver
    // exposes is enumerated in options(); every writable knob is
    // reachable via set(key, value); every knob and read-only
    // diagnostic is reachable via get_real / get_int / get_string
    // according to its declared type. Unknown or wrong-type keys
    // throw std::invalid_argument.

    struct OptionInfo {
      const char * key;
      const char * type;      
      bool         writable;  
      const char * doc;       
    };

  private:
    template<typename T>
    Setting<T> * find_setting_(const std::string & key, const char * what) {
      for(SettingBase * s : all_settings_()) {
        if(key != s->key()) continue;
        Setting<T> * typed = dynamic_cast<Setting<T> *>(s);
        if(!typed)
          throw std::invalid_argument(std::string("SCFSolver::") + what
              + ": '" + key + "' is a " + s->type() + " setting");
        return typed;
      }
      throw std::invalid_argument(std::string("SCFSolver::") + what
          + ": unknown setting '" + key + "'");
    }

    template<typename T>
    const Setting<T> * find_setting_(const std::string & key,
                                     const char * what) const {
      return const_cast<SCFSolver *>(this)->template find_setting_<T>(key, what);
    }

    template<typename T>
    void assign_setting_(const std::string & key, const T & v,
                         const char * what) {
      Setting<T> * s = find_setting_<T>(key, what);
      if(!s->writable())
        throw std::invalid_argument(std::string("SCFSolver::") + what
            + ": '" + key + "' is a read-only diagnostic");
      *s = s->hook() ? (this->*(s->hook()))(v) : v;
    }

    std::string canonicalise_error_norm_(const std::string & v) const {
      Vector<Tbase> test = Vector<Tbase>::Ones(1);
      (void) norm(test, v);
      return v;
    }

    int converged_as_int_() const {
      return converged() ? 1 : 0;
    }

    std::string canonicalise_methods_(const std::string & v) const {
      (void) parse_method_string(v);
      return to_upper_copy(v);
    }

  public:
    static const std::vector<OptionInfo> & options() {
      static const std::vector<OptionInfo> catalog = prototype_().build_catalog_();
      return catalog;
    }

  private:
    static const SCFSolver & prototype_() {
      static const SCFSolver p{};   // value-initialised: settings take their own defaults
      return p;
    }

    std::vector<OptionInfo> build_catalog_() const {
      std::vector<OptionInfo> out;
      for(const SettingBase * s : all_settings_())
        out.push_back({s->key(), s->type(), s->writable(), s->doc()});
      return out;
    }

    void validate_occupations_(const OrbitalOccupations<Tbase> & occupations) const {
      for(size_t iblock = 0; iblock < occupations.size(); iblock++) {
        const Tbase max_occ = maximum_occupation_((Index) iblock);
        const Tbase tol = Tbase(1000) * max_occ * std::numeric_limits<Tbase>::epsilon();
        for(Index i = 0; i < occupations[iblock].size(); i++) {
          const Tbase n = occupations[iblock](i);
          // Asking whether n is in range rather than whether it is out of
          // range: a NaN answers no to both bounds, and the out-of-range
          // spelling reads that as a pass, handing the Fock builder the
          // one value most likely to come back as a NaN energy.
          if(!(n >= -tol && n <= max_occ + tol)) {
            // Printed in exponential form: the values that get here are
            // often a round-off excess over a bound, and a fixed-point
            // format shows those as the bound itself.
            char message[256];
            std::snprintf(message, sizeof(message),
                          "Unphysical occupation number %.17g in block %llu, "
                          "orbital %lld: outside [0, %.17g] by %.3e\n",
                          (double) n, (unsigned long long) iblock,
                          (long long) i, (double) max_occ,
                          (double) (n < Tbase(0) ? -n : n - max_occ));
            throw std::logic_error(message);
          }
        }
      }
    }

  public:

    template<typename T,
             std::enable_if_t<std::is_integral_v<T>, int> = 0>
    void set(const std::string & key, T value) {
      set_int(key, static_cast<int>(value));
    }

    template<typename T,
             std::enable_if_t<!std::is_integral_v<T> &&
                              (std::is_floating_point_v<T> ||
                               std::is_same_v<T, Tbase>), int> = 0>
    void set(const std::string & key, T value) {
      set_real(key, static_cast<Tbase>(value));
    }

    void set(const std::string & key, const std::string & value) {
      set_string(key, value);
    }

    void set(const std::string & key, const char * value) {
      set_string(key, std::string(value));
    }


    void set_real(const std::string & key, Tbase v) {
      assign_setting_<Tbase>(key, v, "set_real");
    }

    void set_int(const std::string & key, int v) {
      assign_setting_<int>(key, v, "set_int");
    }

    void set_string(const std::string & key, const std::string & v) {
      assign_setting_<std::string>(key, v, "set_string");
    }

    Tbase get_real(const std::string & key) const {
      const Setting<Tbase> * s = find_setting_<Tbase>(key, "get_real");
      return s->source() ? (this->*(s->source()))() : s->get();
    }

    int get_int(const std::string & key) const {
      const Setting<int> * s = find_setting_<int>(key, "get_int");
      return s->source() ? (this->*(s->source()))() : s->get();
    }

    std::string get_string(const std::string & key) const {
      const Setting<std::string> * s = find_setting_<std::string>(key, "get_string");
      return s->source() ? (this->*(s->source()))() : s->get();
    }

    void print_settings(std::ostream & os = std::cout) const {
      const auto & catalog = options();
      size_t maxlen = 0;
      for (const auto & o : catalog)
        maxlen = std::max(maxlen, std::string(o.key).size());
      os << "OpenOrbitalOptimizer settings:\n";
      for (const auto & o : catalog) {
        os << "  " << std::left << std::setw((int)maxlen) << o.key << " = ";
        try {
          std::string t = o.type;
          if (t == "real") {
            os << std::scientific << std::setprecision(6) << get_real(o.key);
          } else if (t == "int") {
            os << get_int(o.key);
          } else if (t == "string") {
            os << "\"" << get_string(o.key) << "\"";
          } else {
            os << "?";
          }
        } catch (const std::exception &) {
          // Read-only diagnostic not yet available (e.g. converged
          // before initialize_with_*). Report as unavailable rather
          // than propagating -- print_settings shouldn't throw just
          // because history is empty.
          os << "n/a";
        }
        if (!o.writable) os << "  (read-only)";
        os << "\n";
      }
      os.flush();
    }

    static std::string citation() {
      return "Susi Lehtola and Lori A. Burns, "
             "\"OpenOrbitalOptimizer -- a reusable open source library "
             "for self-consistent field calculations\", "
             "J. Phys. Chem. A 129, 5651 (2025). "
             "doi:10.1021/acs.jpca.5c02110";
    }

    static void print_citation(std::ostream & os = std::cout) {
      os << "If you use OpenOrbitalOptimizer, please cite:\n"
         << "  " << citation() << "\n";
      os.flush();
    }

    // === End settings façade ==============================================

    void set_batched_fock_builder(BatchedFockBuilder<Torb, Tbase> builder) {
      batched_fock_builder_ = std::move(builder);
    }

    bool has_batched_fock_builder() const {
      return batched_fock_builder_ != nullptr;
    }

    Tbase get_energy(size_t ihist=0) const {
      if(ihist>=orbital_history_.size())
        throw std::logic_error("Invalid entry!\n");
      return std::get<1>(orbital_history_[ihist]).first;
    }


    Tbase density_matrix_difference(size_t ihist, size_t jhist) const {
      // Symmetric in (ihist, jhist); cache by ordered (idx_i, idx_j)
      // so a persistent history entry pair reuses its previous value
      // across SCF iterations.
      const auto key = sorted_pair_(get_index(ihist), get_index(jhist));
      auto it = density_diff_cache_.find(key);
      if(it != density_diff_cache_.end()) return it->second;
      const Index nblocks = static_cast<Index>(number_of_blocks_);
      std::vector<Tbase> block_diff(number_of_blocks_, Tbase(0));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks > 1)
#endif
      for(Index ib = 0; ib < nblocks; ib++) {
        const size_t iblock = static_cast<size_t>(ib);
        if(empty_block(iblock))
          continue;
        block_diff[iblock] = norm(vectorise(Matrix<Torb>(get_density_matrix_block(ihist, iblock)-get_density_matrix_block(jhist, iblock))));
      }
      Tbase diff_norm = Tbase(0);
      for(size_t iblock = 0; iblock < number_of_blocks_; iblock++)
        diff_norm += block_diff[iblock];
      density_diff_cache_[key] = diff_norm;
      return diff_norm;
    }

    Tbase norm(const Matrix<Tbase> & mat, std::string norm="") const {
      if(norm == "")
        norm=error_norm_;
      if(norm == "rms") {
        // rms isn't implemented in Armadillo for some reason
        if(mat.size() == 0)
          return 0;
        return mat.norm()/std::sqrt(Tbase(1)*mat.size());
      } else if(norm == "inf") {
        return mat.template lpNorm<Eigen::Infinity>();
      } else if(norm == "fro") {
        return mat.norm();
      } else if(norm == "1") {
        return mat.template lpNorm<1>();
      } else if(norm == "2") {
        return mat.norm();
      } else {
        throw std::logic_error("Unknown norm: " + norm);
      }
    }

    OrbitalHistoryEntry<Torb, Tbase> make_history_entry(const DensityMatrix<Torb, Tbase> & density_matrix, const FockBuilderReturn<Torb, Tbase> & fock) const {
      return std::make_tuple(density_matrix, fock, next_history_index_++);
    }

    bool add_entry(const DensityMatrix<Torb, Tbase> & density) {
      // Check before the builder runs, so a bad occupation is reported
      // as itself rather than as whatever the builder makes of it.
      validate_occupations_(density.second);

      // Compute the Fock matrix
      auto fock = fock_builder_(density);
      number_of_fock_evaluations_++;

      if(verbosity_>=5) {
        auto reference_energy = orbital_history_.size()>0 ? get_energy() : Tbase(0);
        log_(5, "Evaluated energy % .10f (change from lowest %e)\n", (double) (fock.first), (double) (fock.first-reference_energy));
      }
      return add_entry(density, fock);
    }

    bool add_entry(const DensityMatrix<Torb, Tbase> & density, const FockBuilderReturn<Torb, Tbase> & fock) {
      // Every entry reaches the history through here, including those
      // whose Fock matrix was built elsewhere, so this is the one place
      // that sees all of them.
      validate_occupations_(density.second);

      // Make a pair
      orbital_history_.push_back(make_history_entry(density, fock));

      if(std::isnan(fock.first)) {
        throw std::logic_error("Got NaN total energy!\n");
      }
      if(std::isinf(fock.first)) {
        throw std::logic_error("Got +-infinite total energy!\n");
      }
      for(size_t iblock=0;iblock<fock.second.size();iblock++) {
        if(fock.second[iblock].rows()==0)
          continue;
        if(has_nan(fock.second[iblock])) {
          throw std::logic_error("Got NaN in Fock matrix!\n");
        }
        if(has_inf(fock.second[iblock])) {
          throw std::logic_error("Got +-infinity in Fock matrix!\n");
        }
      }

      if(orbital_history_.size()==1)
        // First try is a success by definition
        return true;
      else {
        // Otherwise we have to check if we lowered the energy
        Tbase new_energy = fock.first;
        Tbase old_energy = get_energy();
        bool return_value = new_energy < old_energy;

        // Now, we first sort the stack in increasing energy to get
        // the lowest energy solution at the beginning
        std::sort(orbital_history_.begin(), orbital_history_.end(), [](const OrbitalHistoryEntry<Torb, Tbase> & a, const OrbitalHistoryEntry<Torb, Tbase> & b) {return std::get<1>(a).first < std::get<1>(b).first;});

        // and then the rest of the stack in decreasing iteration
        // number so that we always remove the oldest vector (lowest
        // index)
        std::sort(orbital_history_.begin()+1, orbital_history_.end(), [](const OrbitalHistoryEntry<Torb, Tbase> & a, const OrbitalHistoryEntry<Torb, Tbase> & b) {return std::get<2>(a) > std::get<2>(b);});

        if(verbosity_>=20) {
          print_history();
        }

        // Drop last entry if we are over the history length limit
        if((int) orbital_history_.size() > maximum_history_length_) {
          orbital_history_.pop_back();
          prune_diis_caches_();
        }

        return return_value;
      }
    }

    void print_history() const {
      // Unconditional (caller invokes this explicitly for diagnostics).
      log_(0, "Orbital history\n");
      for(size_t ihist=0;ihist<orbital_history_.size();ihist++)
        log_(0, "%2i % .9f % e % i\n",(int) ihist, (double) (get_energy(ihist)), (double) (get_energy(ihist)-get_energy()), (int) get_index(ihist));
    }

    void reset_history() {
      while(orbital_history_.size()>1)
        orbital_history_.pop_back();
      clear_diis_caches_();
    }

    DiagonalizedFockMatrix<Torb,Tbase> compute_orbitals(const FockMatrix<Torb> & fock) const {
      DiagonalizedFockMatrix<Torb, Tbase> diagonalized_fock;
      // Allocate memory for orbitals and orbital energies
      diagonalized_fock.first.resize(fock.size());
      diagonalized_fock.second.resize(fock.size());

      // Diagonalize all blocks
      const Index nblocks = static_cast<Index>(fock.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(nblocks > 1)
#endif
      for(Index ib = 0; ib < nblocks; ib++) {
        const size_t iblock = static_cast<size_t>(ib);
        if(fock[iblock].size()==0)
          continue;
        // Symmetrize Fock matrix
        Matrix<Torb> fsymm((Tbase(1)/Tbase(2))*(fock[iblock]+fock[iblock].adjoint()));
        sym_eig(fsymm, diagonalized_fock.second[iblock], diagonalized_fock.first[iblock], true);
      }

      if(verbosity_ >= 10) {
        for(size_t iblock = 0; iblock < fock.size(); iblock++) {
          if(fock[iblock].size()==0)
            continue;
          log_stream_(10) << block_descriptions_[iblock] + " orbital energies: " << diagonalized_fock.second[iblock].transpose() << std::endl;
          log_flush_();
        }
      }

      return diagonalized_fock;
    }

    Index particle_block_offset(size_t iparticle) const {
      return (iparticle>0) ? number_of_blocks_per_particle_type_.head(iparticle).sum() : 0;
    }

    template<typename EnergyAt>
    size_t degenerate_cluster_end_(size_t start, size_t n,
                                   EnergyAt && energy_at) const {
      const Tbase eps_start = energy_at(start);
      size_t end = start + 1;
      while(end < n && energy_at(end) - eps_start
                         <= optimal_damping_degeneracy_threshold_)
        end++;
      return end;
    }

    std::vector<std::tuple<Tbase, size_t, size_t>> order_orbitals_by_energy(const OrbitalEnergies<Tbase> & orbital_energies, size_t iparticle) const {
      size_t block_offset = particle_block_offset(iparticle);
      std::vector<std::tuple<Tbase, size_t, size_t>> all_energies;
      for(size_t iblock = block_offset; iblock < block_offset + (size_t)number_of_blocks_per_particle_type_(iparticle); iblock++)
        for(Index iorb = 0; iorb < orbital_energies[iblock].size(); iorb++)
          all_energies.push_back(std::make_tuple(orbital_energies[iblock](iorb), iblock, iorb));
      std::stable_sort(all_energies.begin(), all_energies.end(), [](const std::tuple<Tbase, size_t, size_t> & a, const std::tuple<Tbase, size_t, size_t> & b) {return std::get<0>(a) < std::get<0>(b);});
      return all_energies;
    }

    Vector<Tbase> determine_number_of_particles_by_aufbau(const OrbitalEnergies<Tbase> & orbital_energies) const {
      Vector<Tbase> number_of_particles = Vector<Tbase>::Zero(number_of_blocks_);

      // Loop over particle types
      for(Index particle_type = 0; particle_type < number_of_blocks_per_particle_type_.size(); particle_type++) {
        auto all_energies = order_orbitals_by_energy(orbital_energies, particle_type);

        // Fill the orbitals in increasing energy. This is how many
        // particles we have to place
        Tbase num_left = number_of_particles_(particle_type);
        for(auto fill_orbital : all_energies) {
          // Increase number of occupied orbitals
          auto iblock = std::get<1>(fill_orbital);
          // Compute how many particles fit this orbital
          auto fill = std::min(maximum_occupation_(iblock), num_left);
          number_of_particles(iblock) += fill;
          num_left -= fill;
          // This should be sufficently tolerant to roundoff error
          if(num_left <= 10*std::numeric_limits<Tbase>::epsilon())
            break;
        }
      }

      return number_of_particles;
    }

    OrbitalOccupations<Tbase> update_occupations(const OrbitalEnergies<Tbase> & orbital_energies) const {
      if(frozen_occupations_)
        return get_orbital_occupations();

      // Number of particles per block
      Vector<Tbase> number_of_particles = block_counts_fixed_()
          ? fixed_number_of_particles_per_block_
          : determine_number_of_particles_by_aufbau(orbital_energies);

      // Determine the number of occupied orbitals
      OrbitalOccupations<Tbase> occupations(orbital_energies.size());
      for(size_t iblock=0; iblock<orbital_energies.size(); iblock++) {
        if(orbital_energies[iblock].size()==0)
          continue;
        occupations[iblock] = Vector<Tbase>::Zero(orbital_energies[iblock].size());

        // Fill the block in ascending energy order, which is not always
        // the order the energies are stored in. Pseudo-canonicalisation
        // sorts only within sub-blocks of equal occupation, so a block
        // holding orbitals at differing occupations comes back in
        // whatever order the caller stored its columns. Filling along
        // the stored order there puts the particles on whichever
        // orbitals happen to come first, and everything measured
        // against this filling is then read off the wrong orbitals: the
        // Aufbau error takes its Fermi level from an empty orbital and
        // reports a full one below it as an error, so an exact ground
        // state comes back unconverged. Where the energies do arrive
        // sorted -- every filling built straight from a diagonalisation
        // -- this is the stored order and nothing changes.
        const Index n_orb = orbital_energies[iblock].size();
        std::vector<Index> order(n_orb);
        std::iota(order.begin(), order.end(), Index(0));
        std::stable_sort(order.begin(), order.end(),
                         [&](Index a, Index b) {
                           return orbital_energies[iblock](a)
                                < orbital_energies[iblock](b);
                         });

        Tbase num_left = number_of_particles(iblock);
        for(Index iorb : order) {
          auto fill = std::min(maximum_occupation_(iblock), num_left);
          occupations[iblock](iorb) = fill;
          num_left -= fill;
          // This should be sufficently tolerant to roundoff error
          if(num_left <= 10*std::numeric_limits<Tbase>::epsilon())
            break;
        }
      }

      return occupations;
    }

    void relax_orbitals_at_fixed_occupations_(const AllowedMethods & allowed) {
      if(!allowed.orbital_rotation()) return;
      // The rotation step works at fixed occupations by construction;
      // freezing them as well keeps anything it calls from quietly
      // re-Aufbau-filling and undoing the choice being tested.
      struct FrozenGuard {
        Setting<int> * flag;
        int saved;
        ~FrozenGuard() { *flag = saved; }
      } guard{&frozen_occupations_, frozen_occupations_};
      frozen_occupations_ = 1;

      // Relax to stationarity rather than for a fixed burst. The
      // rotation step reports failure once it can no longer descend,
      // which is the natural stopping point; the cap is only there so
      // a pathological case cannot spin. A burst sized for the usual
      // post-ODA relaxation is far too short here -- the occupations
      // have just moved by a finite amount, not a converged step's
      // worth, and it is the fully relaxed energy that decides whether
      // the new occupations are worth adopting at all.
      const size_t maximum_steps = 100;
      for(size_t step = 0; step < maximum_steps; step++)
        if(!orbital_rotation_step_(allowed))
          break;
    }

    void skeleton_axis_layout_(const SkeletonOccupations & skeletons,
                               std::vector<size_t> & particle_off,
                               std::vector<size_t> & particle_len,
                               std::vector<std::pair<size_t, size_t>> & axis) const {
      particle_off.clear();
      particle_len.clear();
      axis.clear();
      for(size_t iparticle = 0; iparticle < skeletons.size(); iparticle++) {
        const size_t ntrial = skeletons[iparticle].size();
        if(ntrial < 2) continue;
        particle_off.push_back(axis.size());
        particle_len.push_back(ntrial - 1);
        for(size_t itrial = 1; itrial < ntrial; itrial++)
          axis.emplace_back(iparticle, itrial);
      }
    }

    OrbitalOccupations<Tbase> occupations_from_lambda_(
        const SkeletonOccupations & skeletons,
        const std::vector<std::pair<size_t, size_t>> & axis,
        const Vector<Tbase> & lambda) const {
      std::vector<Tbase> spent(skeletons.size(), Tbase(0));
      for(size_t k = 0; k < axis.size(); k++)
        spent[axis[k].first] += lambda(k);

      OrbitalOccupations<Tbase> occupations(number_of_blocks_);
      for(size_t iparticle = 0; iparticle < skeletons.size(); iparticle++) {
        if(skeletons[iparticle].empty()) continue;
        const size_t offset = particle_block_offset(iparticle);
        for(size_t iblock = 0; iblock < skeletons[iparticle][0].size(); iblock++)
          occupations[offset + iblock] =
            ((Tbase(1) - spent[iparticle]) * skeletons[iparticle][0][iblock]).eval();
      }
      for(size_t k = 0; k < axis.size(); k++) {
        const size_t iparticle = axis[k].first, itrial = axis[k].second;
        const size_t offset = particle_block_offset(iparticle);
        for(size_t iblock = 0; iblock < skeletons[iparticle][itrial].size(); iblock++)
          occupations[offset + iblock] +=
            lambda(k) * skeletons[iparticle][itrial][iblock];
      }
      return occupations;
    }

    Vector<Tbase> relaxed_occupation_gradient_(
        const SkeletonOccupations & skeletons,
        const std::vector<std::pair<size_t, size_t>> & axis) const {
      OrbitalEnergies<Tbase> eps;
      pseudo_canonicalise_current_(eps);
      Vector<Tbase> gradient = Vector<Tbase>::Zero(axis.size());
      for(size_t k = 0; k < axis.size(); k++) {
        const size_t iparticle = axis[k].first, itrial = axis[k].second;
        const size_t offset = particle_block_offset(iparticle);
        Tbase value = 0;
        for(size_t iblock = 0; iblock < skeletons[iparticle][itrial].size(); iblock++)
          for(Index iorb = 0; iorb < skeletons[iparticle][itrial][iblock].size(); iorb++)
            value += (skeletons[iparticle][itrial][iblock](iorb)
                      - skeletons[iparticle][0][iblock](iorb))
                     * eps[offset + iblock](iorb);
        gradient(k) = value;
      }
      return gradient;
    }

    Vector<Tbase> project_occupations_onto_polytope_(
        const SkeletonOccupations & skeletons,
        const std::vector<std::pair<size_t, size_t>> & axis,
        const std::vector<size_t> & particle_off,
        const std::vector<size_t> & particle_len) const {
      const size_t npars = axis.size();
      const auto current = get_orbital_occupations();
      const Vector<Tbase> zero = Vector<Tbase>::Zero(npars);
      const auto base = occupations_from_lambda_(skeletons, axis, zero);

      // Columns of A are the occupation changes each axis produces.
      std::vector<OrbitalOccupations<Tbase>> column(npars);
      for(size_t k = 0; k < npars; k++) {
        Vector<Tbase> unit = Vector<Tbase>::Zero(npars);
        unit(k) = Tbase(1);
        column[k] = occupations_from_lambda_(skeletons, axis, unit);
      }

      auto dot = [&](const OrbitalOccupations<Tbase> & u,
                     const OrbitalOccupations<Tbase> & v,
                     const OrbitalOccupations<Tbase> & u0,
                     const OrbitalOccupations<Tbase> & v0) {
        Tbase acc = 0;
        for(size_t b = 0; b < u.size(); b++)
          for(Index i = 0; i < u[b].size(); i++)
            acc += (u[b](i) - u0[b](i)) * (v[b](i) - v0[b](i));
        return acc;
      };

      Matrix<Tbase> H(npars, npars);
      Vector<Tbase> g(npars);
      for(size_t k = 0; k < npars; k++) {
        for(size_t l = 0; l < npars; l++)
          H(k, l) = Tbase(2) * dot(column[k], column[l], base, base);
        g(k) = Tbase(-2) * dot(column[k], current, base, base);
      }

      Vector<Tbase> lambda;
      Tbase value;
      std::tie(lambda, value) = solve_polytope_qp_(H, g, Tbase(0),
                                                  particle_off, particle_len);
      return lambda;
    }

    Tbase relaxed_occupation_search_(const AllowedMethods & allowed,
                                     const SkeletonOccupations & skeletons,
                                     const Orbitals<Torb> & orbitals) {
      std::vector<size_t> particle_off, particle_len;
      std::vector<std::pair<size_t, size_t>> axis;
      skeleton_axis_layout_(skeletons, particle_off, particle_len, axis);
      const size_t npars = axis.size();

      auto sample = [&](const Vector<Tbase> & lambda) {
        initialize_with_orbitals(
            orbitals, occupations_from_lambda_(skeletons, axis, lambda));
        relax_orbitals_at_fixed_occupations_(allowed);
        return get_energy();
      };

      // The same point without the relaxation: one Fock build to place
      // the orbitals at these occupations, plus the second-order
      // estimate of what relaxing them would gain. See
      // perturbative_relaxation_energy_. A relaxation here costs tens
      // of Fock builds on a transition metal in a large basis, and the
      // search only needs an ordering over candidates to decide which
      // one is worth paying for.
      auto estimate = [&](const Vector<Tbase> & lambda) {
        initialize_with_orbitals(
            orbitals, occupations_from_lambda_(skeletons, axis, lambda));
        return get_energy() + perturbative_relaxation_energy_();
      };

      // Start where the solver already is, not at an arbitrary corner.
      // The converged occupations are typically Aufbau to within the
      // residual tail, so the polytope point closest to them is a
      // fraction of a millihartree from the answer, whereas a skeleton
      // vertex can sit an entire hartree above it. Relaxing from there
      // is a correction; relaxing from a vertex is a climb, and a climb
      // that stops short is reported as the Aufbau state losing on
      // energy when it has merely not arrived.
      const Vector<Tbase> anchor_start = project_occupations_onto_polytope_(
          skeletons, axis, particle_off, particle_len);
      const Tbase E_start = sample(anchor_start);
      auto best_state = get_solution();
      Tbase best_energy = E_start;
      log_stream_(5) << "Relaxed polytope: starting from lambda = "
                     << anchor_start.transpose() << ", E = " << E_start
                     << std::endl;

      const Vector<Tbase> origin = Vector<Tbase>::Zero(npars);
      const Tbase E_origin = sample(origin);
      const Vector<Tbase> gradient = relaxed_occupation_gradient_(skeletons, axis);
      const auto origin_state = get_solution();
      if(E_origin < best_energy) {
        best_energy = E_origin;
        best_state = origin_state;
      }

      // Curvature of the relaxed energy over the polytope, by second
      // differences of the perturbatively relaxed energy.
      //
      // The obvious construction -- relax at each vertex and difference
      // the gradients -- costs one full orbital optimisation per axis,
      // tens of Fock builds each on a transition metal in a large
      // basis. The estimate costs one build per point.
      //
      // It has to go through *energies* rather than gradients.
      // relaxed_occupation_gradient_ reads the orbital energies of
      // whatever iterate the solver is standing on, so at an unrelaxed
      // point it returns the bare occupation Hessian, not the relaxed
      // one, and the two differ by exactly the orbital response the
      // search exists to account for. Second differences of the
      // corrected energy carry that response because the correction
      // does.
      // Refinement steps the walk below will take. Needed up here
      // because that walk is the Hessian's only reader: with none to
      // take, every probe that builds it is spent on a matrix nothing
      // looks at -- one Fock build per point perturbatively, and a
      // whole orbital optimisation per axis without.
      const size_t maximum_refinements =
        (size_t) std::max(0, relaxed_occupation_refinements_.get());

      Matrix<Tbase> hessian(Matrix<Tbase>::Zero(npars, npars));
      if(maximum_refinements == 0) {
        // Nothing below reads it; leave it zero and skip the probes.
      } else if(perturbative_occupation_hessian_ == 0) {
        for(size_t j = 0; j < npars; j++) {
          Vector<Tbase> vertex = Vector<Tbase>::Zero(npars);
          vertex(j) = Tbase(1);
          const Tbase E_vertex = sample(vertex);
          if(E_vertex < best_energy) {
            best_energy = E_vertex;
            best_state = get_solution();
          }
          hessian.col(j) =
            relaxed_occupation_gradient_(skeletons, axis) - gradient;
        }
        hessian = ((hessian + hessian.transpose()) / Tbase(2)).eval();
        initialize_with_orbitals(origin_state.first, origin_state.second);
      } else {
      const Tbase E_pt_origin = estimate(origin);
      std::vector<Tbase> E_pt_axis(npars), E_pt_half(npars);
      for(size_t j = 0; j < npars; j++) {
        Vector<Tbase> vertex = Vector<Tbase>::Zero(npars);
        vertex(j) = Tbase(1);
        E_pt_axis[j] = estimate(vertex);
        // Half-axis points serve both second differences below: the
        // diagonal needs a third point along its own axis, and the
        // off-diagonal pairs two of them.
        Vector<Tbase> half = Vector<Tbase>::Zero(npars);
        half(j) = Tbase(1) / Tbase(2);
        E_pt_half[j] = estimate(half);
      }
      for(size_t j = 0; j < npars; j++) {
        for(size_t k = j; k < npars; k++) {
          Tbase mixed;
          if(j == k) {
            // A pure axis: the second difference needs a third point,
            // and the polytope's own vertex doubles as one only if it
            // stays inside. Use the midpoint instead, which always
            // does, and rescale.
            mixed = Tbase(4)
              * (E_pt_axis[j] - Tbase(2) * E_pt_half[j] + E_pt_origin);
          } else {
            // Both unit vertices at once leaves the polytope whenever
            // the two axes belong to one particle type, which with a
            // single type is every pair. The weight spent on the axes
            // is then 2, the lambda = 0 skeleton is entered with
            // 1 - 2 = -1, and the Fock builder is handed negative
            // occupations on every orbital that skeleton fills and
            // twice the capacity on any the two axes share -- negative
            // density, and a NaN out of any functional evaluated on it.
            //
            // The midpoint of the face spends exactly 1, so it stays
            // inside, and the same mixed second difference taken over
            // half-steps carries a factor of four.
            Vector<Tbase> half_pair = Vector<Tbase>::Zero(npars);
            half_pair(j) = Tbase(1) / Tbase(2);
            half_pair(k) = Tbase(1) / Tbase(2);
            const Tbase E_pair = estimate(half_pair);
            mixed = Tbase(4)
              * (E_pair - E_pt_half[j] - E_pt_half[k] + E_pt_origin);
          }
          hessian(j, k) = mixed;
          hessian(k, j) = mixed;
        }
      }
      // Restore the solver to the relaxed origin. The estimates left
      // it wherever the last one put it, and the walk below expects
      // to start from a relaxed iterate -- but that iterate was
      // already computed above, so put it back rather than paying for
      // it twice.
      initialize_with_orbitals(origin_state.first, origin_state.second);
      }

      // Walk to the stationary point of the relaxed energy rather than
      // stopping at the model's first guess. The model is fitted from
      // finite differences across the whole polytope, so it locates the
      // minimum only to a few percent, which leaves the energy a part
      // in 1e6 high -- on a spin-restricted transition metal that is
      // the entire gain the cleanup is trying to bank. Each step
      // re-anchors the quadratic on the point just sampled, using the
      // gradient there, which costs nothing beyond the relaxation
      // already paid for.
      Vector<Tbase> anchor = origin;
      Vector<Tbase> anchor_gradient = gradient;
      Tbase anchor_energy = E_origin;
      for(size_t refinement = 0; refinement < maximum_refinements; refinement++) {
        // Re-expand the model about the anchor: the QP works in
        // absolute lambda, so fold the shift into the linear and
        // constant terms.
        const Vector<Tbase> g_effective = anchor_gradient - hessian * anchor;
        const Tbase E_effective =
            anchor_energy - anchor_gradient.dot(anchor)
            + Tbase(1)/Tbase(2) * (anchor.transpose() * hessian * anchor).value();

        Vector<Tbase> lambda_star;
        Tbase model_minimum;
        std::tie(lambda_star, model_minimum) = solve_polytope_qp_(
            hessian, g_effective, E_effective, particle_off, particle_len);
        const Vector<Tbase> step = lambda_star - anchor;
        if(step.template lpNorm<Eigen::Infinity>()
             <= Tbase(100) * std::numeric_limits<Tbase>::epsilon())
          break;

        // Screen the step before paying for it. The estimate costs one
        // Fock build against the tens a relaxation costs, so a step
        // the model already expects to lose is not worth confirming.
        // The margin is the same sub-noise tolerance the refit loop
        // uses, so a step inside the arithmetic floor is not rejected
        // on the strength of an estimate.
        const Tbase E_estimated = estimate(lambda_star);
        if(E_estimated >= anchor_energy + minimum_useful_descent_()) {
          log_stream_(5) << "Relaxed polytope: lambda = "
                         << lambda_star.transpose()
                         << " estimated at E = " << E_estimated
                         << ", above the anchor; not relaxing there."
                         << std::endl;
          break;
        }

        const Tbase E_star = sample(lambda_star);
        log_stream_(5) << "Relaxed polytope: lambda = "
                       << lambda_star.transpose() << ", E = " << E_star
                       << " (estimated " << E_estimated << ")" << std::endl;
        log_occupation_iterate_("Relaxed polytope", (int) refinement,
                                E_star - anchor_energy);
        if(E_star < best_energy) {
          best_energy = E_star;
          best_state = get_solution();
        }
        // A step that does not pay is the end of the walk; the model
        // has stopped describing the surface well enough to trust.
        if(E_star >= anchor_energy - minimum_useful_descent_()) break;

        const Vector<Tbase> new_gradient =
            relaxed_occupation_gradient_(skeletons, axis);

        // Correct the curvature along the step just taken. The
        // finite-difference Hessian spans the whole polytope, so it
        // describes the surface between its vertices rather than
        // around the minimum, and stepping on it alone overshoots and
        // rings. Imposing the secant condition H s = y on the
        // direction just walked -- a symmetric rank-one update --
        // makes the next step use the curvature actually seen there.
        const Vector<Tbase> y = new_gradient - anchor_gradient;
        const Vector<Tbase> residual = y - hessian * step;
        const Tbase denominator = residual.dot(step);
        if(std::abs(denominator)
             > Tbase(1e-8) * step.norm() * residual.norm())
          hessian += (residual * residual.transpose()) / denominator;

        anchor = lambda_star;
        anchor_gradient = new_gradient;
        anchor_energy = E_star;
      }

      initialize_with_orbitals(best_state.first, best_state.second);
      return best_energy;
    }

    bool aufbau_cleanup_step(const AllowedMethods & allowed,
                             bool must_stay_converged) {
      if(frozen_occupations_) {
        log_(5, "Aufbau cleanup skipped: occupations are frozen.\n");
        return false;
      }
      if(block_counts_fixed_()) {
        log_(5, "Aufbau cleanup skipped: per-block particle counts are fixed.\n");
        return false;
      }
      log_(5, "Aufbau cleanup: choosing occupations, then relaxing at them.\n");

      // The whole cleanup relocates the iterate -- it samples trial
      // occupations, relaxes at them and moves back -- so the
      // Fock-evaluation counter has to keep running across it. Guarding
      // only the refinement left the polytope walk resetting it, and
      // the phase then reported 71 builds where it had spent about 210.
      struct RelocationGuard {
        bool * flag;
        bool saved;
        ~RelocationGuard() { *flag = saved; }
      } relocation{&relocating_iterate_, relocating_iterate_};
      relocating_iterate_ = true;

      // Everything below runs on a scratch iterate; keep what it would
      // otherwise overwrite.
      const auto saved_history = orbital_history_;
      const Tbase reference_energy = get_energy();
      const auto saved_cg_gradient = previous_orbital_gradient_;
      const auto saved_cg_direction = previous_orbital_direction_;
      const auto saved_cg_dofs = previous_orbital_dofs_;
      const auto saved_lbfgs = lbfgs_;

      // The Fock counter needs no bookkeeping here. It is
      // initialize_with_orbitals that would reset it, and
      // relocating_iterate_ -- set just above, for the whole of this
      // step -- is precisely what stops it doing so, so the counter
      // runs monotonically across every pass below and already holds
      // the builds they make.
      // Best Aufbau state found so far, kept explicitly: a pass can
      // land below the one before it -- once the occupations stop
      // being fractional the skeleton simplex collapses to a point and
      // the step falls back on a plain Aufbau fill, which breaks the
      // symmetry of the degenerate shell and costs far more than the
      // pass was going to win -- and the answer must not follow it
      // down.
      DensityMatrix<Torb, Tbase> best_state;
      Tbase best_energy = std::numeric_limits<Tbase>::infinity();

      // The skeleton set is established once, here, from the converged
      // Fock matrix, and then held fixed for the rest of the cleanup.
      // It describes the solution being refined -- which orbitals are
      // degenerate at it and which integer fillings of them to span --
      // and re-deriving it from each relaxed iterate destroys it: the
      // relaxation moves the cluster apart by more than the degeneracy
      // window, the walk stops recognising it, and the simplex
      // collapses to a point after the first pass.
      SkeletonOccupations skeletons;

      // Establish the skeleton set, and with it the orbitals the
      // skeletons are indexed against. Enumeration alone, so this costs
      // a diagonalisation and no Fock builds.
      auto diagonalized = compute_orbitals(get_fock_matrix());
      {
        std::pair<DensityMatrix<Torb, Tbase>, FockBuilderReturn<Torb, Tbase>>
          discard;
        SkeletonOccupations enumerated;
        optimal_damping_step_(/*force_full=*/true, /*exclude_reference=*/true,
                              discard, enumerated, /*enumerate_only=*/true);
        skeletons = std::move(enumerated);
      }

      // Nothing to clean if the polytope has no dimensions. That means
      // no degenerate cluster is fractionally filled, so the occupations
      // are already the only Aufbau filling available and no amount of
      // relaxing will change them. Worth checking before anything else:
      // the relaxation that would otherwise follow is a full orbital
      // optimisation run outside the SCF's own convergence control, and
      // on a metal with an integer-filled Fermi level it can cost a
      // large fraction of the run for a result that cannot differ.
      {
        std::vector<size_t> off, len;
        std::vector<std::pair<size_t, size_t>> axis;
        skeleton_axis_layout_(skeletons, off, len, axis);
        if(axis.empty()) {
          log_(5, "Aufbau cleanup: no fractionally filled degenerate "
                  "cluster, so the occupations are already Aufbau; "
                  "nothing to do.\n");
          return false;
        }
      }

      // Where the polytope is small enough to afford it, the coupling
      // between the occupations and the orbitals is modelled directly
      // rather than alternated around. Both branches below relax at
      // every point they sample; they differ only in the fit.
      //
      // The dimension is capped because each sample costs a full
      // relaxation -- about a hundred Fock builds on the iron atom,
      // against 576 for its entire SCF -- and the count is one per
      // vertex plus one at the model minimum. A degenerate f shell can
      // enumerate skeletons into the tens, where this would cost
      // several times the SCF it is cleaning up after; those fall back
      // to the alternation, which is cheap and merely imperfect.
      const size_t maximum_modelled_dimension = 6;
      std::vector<size_t> off_unused, len_unused;
      std::vector<std::pair<size_t, size_t>> axis;
      skeleton_axis_layout_(skeletons, off_unused, len_unused, axis);

      if(!axis.empty() && axis.size() <= maximum_modelled_dimension) {
        log_(5, "Aufbau cleanup: relaxed search over %zu occupation "
                "degrees of freedom.\n", axis.size());
        relaxed_occupation_search_(allowed, skeletons, diagonalized.first);

      } else {
        if(!axis.empty())
          log_(5, "Aufbau cleanup: %zu occupation degrees of freedom is "
                  "more than the %zu worth relaxing at, alternating "
                  "instead.\n", axis.size(), maximum_modelled_dimension);
      const size_t maximum_passes = 8;
      for(size_t pass = 0; pass < maximum_passes; pass++) {
        // Occupations: ODA over the fixed skeleton set, the reference
        // excluded so the result stays a combination of skeletons and
        // therefore Aufbau.
        std::pair<DensityMatrix<Torb, Tbase>, FockBuilderReturn<Torb, Tbase>>
          best_aufbau;
        optimal_damping_step_(/*force_full=*/true, /*exclude_reference=*/true,
                              best_aufbau, skeletons);
        if(best_aufbau.first.first.empty()) break;

        // The first pass moves whatever it costs -- swapping the
        // occupations is the point, and the relaxation that pays for
        // it has not run yet. After that, moving somewhere worse than
        // the best Aufbau state in hand is pure loss, the relaxation
        // only climbing back to where it started.
        if(pass > 0 && best_aufbau.second.first >= best_energy) break;

        // Stand on it, whether or not it beat what we were standing on
        // -- it is about to be relaxed, and it is the relaxed energy
        // that decides. This also makes the history hold nothing but
        // Aufbau states, so its lowest-energy entry is the best of
        // those rather than the mixed density we are trying to
        // improve on.
        initialize_with_orbitals(best_aufbau.first.first,
                                 best_aufbau.first.second);
        relax_orbitals_at_fixed_occupations_(allowed);

        // Progress is measured along the Aufbau trajectory, not
        // against the mixed density we started from: the first pass is
        // expected to land above it, that being the whole reason the
        // relaxation is needed.
        const Tbase now = get_energy();
        if(now >= best_energy - minimum_useful_descent_()) break;
        best_energy = now;
        best_state = get_solution();
      }

      }

      // Stand on the best pass, not the last one.
      // Both routes above settle which orbitals are occupied and
      // relax there, walking on energy decreases and stopping when the
      // next one falls below the threshold that keeps an already
      // converged SCF from churning at the arithmetic floor. That
      // threshold is on the *energy*, which near a stationary point is
      // quadratic in the occupation displacement, so it cannot resolve
      // where inside a fractionally occupied cluster the occupations
      // belong. The conditions fermi_level_error measures are linear
      // in that displacement and settle it directly -- the same job as
      // this routine's, finished with the instrument that can see it.
      if(kkt_occupation_refinement_(allowed) && must_stay_converged
         && !converged()) {
        // The refinement settles the occupations, and moving them is
        // an orbital perturbation: the orbitals that were stationary
        // for the old division of the shell are not stationary for
        // the new one. It relaxes at every trial it takes, but hands
        // back a single history entry, so the state the caller sees
        // has never had its gradient minimised from where it now
        // stands. A few passes here recover most of it, which is
        // worth having when the caller arrived converged.
        log_(5, "Aufbau cleanup: the refined occupations leave the gradient"
                " at %e; relaxing the orbitals at them.\n",
             (double) diis_error_norm());
        for(size_t attempt = 0; attempt < 4 && !converged(); attempt++)
          relax_orbitals_at_fixed_occupations_(allowed);
        log_(5, "Aufbau cleanup: gradient now %e, %s.\n",
             (double) diis_error_norm(),
             converged() ? "converged" : "still short");
      }

      // The refinement is held to the same tolerance the walk is. It
      // is allowed to climb, but only by an amount below the scale
      // the solver treats as a real energy difference, so this
      // comparison cannot undo a move it was let make. Widening it to
      // the convergence threshold instead, to give the refinement
      // room, does undo things -- it leaves a state 7e-7 above the
      // one the walk had already found, that deficit now sitting
      // under the bar that would have restored it.
      if(!best_state.first.empty()
         && get_energy() > best_energy + minimum_useful_descent_()) {
        initialize_with_orbitals(best_state.first, best_state.second);
      }

      const Tbase aufbau_energy = get_energy();

      // Adopt the cleanup whenever it does not cost real energy, and
      // judge that on the energy alone.
      //
      // The occupations are what this step is for. An energy
      // difference below the convergence threshold is not evidence of
      // a preference for the mixed density -- it is smaller than the
      // scale on which the whole calculation is being decided -- so a
      // rise inside it is not a reason to refuse.
      //
      // The gradient is deliberately not consulted. Conditioning the
      // swap on keeping converged() costs more than it protects: on a
      // spin-restricted iron atom the cleanup reaches a Fermi-level
      // residual of 4.3e-7 at a gradient of 1.08e-6, eight per cent
      // over its threshold, and refusing it on that ground reports
      // the mixed density it started from instead -- whose residual
      // is 0.13. That is not a safer answer, it is a wrong one in the
      // other variable, reported as converged.
      //
      // The price is that a run can finish with the occupations right
      // and the gradient a little short. run() says so rather than
      // announcing a convergence the cleanup has spent.
      const Tbase tolerance = effective_convergence_threshold_();
      if(aufbau_energy <= reference_energy + tolerance) {
        log_(5, "Aufbau cleanup accepted, energy change %e\n",
             (double) (aufbau_energy - reference_energy));
        return true;
      }

      log_(1, "Aufbau cleanup rejected: the relaxed Aufbau state lies %e Eh "
              "above the converged density, whose mixed occupations are "
              "reported instead.\n",
           (double) (aufbau_energy - reference_energy));
      orbital_history_ = saved_history;
      clear_diis_caches_();
      previous_orbital_gradient_ = saved_cg_gradient;
      previous_orbital_direction_ = saved_cg_direction;
      previous_orbital_dofs_ = saved_cg_dofs;
      lbfgs_ = saved_lbfgs;
      return false;
    }

    Tbase particle_number_error() const {
      if(orbital_history_.empty()) return 0;
      const auto occupations = get_orbital_occupations();
      Tbase worst = 0;
      for(Index iparticle = 0;
          iparticle < number_of_blocks_per_particle_type_.size(); iparticle++) {
        const size_t offset = particle_block_offset(iparticle);
        Tbase sum = 0;
        for(size_t iblock = offset;
            iblock < offset + (size_t) number_of_blocks_per_particle_type_(iparticle);
            iblock++)
          sum += occupations[iblock].sum();
        worst = std::max(worst,
                         std::abs(sum - number_of_particles_(iparticle)));
      }
      return worst;
    }

    bool relocating_iterate_ = false;

    struct HistorySnapshot {
      OrbitalHistory<Torb, Tbase> history;
      size_t next_index = 0;
      std::map<size_t, std::vector<Matrix<Torb>>> commutators;
      std::map<std::pair<size_t, size_t>, Tbase> trace_DF;
      std::map<std::pair<size_t, size_t>, Tbase> diis_matrix;
      std::map<std::pair<size_t, size_t>, Tbase> density_diff;
      LBFGSState lbfgs;
      Vector<Tbase> previous_gradient;
      Vector<Tbase> previous_direction;
      std::vector<OrbitalRotation> previous_dofs;
      bool last_oda_collapsed = false;
      Tbase old_energy = 0;
    };

    HistorySnapshot save_history_() const {
      HistorySnapshot snapshot;
      snapshot.history = orbital_history_;
      snapshot.next_index = next_history_index_;
      snapshot.commutators = diis_commutator_cache_;
      snapshot.trace_DF = trace_DF_cache_;
      snapshot.diis_matrix = diis_matrix_cache_;
      snapshot.density_diff = density_diff_cache_;
      snapshot.lbfgs = lbfgs_;
      snapshot.previous_gradient = previous_orbital_gradient_;
      snapshot.previous_direction = previous_orbital_direction_;
      snapshot.previous_dofs = previous_orbital_dofs_;
      snapshot.last_oda_collapsed = last_oda_via_collapsed_;
      snapshot.old_energy = old_energy_;
      return snapshot;
    }

    void restore_history_(const HistorySnapshot & snapshot) {
      orbital_history_ = snapshot.history;
      // Rewinding the index counter puts indices back into circulation,
      // so the cache keyed on them cannot survive the rollback. The
      // snapshot does not carry it: it is derived from entry zero and
      // costs one pseudo-canonicalisation to rebuild, which is cheaper
      // than carrying a copy through every speculative step that is then
      // thrown away.
      next_history_index_ = snapshot.next_index;
      invalidate_pseudo_canon_cache_();
      diis_commutator_cache_ = snapshot.commutators;
      trace_DF_cache_ = snapshot.trace_DF;
      diis_matrix_cache_ = snapshot.diis_matrix;
      density_diff_cache_ = snapshot.density_diff;
      lbfgs_ = snapshot.lbfgs;
      previous_orbital_gradient_ = snapshot.previous_gradient;
      previous_orbital_direction_ = snapshot.previous_direction;
      previous_orbital_dofs_ = snapshot.previous_dofs;
      last_oda_via_collapsed_ = snapshot.last_oda_collapsed;
      old_energy_ = snapshot.old_energy;
    }

    bool kkt_occupation_refinement_(const AllowedMethods & allowed) {
      if(orbital_history_.empty() || frozen_occupations_ || block_counts_fixed_()) {
        log_(5, "KKT refinement: skipped (%s).\n",
             orbital_history_.empty() ? "history empty"
             : frozen_occupations_    ? "occupations frozen"
                                      : "per-block particle counts are fixed");
        return false;
      }
      if(kkt_occupation_refinement_steps_ <= 0) return false;

      // The sweeps below relocate the iterate with
      // initialize_with_orbitals, which restarts the orbital history.
      // Save it, and hand back only the improved iterate as one new
      // entry, so a caller in the middle of an SCF keeps the history
      // it was relying on.
      const HistorySnapshot snapshot = save_history_();
      // The sweeps move the iterate about; that is relocation, not a
      // new calculation, so the Fock counter must keep running.
      struct RelocationGuard {
        bool * flag;
        bool saved;
        ~RelocationGuard() { *flag = saved; }
      } relocation{&relocating_iterate_, relocating_iterate_};
      relocating_iterate_ = true;

      bool improved = false;

      // Curvature carried between sweeps, one record per particle
      // type. The probes below measure the curvature at *fixed*
      // orbitals, but every step is judged after the orbitals have
      // relaxed, and relaxation screens the occupation curvature --
      // the fixed-orbital value is an upper bound on the one that
      // governs the iteration. On a spin-restricted iron atom the two
      // happen to agree and the refinement converges quadratically;
      // on the M = 5 atom the fixed-orbital curvature is about four
      // times too stiff, every Newton step comes out four times too
      // short, and the residual then contracts by a constant 0.758 a
      // sweep -- linear convergence, which runs out of sweeps at 1e-5
      // instead of arriving. Raising the arithmetic does not touch it:
      // the residual is the same in double, in long double and in
      // quadruple precision.
      //
      // The relaxed curvature does not have to be modelled, only
      // read. Each accepted sweep leaves a step dn and, at the head of
      // the next sweep, the orbital energies it produced *after*
      // relaxation, so the secant condition H dn = deps holds for
      // exactly the curvature that governs the iteration. The
      // symmetric rank-one update imposes it while keeping H
      // symmetric, and costs nothing: both halves of the pair are
      // already computed.
      struct SecantRecord {
        std::vector<std::pair<size_t, size_t>> active;
        Matrix<Tbase> H;
        Vector<Tbase> eps_previous;
        Vector<Tbase> step_previous;
        bool has_curvature = false;
        bool has_pair = false;
      };
      std::vector<SecantRecord> secant(number_of_blocks_per_particle_type_.size());

      // Where the refinement started, so that the climb it is allowed
      // is bounded over the whole of it rather than per step.
      const Tbase entry_energy = get_energy();
      DensityMatrix<Torb, Tbase> accepted_density;
      FockBuilderReturn<Torb, Tbase> accepted_fock;
      Tbase trust = kkt_occupation_trust_radius_;
      for(int sweep = 0; sweep < kkt_occupation_refinement_steps_; sweep++) {
        const Tbase sweep_residual = fermi_level_error();
        log_(5, "KKT refinement: sweep %i, residual %e.\n", sweep,
             (double) sweep_residual);
        if(sweep_residual <= kkt_occupation_threshold_) break;

        // Active set: the fractional orbitals, plus any pinned orbital
        // whose energy puts it on the wrong side of the chemical
        // potential.
        bool any_step = false;
        for(Index iparticle = 0;
            iparticle < number_of_blocks_per_particle_type_.size();
            iparticle++) {
          // The state this particle's step starts from, read once per
          // particle. Reading it once per sweep instead pairs every
          // particle after the first with the state as it stood before
          // the sweep began: its trial occupations are built from
          // occupations an earlier particle has already moved, so
          // accepting it discards that particle's step, and rejecting
          // it restores a state from before that step as well. Either
          // way the sweep keeps only its last particle's work, and a
          // rejection can throw away the best iterate the refinement
          // has reached.
          const Tbase residual_before = fermi_level_error();
          Orbitals<Torb> C_pseudo;
          OrbitalEnergies<Tbase> eps;
          auto occupations = get_orbital_occupations();
          pseudo_canonicalise_current_(C_pseudo, eps);
          const Tbase E_before = get_energy();
          const auto state_before = get_solution();

          std::vector<std::pair<size_t, size_t>> active;
          std::vector<Tbase> active_eps;
          std::vector<Tbase> fractional_eps;
          for(const auto & level : order_orbitals_by_energy(eps, iparticle)) {
            const size_t iblock = std::get<1>(level);
            const size_t iorb = std::get<2>(level);
            const Tbase n = occupations[iblock](iorb);
            if(n > occupation_change_threshold_
               && maximum_occupation_(iblock) - n > occupation_change_threshold_)
              fractional_eps.push_back(std::get<0>(level));
          }
          if(fractional_eps.empty()) {
            log_(5, "KKT refinement: particle %i has no fractional"
                    " occupations.\n", (int) iparticle);
            continue;
          }
          Tbase mu = 0;
          for(Tbase e : fractional_eps) mu += e;
          mu /= (Tbase) fractional_eps.size();

          for(const auto & level : order_orbitals_by_energy(eps, iparticle)) {
            const Tbase energy = std::get<0>(level);
            const size_t iblock = std::get<1>(level);
            const size_t iorb = std::get<2>(level);
            const Tbase n = occupations[iblock](iorb);
            const bool is_empty = n <= occupation_change_threshold_;
            const bool is_full =
              maximum_occupation_(iblock) - n <= occupation_change_threshold_;
            const bool wrong_side =
              (is_empty && energy < mu) || (is_full && energy > mu);
            if((!is_empty && !is_full) || wrong_side) {
              active.emplace_back(iblock, iorb);
              active_eps.push_back(energy);
            }
          }
          if(active.size() < 2) {
            log_(5, "KKT refinement: particle %i has %zu active orbitals,"
                    " nothing to transfer between.\n", (int) iparticle,
                 active.size());
            continue;
          }

          // The step is expressed in the occupations themselves,
          // with the particle number carried by an explicit
          // multiplier, rather than as transfers against one chosen
          // active orbital. What we want is the point where every
          // active orbital shares a chemical potential,
          //
          //   eps_k + sum_l H_kl dn_l = mu,   sum_l dn_l = 0,
          //
          // which is the bordered system solved below. Two things
          // follow from writing it this way. mu comes out of the
          // solve instead of being averaged over the fractional
          // orbitals, and taking an orbital out of the active set is
          // the deletion of a row and a column -- which is what makes
          // the bound handling below expressible at all. In the
          // transfer parametrisation the reference orbital appears in
          // every coordinate, so pinning *it* redefines all of them.
          const Index m_active = (Index) active.size();
          Vector<Tbase> eps_active(m_active);
          for(Index k = 0; k < m_active; k++) eps_active(k) = active_eps[k];

          // Curvature from the first derivatives of the orbital
          // energies, H_kl = d eps_k / d n_l.
          //
          // By Janak's theorem this is the same matrix as the second
          // derivative of the energy, but a first difference of eps
          // carries an error of order delta/h where a second
          // difference of the energy carries delta/h^2 -- three
          // orders better at the probe size used here, on a quantity
          // whose corruption at the 1e-9 level is what previously
          // inverted the sign of this curvature. It also costs one
          // probe per active orbital rather than growing with the
          // square of their number.
          //
          // The probe displaces a single occupation and does not
          // conserve the particle number: the derivative wanted is
          // the unconstrained one, and the constraint is imposed by
          // the border. Orbital energies are read as diagonal
          // elements in the *reference* pseudo-canonical basis rather
          // than by re-diagonalising, which keeps the orbital indices
          // meaning the same thing across probes and costs nothing
          // beyond the Fock build.
          const Tbase h = kkt_occupation_probe_;
          auto epsilon_at = [&](const OrbitalOccupations<Tbase> & occ,
                                Vector<Tbase> & out) {
            // The occupations are indexed in the pseudo-canonical basis,
            // which is also the basis the energies are read back in just
            // below, so that is the basis the displaced occupation has
            // to be applied in. Displacing column i of the stored
            // orbitals instead moves a different orbital whenever the
            // two bases are relatively rotated, and the curvature then
            // comes back rank deficient -- every probe returning one
            // energy, a singular Hessian, and a step that drives the
            // residual up rather than down. The two agree at the
            // unperturbed occupations, because this basis only mixes
            // orbitals that share an occupation and the density is
            // invariant under that mixing.
            initialize_with_orbitals(C_pseudo, occ);
            const auto & F = get_fock_matrix();
            out.resize(m_active);
            for(Index k = 0; k < m_active; k++) {
              const size_t b = active[k].first;
              const size_t i = active[k].second;
              out(k) = std::real((C_pseudo[b].adjoint() * F[b]
                                  * C_pseudo[b])(i, i));
            }
          };

          SecantRecord & memory = secant[iparticle];
          const bool same_active = memory.has_curvature
                                   && memory.active == active;
          Matrix<Tbase> H;
          if(same_active) {
            // Carry the curvature and correct it with what the last
            // step actually did. Re-probing here would throw that
            // information away and pay |A|+1 Fock builds to recover
            // the fixed-orbital answer we already know is the wrong
            // one.
            H = memory.H;
            if(memory.has_pair) {
              const Vector<Tbase> y = eps_active - memory.eps_previous;
              const Vector<Tbase> & sstep = memory.step_previous;
              const Vector<Tbase> residual = y - H * sstep;
              const Tbase denominator = residual.dot(sstep);
              // The usual safeguard: the rank-one update is unbounded
              // where the pair says nothing about the curvature along
              // the step, and applying it there is worse than keeping
              // the stale value.
              if(std::abs(denominator)
                   > Tbase(1e-8) * sstep.norm() * residual.norm()) {
                H += (residual * residual.transpose()) / denominator;
                log_(5, "KKT refinement: particle %i curvature updated on the"
                        " secant pair, diagonal now %e (was %e).\n",
                     (int) iparticle, (double) H(0, 0),
                     (double) memory.H(0, 0));
              }
            }
          } else {
            Vector<Tbase> eps_reference;
            epsilon_at(occupations, eps_reference);
            H.resize(m_active, m_active);
            bool curvature_ok = true;
            for(Index l = 0; l < m_active && curvature_ok; l++) {
              const size_t probe_block = active[l].first;
              const Index probe_orbital = active[l].second;
              const Tbase n_l = occupations[probe_block](probe_orbital);
              // Difference away from whichever bound the orbital is
              // against. The active set admits orbitals sitting exactly
              // at full occupancy -- a pinned orbital whose energy puts
              // it on the wrong side of the chemical potential is
              // precisely the case this refinement exists to move -- and
              // a forward difference from there asks the Fock builder
              // for more particles in an orbital than it can hold. A
              // density functional answers that with a NaN.
              Tbase step = h;
              if(n_l + h > maximum_occupation_(probe_block))
                step = -h;
              if(n_l + step < Tbase(0)) {
                // Narrower than the probe in both directions, so there is
                // no displacement that stays physical.
                curvature_ok = false;
                break;
              }
              auto probe = occupations;
              probe[probe_block](probe_orbital) += step;
              Vector<Tbase> eps_probe;
              epsilon_at(probe, eps_probe);
              H.col(l) = (eps_probe - eps_reference) / step;
              if(!H.col(l).allFinite()) curvature_ok = false;
            }
            initialize_with_orbitals(state_before.first, state_before.second);
            if(!curvature_ok) continue;
            H = ((H + H.transpose()) / Tbase(2)).eval();
          }
          memory.active = active;
          memory.H = H;
          memory.has_curvature = true;
          memory.eps_previous = eps_active;
          memory.has_pair = false;

          // Walk the active set. Solving the bordered system gives the
          // step to the point where the active orbitals share a
          // chemical potential; if that step drives an occupation past
          // zero or past its maximum, the model is telling us that
          // orbital belongs at the bound. Take the step as far as the
          // bound, pin the orbital there, and solve again over what is
          // left -- the standard primal active-set walk, which
          // terminates in at most one pass per active orbital.
          //
          // Scaling the whole step back instead, and stopping just
          // short so that nothing ever quite pins, is what this
          // replaces. That kept an orbital the model wanted empty in
          // the active set indefinitely, and left the walk to creep
          // toward a bound it was never allowed to reach.
          std::vector<bool> pinned(m_active, false);
          Vector<Tbase> dn = Vector<Tbase>::Zero(m_active);
          Vector<Tbase> eps_model = eps_active;
          Tbase mu_solved = 0;
          bool have_step = false;
          for(Index round = 0; round < m_active; round++) {
            std::vector<Index> free_idx;
            for(Index k = 0; k < m_active; k++)
              if(!pinned[k]) free_idx.push_back(k);
            const Index nf = (Index) free_idx.size();
            if(nf < 2) break;

            // [ H  -1 ] [ dn ]   [ -eps ]
            // [ 1^T 0 ] [ mu ] = [   0  ]
            Matrix<Tbase> system = Matrix<Tbase>::Zero(nf + 1, nf + 1);
            Vector<Tbase> rhs = Vector<Tbase>::Zero(nf + 1);
            for(Index a = 0; a < nf; a++) {
              for(Index b = 0; b < nf; b++)
                system(a, b) = H(free_idx[a], free_idx[b]);
              system(a, nf) = Tbase(-1);
              system(nf, a) = Tbase(1);
              rhs(a) = -eps_model(free_idx[a]);
            }
            const Vector<Tbase> solution = system.fullPivLu().solve(rhs);
            if(!solution.allFinite()) break;

            Vector<Tbase> direction = Vector<Tbase>::Zero(m_active);
            for(Index a = 0; a < nf; a++) direction(free_idx[a]) = solution(a);
            mu_solved = solution(nf);

            // How far along it before something hits a bound.
            Tbase alpha = 1;
            Index blocking = -1;
            for(Index a = 0; a < nf; a++) {
              const Index k = free_idx[a];
              const Tbase n_k = occupations[active[k].first](active[k].second)
                                + dn(k);
              const Tbase d_k = direction(k);
              Tbase limit = std::numeric_limits<Tbase>::infinity();
              if(d_k > 0)
                limit = (maximum_occupation_(active[k].first) - n_k) / d_k;
              else if(d_k < 0)
                limit = -n_k / d_k;
              if(limit < alpha) {
                alpha = std::max(Tbase(0), limit);
                blocking = k;
              }
            }

            dn += alpha * direction;
            eps_model += alpha * (H * direction);
            have_step = true;
            if(blocking < 0) break;

            pinned[blocking] = true;
            log_(5, "KKT refinement: particle %i pins %s orbital %zu at its"
                    " %s bound; re-solving over the %i that remain.\n",
                 (int) iparticle,
                 block_descriptions_[active[blocking].first].c_str(),
                 active[blocking].second,
                 direction(blocking) > 0 ? "upper" : "lower",
                 (int) (nf - 1));
          }
          if(!have_step || !dn.allFinite()) continue;

          // The trust radius remains as a guard on the model, not on
          // the bounds: those are now handled exactly above.
          Tbase scale = 1;
          const Tbase longest = dn.cwiseAbs().maxCoeff();
          if(longest > trust) scale = trust / longest;
          const Tbase step_length = scale * longest;

          auto trial = occupations;
          for(Index k = 0; k < m_active; k++)
            trial[active[k].first](active[k].second) += scale * dn(k);
          for(size_t b = 0; b < trial.size(); b++)
            for(Index k = 0; k < trial[b].size(); k++)
              trial[b](k) = std::min(maximum_occupation_(b),
                                     std::max(Tbase(0), trial[b](k)));

          // The relaxation here is the expensive part of the sweep, and
          // screening it with the perturbative estimate -- rejecting
          // the step when the estimated relaxed energy rises, which is
          // free because the estimate only re-reads the Fock matrix
          // just built -- does not pay: measured on iron M=0 it
          // changed the Fock count by 331 against 327, inside the
          // spread of two runs of the same code. It fires on one
          // rejection in eight. Most rejections happen where the
          // energy moves by 1e-9 or less, which is below the
          // estimate's own accuracy, so it predicts the wrong sign;
          // and a couple are rejected on the residual, which an energy
          // screen cannot see. The cost lives in the sweeps that are
          // accepted and grinding, not the ones turned away.
          // Same basis as the probes that produced this step: the
          // entries of dn are displacements of pseudo-canonical
          // occupations, so they belong on pseudo-canonical orbitals.
          initialize_with_orbitals(C_pseudo, trial);
          relax_orbitals_at_fixed_occupations_(allowed);
          const Tbase E_after = get_energy();
          const Tbase residual_after = fermi_level_error();
          // Both tests are needed, and neither is comfortable.
          //
          // The residual is first order in the occupation step, the
          // energy second: a step changes the residual by H*dn but the
          // energy only by H*dn^2/2, so the energy signal dies as the
          // *square* of the residual and sinks below the noise floor
          // while the residual is still far above its own. With a
          // curvature of 0.3 and an energy reproducible to about 1e-9
          // the energy carries signal only above a residual of 2e-5,
          // yet it is asked to veto steps at 3e-6; each noise verdict
          // wastes a relaxation or quarters the trust radius, which
          // takes two more sweeps to win back.
          //
          // Dropping the energy test is nonetheless wrong. It lets a
          // spin-restricted iron atom converge two orders further, to
          // 1e-8 in 260 Fock builds rather than 1e-6 in 302, but costs
          // the M = 5 case an order, ending at 1e-5 where the energy
          // test holds it below 1e-6: the residual cannot see which of
          // several stationary points is the lower one, and only the
          // energy can. Nor does a margin split the difference -- any
          // margin wide enough to silence the noise verdicts admits
          // the steps that wander, reproducing those numbers exactly.
          //
          // So accept a move that lowers the residual unless it costs
          // real energy, counting uphill within the convergence
          // threshold as free: insisting on strictly downhill threw
          // away the best step in the run, a residual of 2.9e-6 ->
          // 3.4e-8 refused over a rise of 1e-10. The budget is spent
          // against where the refinement began, not the previous step.
          // A per-step allowance is a per-step licence to drift -- each
          // move stays inside it while the sum walks off, which cost
          // 3e-7 to 7e-7 on the iron atoms, above what their own
          // regression tests permit. Cumulatively it bounds the total
          // climb, and the steps worth having cost around 1e-10.
          if(residual_after < residual_before
             && E_after <= entry_energy + minimum_useful_descent_()) {
            // Double on success, quarter on failure. Tying the radius
            // to the length actually taken instead, so that it
            // contracts with the problem, measured worse on both
            // counts: the residual ended 6 to 50 times higher and
            // there were *more* rejections, not fewer.
            const Tbase grown =
              std::min(kkt_occupation_trust_radius_.get(), trust * Tbase(2));
            log_(5, "KKT occupation refinement: residual %e -> %e,"
                    " energy change %e; trust radius %e -> %e\n",
                 (double) residual_before, (double) residual_after,
                 (double) (E_after - E_before), (double) trust,
                 (double) grown);
            trust = grown;
            improved = true;
            any_step = true;
            // Keep the accepted iterate explicitly. The history is
            // ordered by energy, so an accepted uphill move is not its
            // head, and handing back the head would quietly return the
            // state this step was taken to leave. Right here the
            // history holds only iterates at these occupations -- the
            // step reset it -- so its head is this step's relaxed
            // state and nothing older.
            accepted_density = std::get<0>(orbital_history_[0]);
            accepted_fock = std::get<1>(orbital_history_[0]);
            // The half of the secant pair that the next sweep will
            // complete, once it has read the orbital energies this
            // step's relaxation produced.
            memory.step_previous = scale * dn;
            memory.has_pair = true;
            log_occupation_iterate_("Occupation refinement", sweep,
                                    E_after - E_before);
          } else {
            log_(5, "KKT occupation refinement: step rejected"
                    " (residual %e -> %e, energy change %e); trust radius"
                    " %e -> %e.\n",
                 (double) residual_before, (double) residual_after,
                 (double) (E_after - E_before), (double) trust,
                 (double) (trust / Tbase(4)));
            initialize_with_orbitals(state_before.first, state_before.second);
            // Shrink below the step just rejected, not by a blind
            // factor. The Newton step is usually shorter than the
            // radius, so dividing the radius alone leaves the step
            // unchanged and the next sweep proposes and rejects
            // exactly the same one: the trace showed a step repeated
            // five times over while the radius fell from 5e-3 to
            // 2e-5, some seventy-five Fock builds spent re-deriving a
            // verdict already in hand. Anchoring on the step length
            // guarantees the next proposal differs.
            // A degenerate proposal has no length to anchor on, and
            // dividing it would leave the radius at zero -- after which
            // every later proposal is scaled to zero too, every sweep
            // rebuilds the same empty step, rejects it, and reports
            // progress, and the loop runs to its sweep cap having moved
            // nothing. Keeping the radius where it is and not calling
            // this progress lets the sweep end instead.
            const Tbase shrunk = std::min(trust, step_length) / Tbase(4);
            if(shrunk > 0) {
              trust = shrunk;
              any_step = true;   // a shrunk radius is worth another sweep
            }
          }
        }
        if(!any_step) break;
      }

      // Put the history back, then re-enter the improved iterate as a
      // single new entry. add_entry sorts by energy, so the refined
      // state takes its place at the head if it earned it.
      if(improved) {
        // Hand back the accepted iterate and nothing else. The
        // history is ordered by energy and the iterate is its head,
        // so putting the old entries back files an accepted uphill
        // move behind whichever earlier one it climbed away from --
        // which then becomes the iterate again, and the refinement
        // has been undone by its own bookkeeping. On iron that cost
        // the whole cleanup: the state handed on was a mixture that
        // no longer satisfied converged(), so the caller refused the
        // swap and dropped a gain of 7e-7 Eh along with it.
        orbital_history_.clear();
        clear_diis_caches_();
        add_entry(accepted_density, accepted_fock);
      } else {
        restore_history_(snapshot);
      }
      return improved;
    }

    void log_occupation_iterate_(const char * tag, int step,
                                 Tbase energy_change) {
      if(verbosity_ < 5) return;
      log_(5, "%s step %i: %i Fock evaluations energy % .10f change % e\n",
           tag, step, (int) number_of_fock_evaluations_,
           (double) get_energy(), (double) energy_change);
      log_(5, "Occupations: particle-number error %e, Aufbau error %e,"
              " Fermi-level error %e\n",
           (double) particle_number_error(), (double) aufbau_error(),
           (double) fermi_level_error());
      const auto occupations = get_orbital_occupations();
      const auto occ_idx = occupied_orbitals(occupations);
      for(size_t l = 0; l < occ_idx.size(); l++)
        if(occ_idx[l].size())
          log_stream_(5) << block_descriptions_[l] + " occupations: "
                         << occupations[l].head(occ_idx[l].maxCoeff() + 1).transpose()
                         << std::endl;
      // The orbitals sharing the Fermi level are the ones whose
      // occupations are free, so name them: a fractional occupation is
      // only meaningful against the degeneracy it sits in.
      OrbitalEnergies<Tbase> eps;
      pseudo_canonicalise_current_(eps);
      for(Index iparticle = 0;
          iparticle < number_of_blocks_per_particle_type_.size(); iparticle++) {
        std::ostringstream oss;
        size_t count = 0;
        for(const auto & level : order_orbitals_by_energy(eps, iparticle)) {
          const size_t iblock = std::get<1>(level);
          const size_t iorb = std::get<2>(level);
          const Tbase n = occupations[iblock](iorb);
          if(n <= occupation_change_threshold_) continue;
          if(maximum_occupation_(iblock) - n <= occupation_change_threshold_)
            continue;
          oss << " " << block_descriptions_[iblock] << "#" << iorb
              << " n=" << (double) n << " eps=" << (double) std::get<0>(level);
          count++;
        }
        if(count)
          log_(5, "Fractionally occupied (particle %i):%s\n", (int) iparticle,
               oss.str().c_str());
      }
    }

    Tbase fermi_level_error() const {
      if(orbital_history_.empty() || frozen_occupations_) return 0;

      OrbitalEnergies<Tbase> eps;
      const auto occupations = get_orbital_occupations();
      pseudo_canonicalise_current_(eps);

      Tbase worst = 0;
      auto accumulate_error = [&](const std::vector<Tbase> & fractional,
                                  const std::vector<Tbase> & empty,
                                  const std::vector<Tbase> & full) {
        if(fractional.empty()) {
          // mu is free between the bands; only a crossing is a
          // violation.
          if(!full.empty() && !empty.empty()) {
            const Tbase highest_full =
              *std::max_element(full.begin(), full.end());
            const Tbase lowest_empty =
              *std::min_element(empty.begin(), empty.end());
            worst = std::max(worst,
                             std::max(Tbase(0), highest_full - lowest_empty));
          }
          return;
        }

        Tbase mu = 0;
        for(Tbase e : fractional) mu += e;
        mu /= (Tbase) fractional.size();

        for(Tbase e : fractional) worst = std::max(worst, std::abs(e - mu));
        for(Tbase e : empty) worst = std::max(worst, std::max(Tbase(0), mu - e));
        for(Tbase e : full) worst = std::max(worst, std::max(Tbase(0), e - mu));
      };

      if(block_counts_fixed_()) {
        // Each block has an independent particle-number constraint and
        // therefore its own chemical potential.
        for(size_t iblock = 0; iblock < number_of_blocks_; iblock++) {
          if(empty_block(iblock) || eps[iblock].size() == 0)
            continue;
          std::vector<Tbase> fractional, empty, full;
          for(Index iorb = 0; iorb < eps[iblock].size(); iorb++) {
            const Tbase energy = eps[iblock](iorb);
            const Tbase n = occupations[iblock](iorb);
            if(n <= occupation_change_threshold_)
              empty.push_back(energy);
            else if(maximum_occupation_(iblock) - n <= occupation_change_threshold_)
              full.push_back(energy);
            else
              fractional.push_back(energy);
          }
          accumulate_error(fractional, empty, full);
        }
        return worst;
      }

      for(Index iparticle = 0;
          iparticle < number_of_blocks_per_particle_type_.size(); iparticle++) {
        std::vector<Tbase> fractional, empty, full;
        for(const auto & level : order_orbitals_by_energy(eps, iparticle)) {
          const Tbase energy = std::get<0>(level);
          const size_t iblock = std::get<1>(level);
          const size_t iorb = std::get<2>(level);
          const Tbase n = occupations[iblock](iorb);
          if(n <= occupation_change_threshold_)
            empty.push_back(energy);
          else if(maximum_occupation_(iblock) - n <= occupation_change_threshold_)
            full.push_back(energy);
          else
            fractional.push_back(energy);
        }
        accumulate_error(fractional, empty, full);
      }
      return worst;
    }

    Tbase aufbau_error() const {
      if(orbital_history_.empty() || frozen_occupations_) return 0;

      OrbitalEnergies<Tbase> eps;
      const auto occupations = get_orbital_occupations();
      pseudo_canonicalise_current_(eps);

      Tbase worst = 0;
      if(block_counts_fixed_()) {
        // Measure Aufbau strictly within each block against its pinned
        // particle count so deliberately non-Aufbau block counts are not
        // treated as an occupation error.
        for(size_t iblock = 0; iblock < number_of_blocks_; iblock++) {
          if(empty_block(iblock) || eps[iblock].size() == 0)
            continue;
          const Index n_orb = eps[iblock].size();
          std::vector<Index> order(n_orb);
          std::iota(order.begin(), order.end(), Index(0));
          std::stable_sort(order.begin(), order.end(),
                           [&](Index a, Index b) { return eps[iblock](a) < eps[iblock](b); });

          bool have_fermi = false;
          Tbase eps_fermi = 0;
          Tbase num_left = fixed_number_of_particles_per_block_(iblock);
          const Tbase cap = maximum_occupation_(iblock);
          for(Index iorb : order) {
            const Tbase fill = std::min(cap, num_left);
            if(fill > occupation_change_threshold_) {
              eps_fermi = eps[iblock](iorb);
              have_fermi = true;
            }
            num_left -= fill;
            if(num_left <= 10 * std::numeric_limits<Tbase>::epsilon())
              break;
          }
          if(!have_fermi) {
            for(Index iorb = 0; iorb < n_orb; iorb++)
              worst = std::max(worst, std::abs(occupations[iblock](iorb)));
            continue;
          }
          for(Index iorb = 0; iorb < n_orb; iorb++) {
            const Tbase energy = eps[iblock](iorb);
            if(std::abs(energy - eps_fermi) <= optimal_damping_degeneracy_threshold_)
              continue;  // inside this block's Fermi-level cluster
            const Tbase n = occupations[iblock](iorb);
            worst = std::max(worst, energy > eps_fermi
                                      ? std::abs(n)
                                      : std::abs(cap - n));
          }
        }
        return worst;
      }

      const auto aufbau = update_occupations(eps);

      for(Index iparticle = 0;
          iparticle < number_of_blocks_per_particle_type_.size(); iparticle++) {
        const auto levels = order_orbitals_by_energy(eps, iparticle);
        // Fermi level: the highest energy that Aufbau actually fills.
        bool have_fermi = false;
        Tbase eps_fermi = 0;
        for(const auto & level : levels) {
          const size_t iblock = std::get<1>(level);
          const size_t iorb = std::get<2>(level);
          if(aufbau[iblock](iorb) > occupation_change_threshold_) {
            eps_fermi = std::get<0>(level);
            have_fermi = true;
          }
        }
        if(!have_fermi) continue;

        for(const auto & level : levels) {
          const Tbase energy = std::get<0>(level);
          const size_t iblock = std::get<1>(level);
          const size_t iorb = std::get<2>(level);
          if(std::abs(energy - eps_fermi) <= optimal_damping_degeneracy_threshold_)
            continue;  // inside the Fermi-level cluster; free to be fractional
          const Tbase n = occupations[iblock](iorb);
          worst = std::max(worst, energy > eps_fermi
                                    ? std::abs(n)
                                    : std::abs(maximum_occupation_(iblock) - n));
        }
      }
      return worst;
    }

    Tbase diis_error_norm(size_t ihist=0) const {
      if(ihist>=orbital_history_.size())
        throw std::logic_error("Invalid entry!\n");
      // The natural-orbital projection C^dagger X C is unitary, so its
      // Frobenius / 2 / RMS norm equals that of the cached AO-basis
      // commutator X and can be read straight off diis_error_matrix_element
      // with zero GEMMs. Only non-unitarily-invariant norms (inf, 1) -- or
      // verbosity >= 30, which explicitly dumps the projected error vectors --
      // need diis_error_vector(ihist).
      const std::string & en = error_norm_;
      if(verbosity_ < 30 && (en == "rms" || en == "fro" || en == "2")) {
        const Tbase diag = std::max(Tbase(0), diis_error_matrix_element(ihist, ihist));
        const Index elems_per_entry =
            Eigen::NumTraits<Torb>::IsComplex ? Index{2} : Index{1};
        const auto & orbs0 = std::get<0>(orbital_history_[0]).first;
        if(verbosity_ >= 20) {
          for(size_t iblock = 0; iblock < number_of_blocks_; iblock++) {
            Tbase bnorm = Tbase(0);
            if(!empty_block(iblock)) {
              const Matrix<Torb> & Xb = diis_commutator_cached_(ihist, iblock);
              const Tbase bsq = std::max(
                  Tbase(0), tr_of_adjoint_product_(Xb, Xb));
              if(en == "rms") {
                const Index n_orb = orbs0[iblock].cols();
                const Index belems = elems_per_entry * n_orb * n_orb;
                bnorm = (belems == 0) ? Tbase(0) : std::sqrt(bsq / Tbase(belems));
              } else {
                bnorm = std::sqrt(bsq);
              }
            }
            log_(20, "ihist %i block %i error vector norm %e\n",
                 (int) ihist, (int) iblock, (double) bnorm);
          }
        }
        if(en == "fro" || en == "2")
          return std::sqrt(diag);
        Index total_elements = 0;
        for(size_t iblock = 0; iblock < number_of_blocks_; iblock++) {
          if(empty_block(iblock))
            continue;
          const Index n_orb = orbs0[iblock].cols();
          total_elements += elems_per_entry * n_orb * n_orb;
        }
        if(total_elements == 0)
          return Tbase(0);
        return std::sqrt(diag / Tbase(total_elements));
      }
      return norm(diis_error_vector(ihist));
    }

    bool converged() const {
        // Nothing has been iterated yet, so trivially not converged.
        // Guarding here rather than at every call site (including
        // print_settings) keeps the diagnostic safe to query at any
        // point in the solver's lifetime.
        if(orbital_history_.empty())
            return false;
        if(callback_convergence_function_) {

            // Data to pass to callback function
            std::map<std::string, std::any> callback_data;
            callback_data["dE"] = get_energy() - old_energy_;
            callback_data["diis_error"] = diis_error_norm();

            return callback_convergence_function_(callback_data);
        } else {
            return diis_error_norm() <= effective_convergence_threshold_();
        }
    }

    bool occupations_converged() const {
        if(aufbau_convergence_threshold_ < Tbase(0)) return true;
        return aufbau_error() <= aufbau_convergence_threshold_;
    }

    void run() {
      // Dump the current settings once at the top of run() so a
      // verbosity 10 trace records exactly what the solver was
      // configured with. Route through log_stream_ so the message
      // ends up on the caller's log sink instead of unconditionally
      // on stdout, and skip the (non-trivial) catalog walk when the
      // gate is closed.
      if(auto ls = log_stream_(10); ls.enabled())
        print_settings(ls.stream());

      AllowedMethods allowed = parse_method_string(methods_);
      if(frozen_occupations_)
        allowed.oda = false;  // occupations are pinned; ODA cannot move them

      // Freeze the roundoff noise floor of the DIIS residual from the
      // initial Fock. The basis conditioning is dominated by the
      // one-electron part so this barely moves during the run.
      noise_floor_ = compute_noise_floor();
      if(verbosity_ > 0 && noise_safety_factor_ > 0 &&
         convergence_threshold_ < noise_safety_factor_ * noise_floor_) {
        log_(1, "Warning: convergence threshold %e is below %g x arithmetic "
               "noise floor %e Eh (epsilon=%e); clamping effective "
               "threshold to %e.\n",
               (double) convergence_threshold_.get(),
               (double) noise_safety_factor_.get(),
               (double) noise_floor_.get(),
               (double) std::numeric_limits<Tbase>::epsilon(),
               (double) (noise_safety_factor_ * noise_floor_));
      }

      enum class StepKind { DIIS, ODA, OrbitalRotation };

      // Initial state: prefer DIIS, then ODA, then the orbital-rotation
      // step (CG or LBFGS). The chosen state is guaranteed to be
      // allowed by the parser above.
      StepKind state = allowed.diis ? StepKind::DIIS
                     : allowed.oda  ? StepKind::ODA
                                    : StepKind::OrbitalRotation;

      auto pick_next = [&allowed](
          std::initializer_list<StepKind> preferences, StepKind fallback) {
        for(auto k : preferences) {
          if((k == StepKind::DIIS && allowed.diis) ||
             (k == StepKind::ODA  && allowed.oda)  ||
             (k == StepKind::OrbitalRotation && allowed.orbital_rotation()))
            return k;
        }
        return fallback;
      };

      old_energy_ = Tbase(0);
      int failed_iterations = 0;
      // Whether the "gradient converged, occupations have not" notice
      // has already been given at full volume this run.
      bool occupations_blocked_reported = false;
      // Whether the loop was left because every method had failed, as
      // opposed to running out of iterations.
      bool stopped_on_stall = false;
      // Number of orbital-rotation steps still owed by the current ODA -> orbital-rotation burst,
      // budgeted by orbital_rotation_steps_after_oda_ at the ODA transition.
      size_t orbital_rotation_steps_remaining = 0;

      // Burst-watch state: snapshot of the pseudo-canonical orbitals,
      // canonical-orbital energies, and equal-occupation sub-block
      // partition captured at the start of each ODA -> orbital-rotation
      // burst. After every rotation step the new pseudo-canonical
      // energies are compared against this snapshot to detect events
      // the rotation step itself cannot see: (i) a sign flip of
      // eps_i - eps_j for two differently-occupied orbitals (level
      // crossing across an occupation boundary), or (ii) an orbital
      // that has lost majority overlap with its initial equal-
      // occupation sub-block (qualitative change of orbital
      // character). Either trip ends the burst and hands control back
      // through the {DIIS, ODA} preference list so occupations can be
      // re-evaluated.
      Orbitals<Torb> burst_C_pseudo;
      OrbitalEnergies<Tbase> burst_eps;
      OrbitalOccupations<Tbase> burst_occ;
      // Per block: list of (i, j, eps_i - eps_j at burst start) for
      // every differently-occupied (i, j) pair, i < j. A pair trips
      // tripwire 1 when |delta_t - delta_0| exceeds
      // optimal_damping_degeneracy_threshold_, i.e. the gap has moved
      // by more than the energy window ODA uses to cluster orbitals.
      std::vector<std::vector<std::tuple<Index, Index, Tbase>>>
        burst_diff_occ_pairs;
      // Per block: index map orbital -> equal-occupation sub-block id
      // at burst start. Two orbitals share an id iff their occupations
      // differ by less than occupation_change_threshold_.
      std::vector<IndexVector> burst_subblock_id;
      // Minimum allowed sub-block-span overlap; falling below this for
      // any orbital ends the burst.
      const Tbase burst_subblock_overlap_floor = Tbase(0.8);

      auto init_burst_watch = [&]() {
        burst_occ = get_orbital_occupations();
        pseudo_canonicalise_current_(burst_C_pseudo, burst_eps);
        size_t nblk = burst_C_pseudo.size();
        burst_diff_occ_pairs.assign(nblk, {});
        burst_subblock_id.assign(nblk, IndexVector());
        for(size_t b = 0; b < nblk; b++) {
          if(burst_eps[b].size() == 0) continue;
          Index n_b = burst_eps[b].size();
          burst_subblock_id[b] = IndexVector::Zero(n_b);
          // Build sub-block ids by single-pass grouping on occupation.
          std::vector<bool> used(n_b, false);
          Index next_id = 0;
          for(Index i = 0; i < n_b; i++) {
            if(used[i]) continue;
            burst_subblock_id[b](i) = next_id;
            used[i] = true;
            for(Index j = i + 1; j < n_b; j++)
              if(!used[j] &&
                 std::abs(burst_occ[b](i) - burst_occ[b](j)) < occupation_change_threshold_) {
                burst_subblock_id[b](j) = next_id;
                used[j] = true;
              }
            next_id++;
          }
          // Differently-occupied pairs.
          for(Index i = 0; i < n_b; i++)
            for(Index j = i + 1; j < n_b; j++)
              if(burst_subblock_id[b](i) != burst_subblock_id[b](j)) {
                Tbase delta0 = burst_eps[b](i) - burst_eps[b](j);
                burst_diff_occ_pairs[b].emplace_back(i, j, delta0);
              }
        }
      };

      auto burst_watch_tripped = [&]() -> bool {
        if(burst_C_pseudo.empty()) return false;
        const auto occ_now = get_orbital_occupations();
        // Reuse the cached pseudo-canonicalisation only when the occupations
        // are bit-for-bit identical to burst_occ (which holds throughout any
        // fixed-occupation orbital-rotation burst). A looser per-element
        // tolerance could miss a pairwise difference crossing
        // occupation_change_threshold_ and split an equal-occupation group.
        bool same_occ = (occ_now.size() == burst_occ.size());
        for(size_t b = 0; same_occ && b < occ_now.size(); b++) {
          if(occ_now[b].size() != burst_occ[b].size() || occ_now[b] != burst_occ[b])
            same_occ = false;
        }
        Orbitals<Torb> C_pseudo_now;
        OrbitalEnergies<Tbase> eps_now;
        if(same_occ) {
          pseudo_canonicalise_current_(C_pseudo_now, eps_now);
        } else {
          const auto C_now = get_orbitals();
          const auto F_now = get_fock_matrix();
          pseudo_canonicalise_(C_now, F_now, burst_occ, C_pseudo_now, eps_now);
        }

        // Tripwire 1: any differently-occupied pair's canonical-energy
        // gap has moved by more than ODA's degeneracy threshold.
        for(size_t b = 0; b < burst_diff_occ_pairs.size(); b++) {
          for(const auto & p : burst_diff_occ_pairs[b]) {
            Index i = std::get<0>(p);
            Index j = std::get<1>(p);
            Tbase delta0 = std::get<2>(p);
            Tbase deltat = eps_now[b](i) - eps_now[b](j);
            if(std::abs(deltat - delta0) > optimal_damping_degeneracy_threshold_) {
              log_(5, "Burst exit: block %zu orbitals %u, %u have a "
                     "canonical-energy gap shift %+e Eh (> threshold %e Eh).\n",
                     b, (unsigned) i, (unsigned) j,
                     (double) (deltat - delta0), (double) (optimal_damping_degeneracy_threshold_.get()));
              return true;
            }
          }
        }

        // Tripwire 2: any orbital has lost majority overlap with its
        // initial equal-occupation sub-block.
        for(size_t b = 0; b < burst_C_pseudo.size(); b++) {
          if(burst_C_pseudo[b].cols() == 0) continue;
          Matrix<Torb> ovl = C_pseudo_now[b].adjoint() * burst_C_pseudo[b];
          Index n_b = burst_C_pseudo[b].cols();
          for(Index i = 0; i < n_b; i++) {
            Index sid = burst_subblock_id[b](i);
            Tbase span_w = 0;
            for(Index j = 0; j < n_b; j++)
              if(burst_subblock_id[b](j) == sid)
                span_w += std::norm(ovl(i, j));
            if(span_w < burst_subblock_overlap_floor) {
              log_(5, "Burst exit: block %zu orbital %u has sub-block "
                     "overlap %.3f < %.3f.\n",
                     b, (unsigned) i, (double) (span_w), (double) (burst_subblock_overlap_floor));
              return true;
            }
          }
        }
        return false;
      };

      auto clear_burst_watch = [&]() {
        burst_C_pseudo.clear();
        burst_eps.clear();
        burst_occ.clear();
        burst_diff_occ_pairs.clear();
        burst_subblock_id.clear();
      };
      // For termination when DIIS is not in the allowed set: track
      // whether ODA / CG have failed since the most recent successful
      // step. The loop exits when every allowed non-DIIS method has
      // failed in succession.
      bool oda_failed = false, rotation_failed = false;
      // Iterations the stall rescue gave back. The rescue restarts from
      // a better history entry instead of taking a step, so the
      // iteration it spends buys no SCF progress; charging the caller
      // for it would let a rescue on the last iteration end the run on
      // an entry whose convergence was never judged. Capped so that
      // ``maximum_iterations`` still bounds the work: a rescue needs a
      // history of more than one entry, and leaves one behind, so it
      // cannot fire again until a step has added one.
      size_t rescue_iterations = 0;
      const size_t maximum_rescue_iterations = 2;
      for(size_t iteration=1;
          iteration <= maximum_iterations_ + rescue_iterations; iteration++) {
        // Compute DIIS error
        Tbase diis_error = diis_error_norm();
        Tbase diis_max_error = diis_error_vector(0).template lpNorm<Eigen::Infinity>();
        Tbase dE = get_energy() - old_energy_;

        // Data to pass to callback function
        std::map<std::string, std::any> callback_data;
        callback_data["iter"] = iteration;
        callback_data["nfock"] = number_of_fock_evaluations_;
        callback_data["E"] = get_energy();
        callback_data["dE"] = get_energy() - old_energy_;
        callback_data["diis_error"] = diis_error;
        callback_data["diis_max_error"] = diis_max_error;

        log_(5, "\n\n");
        log_(1, "Iteration %i: %i Fock evaluations energy % .10f change % e DIIS error vector %s norm %e\n", (int) iteration, (int) number_of_fock_evaluations_, (double) (get_energy()), (double) (dE), error_norm_.get().c_str(), (double) (diis_error));
        log_(5, "History size %i\n",(int) orbital_history_.size());
        if(verbosity_>=5)
          log_(5, "Occupations: particle-number error %e, Aufbau error %e,"
                  " Fermi-level error %e\n",
               (double) (particle_number_error()), (double) (aufbau_error()),
               (double) (fermi_level_error()));
        if(verbosity_>=5) {
          const auto occupations = get_orbital_occupations();
          auto occ_idx(occupied_orbitals(occupations));
          for(size_t l=0;l<occ_idx.size();l++) {
            if(occ_idx[l].size())
              log_stream_(5) << block_descriptions_[l] + " occupations: " << occupations[l].head(occ_idx[l].maxCoeff()+1).transpose() << std::endl;
          }
        }
        if(converged()) {
          // When the collapsed skeleton set has been driving descent
          // for this SCF run, run one full-skeleton ODA step to
          // confirm the reduced fixed point is also stationary in
          // the full skeleton set. Skip the check when the last ODA
          // step already used the full skeletons (nothing new to
          // verify) or when ODA is disallowed. Sub-noise energy
          // drops are rejected on the same tolerance the trust-
          // region refit loop uses -- otherwise a "descent" of a few
          // times machine epsilon per iteration keeps the SCF
          // spinning at the arithmetic floor.
          if(allowed.oda && last_oda_via_collapsed_) {
            const Tbase E_before = get_energy();
            const bool descended = optimal_damping_step(/*force_full=*/true);
            const Tbase actual_descent = E_before - get_energy();
            const Tbase min_useful_descent = minimum_useful_descent_();
            if(descended && actual_descent > min_useful_descent) {
              log_(5, "Full-skeleton ODA found a %e Eh descent after "
                      "convergence; resuming SCF.\n", (double) (actual_descent));
              // Same post-ODA transition preference the state
              // machine uses after a normal ODA step: relax at the
              // new occupations before revisiting DIIS.
              state = pick_next({StepKind::OrbitalRotation, StepKind::DIIS},
                                StepKind::ODA);
              continue;
            }
            if(descended)
              log_(5, "Full-skeleton ODA descent %e below noise threshold %e; "
                      "treating as converged.\n",
                      (double) (actual_descent), (double) (min_useful_descent));
          }
          // The iterate is a mixed density, whose natural occupations
          // are only Aufbau up to the residual mixing. Report the
          // Aufbau filling of the converged Fock matrix instead, when
          // it does not cost energy.
          const bool cleanup_adopted =
            aufbau_cleanup_step(allowed, /*must_stay_converged=*/true);

          // Occupation space is judged after the cleanup, never
          // before: the cleanup is the step that puts the occupations
          // right, so testing ahead of it would block on an error
          // nothing has yet been able to fix.
          //
          // A cleanup that ran and was refused is the end of the road:
          // the same attempt would be made and refused on every
          // further pass, so blocking on the occupations would spin to
          // maximum_iterations. Report what is being
          // handed back and stop.
          if(!cleanup_adopted && !occupations_converged())
            log_(0, "Warning: converged occupations carry %e outside the "
                    "Fermi-level window, above the %e threshold, and the "
                    "Aufbau cleanup did not improve on them.\n",
                 (double) (aufbau_error()),
                 (double) (aufbau_convergence_threshold_.get()));

          if(cleanup_adopted && !occupations_converged()) {
            // Said once at the volume of the iteration line, then
            // demoted, so the extra iterations read as a stated
            // reason rather than as a stall.
            log_(occupations_blocked_reported ? 5 : 1,
                 "Orbital gradient converged, but %e of occupation sits "
                 "outside the Fermi-level window (threshold %e); "
                 "continuing.\n",
                 (double) (aufbau_error()),
                 (double) (aufbau_convergence_threshold_.get()));
            occupations_blocked_reported = true;
            // Occupations are ODA's business, so hand it the next step
            // when it is available.
            state = pick_next({StepKind::ODA, StepKind::OrbitalRotation},
                              StepKind::DIIS);
            continue;
          }

          // Say which it is. The cleanup is adopted on the energy and
          // does not consult the gradient, so it can settle the
          // occupations at the cost of the criterion that was met
          // before it ran. Announcing convergence regardless would
          // leave the caller holding a state its own converged()
          // denies, a contradiction the driver sees as an SCF that
          // both converged and did not.
          //
          // Refusing the swap instead is the worse trade, measured:
          // it is what makes the spin-restricted atom report
          // occupations 0.13 outside the Fermi-level window as
          // converged. The settled occupations are worth having; the
          // claim about the gradient is what gives.
          if(converged()) {
            log_(1, "Converged to energy % .10f!\n", (double) (get_energy()));
          } else {
            log_(1, "Settled at energy % .10f. The occupation cleanup left"
                    " the gradient at %e, against a threshold of %e: the"
                    " repair costs about g^2/2H, below what the Fock builder"
                    " resolves, so it cannot be recovered by a line"
                    " search.\n",
                 (double) get_energy(), (double) diis_error_norm(),
                 (double) effective_convergence_threshold_());
          }

          // Print out info
          callback_data["step"] = std::string("Converged");
          if(callback_function_)
            callback_function_(callback_data);
          break;
        }

        // Pre-step transition: bail out of DIIS if it is stalling or
        // the DIIS error is so large that A/EDIIS can't be trusted.
        // Only meaningful when at least one non-DIIS method is allowed.
        if(state == StepKind::DIIS && (allowed.oda || allowed.orbital_rotation())) {
          bool stalled =
            (diis_max_error >= optimal_damping_threshold_) ||
            (failed_iterations >= oda_restart_steps_);
          if(stalled) {
            StepKind next = pick_next({StepKind::ODA, StepKind::OrbitalRotation}, StepKind::DIIS);
            if(next != state) {
              if(verbosity_>=5) {
                const char * nname = next == StepKind::ODA ? "ODA"
                                   : orbital_rotation_token_(allowed);
                if(diis_max_error >= optimal_damping_threshold_)
                  log_(5, "Switching DIIS -> %s: DIIS max error %e exceeds threshold %e\n",
                         nname, (double) (diis_max_error), (double) (optimal_damping_threshold_.get()));
                else
                  log_(5, "Switching DIIS -> %s: %i consecutive failed DIIS iterations\n",
                         nname, failed_iterations);
              }
              state = next;
            }
          }
        }

        old_energy_ = get_energy();

        if(state == StepKind::ODA) {
          log_(5, "Optimal damping step\n");
          callback_data["step"] = std::string("ODA");
          if(callback_function_)
            callback_function_(callback_data);
          bool oda_ok = optimal_damping_step();
          // Size the orbital-rotation burst: explicit orbital_rotation_steps_after_oda_ if the
          // user has set it, otherwise the count of orbital-rotation
          // DOFs at the new iterate that live inside a degenerate
          // group (sum_p sum_b sum_g N_g (K_g - N_g) at a polytope
          // vertex; up to K_g (K_g - 1)/2 at an interior point). One
          // orbital-rotation step is taken as a floor so a trivial polytope still
          // gets at least the Roothaan relaxation pass after each
          // ODA call.
          size_t orbital_rotation_burst = orbital_rotation_steps_after_oda_ > 0
                              ? orbital_rotation_steps_after_oda_
                              : std::max<size_t>(last_active_rotation_count_, 1);
          if(oda_ok) {
            failed_iterations = 0;
            oda_failed = rotation_failed = false;
            if(has_integer_occupations()) {
              // Polytope optimum sits on a vertex; hand back to DIIS
              // if available, else fall through the preference list.
              state = pick_next({StepKind::DIIS, StepKind::OrbitalRotation}, StepKind::ODA);
            } else {
              // Fractional polytope-interior optimum; relax the orbital
              // rotations (CG or L-BFGS) before DIIS gets its turn.
              state = pick_next({StepKind::OrbitalRotation, StepKind::DIIS}, StepKind::ODA);
            }
            orbital_rotation_steps_remaining = (state == StepKind::OrbitalRotation) ? orbital_rotation_burst : 0;
          } else {
            // Polytope minimum says we can't descend in occupation
            // space; try orbital rotations next, or DIIS if the
            // orbital-rotation branch isn't allowed.
            oda_failed = true;
            state = pick_next({StepKind::OrbitalRotation, StepKind::DIIS}, StepKind::ODA);
            orbital_rotation_steps_remaining = (state == StepKind::OrbitalRotation) ? orbital_rotation_burst : 0;
          }
          if(state == StepKind::OrbitalRotation && orbital_rotation_steps_remaining > 1)
            init_burst_watch();
          else
            clear_burst_watch();
        } else if(state == StepKind::OrbitalRotation) {
          // CG vs L-BFGS vs ARH: exactly one of the three is enabled,
          // the parser having rejected a request for more than one.
          log_(5, "%s step (%i remaining in burst)\n",
               orbital_rotation_name_(allowed),
               (int) orbital_rotation_steps_remaining);
          callback_data["step"] = std::string(orbital_rotation_token_(allowed));
          if(callback_function_)
            callback_function_(callback_data);
          bool rotation_ok = orbital_rotation_step_(allowed);
          if(rotation_ok) {
            failed_iterations = 0;
            oda_failed = rotation_failed = false;
          } else {
            rotation_failed = true;
          }
          if(orbital_rotation_steps_remaining > 0)
            orbital_rotation_steps_remaining--;
          // Stay in the orbital-rotation state only if we still owe
          // steps from the last ODA AND the line search just succeeded
          // AND the burst-watch has not flagged a level crossing or
          // qualitative orbital change. A failed line search means
          // there is no more descent in the orbital-rotation subspace
          // at the current occupations, and the next step would just
          // fail too; a tripped watch means the occupations themselves
          // are no longer the right Aufbau filling and ODA must be
          // re-consulted. In either case hand back through the
          // preference list (DIIS first, then ODA).
          bool burst_tripped =
            (orbital_rotation_steps_remaining > 0 && rotation_ok)
              ? burst_watch_tripped()
              : false;
          if(orbital_rotation_steps_remaining > 0 && rotation_ok && !burst_tripped) {
            state = StepKind::OrbitalRotation;
          } else {
            orbital_rotation_steps_remaining = 0;
            clear_burst_watch();
            state = pick_next({StepKind::DIIS, StepKind::ODA}, StepKind::OrbitalRotation);
          }
        } else {
          // DIIS step. Compute mixing factor (Garza and Scuseria, 2012).
          Tbase aediis_coeff;
          if(diis_error < diis_threshold_) {
            aediis_coeff = Tbase(0);
          } else if(diis_error < diis_epsilon_) {
            aediis_coeff = (diis_error-diis_threshold_)/(diis_epsilon_-diis_threshold_);
          } else {
            aediis_coeff = Tbase(1);
          }
          Vector<Tbase> weights;
          std::string step;
          std::tie(weights, step) = minimal_error_sampling_algorithm_weights(aediis_coeff);
          log_(5, "%s step\n",step.c_str());
          log_stream_(10) << "Extrapolation weights: " << weights.transpose() << std::endl;

          callback_data["step"] = step;
          if(callback_function_)
            callback_function_(callback_data);

          if(!attempt_extrapolation(weights)) {
            log_(10, "Warning: did not go down in energy!\n");
            failed_iterations++;
          } else {
            failed_iterations=0;
            oda_failed = rotation_failed = false;
            // The extrapolation moved the iterate, so the recorded
            // rotation trajectory no longer leads to it.
            clear_orbital_rotation_history_();
          }
          // Stay in DIIS; the pre-step check at the top of the next
          // iteration will move us to ODA / CG if DIIS keeps stalling.
          state = StepKind::DIIS;
        }

        // Early termination: if DIIS is not in the allowed set, exit
        // as soon as every allowed non-DIIS method has failed since
        // the last successful step. With DIIS available, DIIS keeps
        // retrying until ``maximum_iterations_`` and the loop never
        // exits early.
        if(!allowed.diis) {
          bool all_failed =
            (!allowed.oda || oda_failed) &&
            (!allowed.orbital_rotation() || rotation_failed);
          if(all_failed) {
            // Before giving up, stand on the best iterate computed
            // rather than the cheapest one to reach for.
            //
            // The history is ordered by energy and the iterate is its
            // head, but convergence is judged on the gradient, and the
            // two part company exactly here: the step stalls because
            // the energy has gone flat to the arithmetic, and among
            // iterates whose energies are then indistinguishable the
            // gradients still differ. A spin-restricted La+ cation
            // with PBE stalls at a head gradient of 1.06e-6 against a
            // threshold of 1e-6 while holding an entry at 9.6e-7 --
            // converged, computed, and passed over because it costs a
            // fraction of a microhartree.
            //
            // Choosing among entries already in hand, and only when
            // the walk has stopped anyway, so nothing that still had
            // somewhere to go is affected.
            if(orbital_history_.size() > 1) {
              size_t best_index = 0;
              Tbase best_gradient = diis_error_norm();
              for(size_t ihist = 1; ihist < orbital_history_.size(); ihist++) {
                const Tbase gradient = diis_error_norm(ihist);
                if(gradient < best_gradient) {
                  best_gradient = gradient;
                  best_index = ihist;
                }
              }
              if(best_index != 0) {
                log_(1, "Stalled at a gradient of %e, but history entry %zu"
                        " stands at %e; taking that one.\n",
                     (double) diis_error, best_index, (double) best_gradient);
                const auto density = std::get<0>(orbital_history_[best_index]);
                const auto fock = std::get<1>(orbital_history_[best_index]);
                orbital_history_.clear();
                clear_diis_caches_();
                add_entry(density, fock);
                diis_error = best_gradient;

                // The entry taken may be a converged one. Reporting
                // failure then would throw away the answer the solver
                // is standing on: measured on a spin-unrestricted La+
                // cation with PBE, the rescue adopted an entry at
                // 4.9e-7 against a threshold of 1e-6 and then
                // announced that every method had failed. Hand it back
                // to the loop so the convergence path judges it on the
                // same terms as any other iterate -- cleanup,
                // occupations and all.
                //
                // This terminates. The rescue leaves a one-entry
                // history, so it cannot fire again until the steps
                // have added entries, and adding one means they made
                // progress; if they fail again from here there is
                // nothing better to find and the report below stands.
                if(converged()) {
                  log_(1, "The entry taken is converged; resuming.\n");
                  // The methods failed against the iterate the rescue
                  // just replaced, so their verdicts say nothing about
                  // the one it put there.
                  oda_failed = rotation_failed = false;
                  if(rescue_iterations < maximum_rescue_iterations)
                    rescue_iterations++;
                  continue;
                }
              }
            }
            log_(1, "All allowed SCF methods failed at iteration %i; stopping with DIIS error vector %s norm %e.\n",
                   (int) iteration, error_norm_.get().c_str(), (double) (diis_error));
            stopped_on_stall = true;
            callback_data["step"] = std::string("Stalled");
            if(callback_function_)
              callback_function_(callback_data);
            break;
          }
        }
        cleanup();
      }

      // A run that stalled a few percent above the threshold is not
      // meaningfully different from one that reached it, and without
      // this the two would hand back utterly different things: an
      // Aufbau occupation vector from the converged exit, the raw mixed
      // density with its whole Rydberg tail from the stalled one. The
      // step is adopted only if it does not raise the energy, so it
      // cannot make the reported answer worse.
      //
      // Running out of iterations is a different matter. There the
      // caller asked for a bounded amount of work, and the iterate is
      // wherever the SCF happened to be rather than near a fixed point,
      // so the cleanup's relaxation would be a full orbital
      // optimisation outside the SCF's own convergence control -- easily
      // more work than the iterations that were asked for.
      // ``maximum_iterations`` should mean what it says.
      // Gated on the stall, not on having failed: standing on the
      // best-gradient iterate can leave the run converged after all,
      // and the occupations still want settling either way. The guard
      // is set to whatever we are now claiming, so an accepted swap
      // cannot cost a convergence just recovered.
      if(stopped_on_stall)
        aufbau_cleanup_step(allowed, /*must_stay_converged=*/converged());
    }

    DensityMatrix<Torb, Tbase> get_solution(size_t ihist=0) const {
      return std::get<0>(orbital_history_[ihist]);
    }

    Orbitals<Torb> get_orbitals(size_t ihist=0) const {
      return std::get<0>(orbital_history_[ihist]).first;
    }

    OrbitalOccupations<Tbase> get_orbital_occupations(size_t ihist=0) const {
      return std::get<0>(orbital_history_[ihist]).second;
    }

    FockBuilderReturn<Torb, Tbase> get_fock_build(size_t ihist=0) const {
      return std::get<1>(orbital_history_[ihist]);
    }

    FockMatrix<Torb> get_fock_matrix(size_t ihist=0) const {
      return std::get<1>(orbital_history_[ihist]).second;
    }


    void brute_force_search_for_lowest_configuration() {
      // There has to be something to search from. run() cannot make a
      // solution out of nothing: it reads the current iterate out of
      // entry zero, starting with the Fock matrix its noise floor is
      // measured from, so calling it on an empty history reads past the
      // end rather than filling it.
      if(orbital_history_.empty())
        throw std::logic_error("Trying to search for the lowest configuration without an initial guess!\n");

      // Make sure the solution we have is converged.
      if(diis_error_norm() >= diis_threshold_)
        run();

      // Get the reference orbitals and orbital occupations
      auto reference_solution = orbital_history_[0];
      auto reference_orbitals = get_orbitals();
      auto reference_occupations = get_orbital_occupations();
      auto reference_energy = get_energy();
      auto reference_fock = get_fock_matrix();

      // We also need the orbital energies below
      auto diagonalized_fock = compute_orbitals(reference_fock);
      const auto & orbital_energies = diagonalized_fock.second;

      // The brute-force search sweeps occupations, so it must thaw
      // and silence for the duration -- save the caller's settings and
      // restore them on return through the RAII guard.
      struct SettingsGuard {
        Setting<int> * verb; int old_verb;
        Setting<int> * frozen; int old_frozen;
        ~SettingsGuard() { *verb = old_verb; *frozen = old_frozen; }
      };
      SettingsGuard guard{&verbosity_, verbosity_,
                          &frozen_occupations_, frozen_occupations_};
      verbosity_ = 0;
      frozen_occupations_ = 0;
      while(true) {
        // Count the number of particles in each block
        Vector<Tbase> number_of_particles_per_block = Vector<Tbase>::Zero(number_of_blocks_);
        for(Index iblock=0; iblock<number_of_particles_per_block.size(); iblock++) {
          if(empty_block(iblock))
            continue;
          number_of_particles_per_block[iblock] = reference_occupations[iblock].sum();
        }
        log_stream_(0) << "Number of particles per block: " << number_of_particles_per_block.transpose() << std::endl;

        // List of occupations and resulting energies
        std::vector<std::pair<Vector<Tbase>,Tbase>> list_of_energies;

        // Loop over particle types. We have a double loop, since finding the lowest state in UHF probably requires this
        for(Index iparticle=0; iparticle<number_of_blocks_per_particle_type_.size(); iparticle++) {
          size_t iblock_start = particle_block_offset(iparticle);
          size_t iblock_end = iblock_start + number_of_blocks_per_particle_type_(iparticle);

          // One-particle moves
          for(size_t iblock_source = iblock_start; iblock_source < iblock_end; iblock_source++)
            for(size_t iblock_target = iblock_start; iblock_target < iblock_end; iblock_target++) {
              if(iblock_source == iblock_target)
                continue;

              // Maximum number to move
              Tbase num_i_source = number_of_particles_per_block[iblock_source];
              Tbase i_target_capacity = reference_occupations[iblock_target].size()*maximum_occupation_[iblock_target];
              Tbase i_target_capacity_left = i_target_capacity - reference_occupations[iblock_target].sum();
              int num_i_max = std::ceil(std::min(num_i_source, i_target_capacity_left));
              num_i_max = std::min(num_i_max, (int) std::round(std::min(maximum_occupation_[iblock_source], maximum_occupation_[iblock_target])));

              // Generate trials by moving particles
              for(int imove=1; imove<=num_i_max; imove++) {
                // Modify the occupations
                auto trial_number(number_of_particles_per_block);
                Tbase i_moved = std::min((Tbase) imove, trial_number(iblock_source));
                trial_number(iblock_source) -= i_moved;
                trial_number(iblock_target) += i_moved;

                if(trial_number(iblock_source) < Tbase(0) or trial_number(iblock_target) > i_target_capacity)
                  continue;

                fixed_number_of_particles_per_block_ = trial_number;

                log_(0, "isource = %i itarget = %i imoved = %f\n", (int)iblock_source, (int)iblock_target, (double) (i_moved));
                log_stream_(0) << "trial number of particles: " << trial_number.transpose() << std::endl;
                log_flush_();

                // Determine full orbital occupations from the specified data. Because we've fixed the number of particles in each block, it doesn't matter that the orbital energies aren't correct
                auto trial_occupations = update_occupations(orbital_energies);
                initialize_with_orbitals(reference_orbitals, trial_occupations);
                try {
                  run();
                } catch(...) {};
                // Add the result to the list
                list_of_energies.push_back(std::make_pair(trial_number, get_energy()));
                // Reset the restriction
                Vector<Tbase> dummy;
                fixed_number_of_particles_per_block_ = dummy;
              }
            }

          for(Index jparticle=0; jparticle<=iparticle; jparticle++) {
            size_t jblock_start = particle_block_offset(jparticle);
            size_t jblock_end = jblock_start + number_of_blocks_per_particle_type_(jparticle);

            // Loop over blocks of particles
            for(size_t iblock_source = iblock_start; iblock_source < iblock_end; iblock_source++)
              for(size_t iblock_target = iblock_start; iblock_target < iblock_end; iblock_target++) {

                bool same_particle = (iparticle == jparticle);
                size_t jblock_source_end = same_particle ? iblock_source+1 : jblock_end;
                size_t jblock_target_end = same_particle ? iblock_target+1 : jblock_end;
                log_(0, "iparticle= %i jparticle= %i isource=%i itarget=%i\n",(int)iparticle,(int)jparticle,(int)iblock_source,(int)iblock_target);

                for(size_t jblock_source = jblock_start; jblock_source < jblock_source_end; jblock_source++)
                  for(size_t jblock_target = jblock_start; jblock_target < jblock_target_end; jblock_target++) {
                    // Skip trivial cases
                    if(iblock_source == iblock_target and jblock_source == jblock_target)
                      continue;
                    if(iblock_source == jblock_target and jblock_source == iblock_target)
                      continue;
                    // Skip one-particle cases
                    if(iblock_source == jblock_source and iblock_target == jblock_target)
                      continue;

                    // Maximum number to move
                    Tbase num_i_source = number_of_particles_per_block[iblock_source];
                    Tbase i_target_capacity = reference_occupations[iblock_target].size()*maximum_occupation_[iblock_target];
                    Tbase i_target_capacity_left = i_target_capacity - reference_occupations[iblock_target].sum();
                    int num_i_max = std::ceil(std::min(num_i_source, i_target_capacity_left));
                    num_i_max = std::min(num_i_max, (int) std::round(std::min(maximum_occupation_[iblock_source], maximum_occupation_[iblock_target])));

                    Tbase num_j_source = number_of_particles_per_block[jblock_source];
                    Tbase j_target_capacity = reference_occupations[jblock_target].size()*maximum_occupation_[jblock_target];
                    Tbase j_target_capacity_left = j_target_capacity - reference_occupations[jblock_target].sum();
                    int num_j_max = std::ceil(std::min(num_j_source, j_target_capacity_left));
                    num_j_max = std::min(num_j_max, (int) std::round(std::min(maximum_occupation_[jblock_source], maximum_occupation_[jblock_target])));

                    log_(0, "i: source %f capacity left %f num max %i\n",(double) (num_i_source),(double) (i_target_capacity_left),num_i_max);
                    log_(0, "j: source %f capacity left %f num max %i\n",(double) (num_j_source),(double) (j_target_capacity_left),num_j_max);
                    log_flush_();

                    // Generate trials by moving particles
                    for(int imove=1; imove<=num_i_max; imove++)
                      for(int jmove=1; jmove<=num_j_max; jmove++) {
                        // These also lead to degeneracies
                        if(iblock_source == iblock_target and imove > 0)
                          continue;
                        if(iblock_source == iblock_target and jmove == 0)
                          continue;
                        if(jblock_source == jblock_target and jmove > 0)
                          continue;
                        if(jblock_source == jblock_target and imove == 0)
                          continue;

                        // Modify the occupations
                        auto trial_number(number_of_particles_per_block);
                        Tbase i_moved = std::min((Tbase) imove, trial_number(iblock_source));
                        trial_number(iblock_source) -= i_moved;
                        trial_number(iblock_target) += i_moved;
                        Tbase j_moved = std::min((Tbase) jmove, trial_number(jblock_source));
                        trial_number(jblock_source) -= j_moved;
                        trial_number(jblock_target) += j_moved;

                        if(trial_number(iblock_source) < Tbase(0) or trial_number(jblock_source) < Tbase(0))
                          continue;
                        if(trial_number(iblock_target) > i_target_capacity)
                          continue;
                        if(trial_number(jblock_target) > j_target_capacity)
                          continue;

                        fixed_number_of_particles_per_block_ = trial_number;

                        log_(0, "isource = %i itarget = %i imoved = %f\n", (int)iblock_source, (int)iblock_target, (double) (i_moved));
                        log_(0, "jsource = %i jtarget = %i jmoved = %f\n", (int)jblock_source, (int)jblock_target, (double) (j_moved));
                        log_stream_(0) << "trial number of particles: " << trial_number.transpose() << std::endl;
                        log_flush_();

                        // Determine full orbital occupations from the specified data. Because we've fixed the number of particles in each block, it doesn't matter that the orbital energies aren't correct
                        auto trial_occupations = update_occupations(orbital_energies);
                        initialize_with_orbitals(reference_orbitals, trial_occupations);
                        try {
                          run();
                        } catch(...) {};
                        // Add the result to the list
                        list_of_energies.push_back(std::make_pair(trial_number, get_energy()));
                        // Reset the restriction
                        Vector<Tbase> dummy;
                        fixed_number_of_particles_per_block_ = dummy;
                      }
                  }
              }
          }
        }

        // Sort the list in ascending order
        std::sort(list_of_energies.begin(), list_of_energies.end(), [](const std::pair<Vector<Tbase>,Tbase> & a, const std::pair<Vector<Tbase>,Tbase> & b) {return a.second < b.second;});

        log_(0, "Configurations\n");
        for(size_t iconf=0;iconf<list_of_energies.size();iconf++) {
          log_(0, "%4i E= % .10f with occupations\n",(int) iconf, (double) (list_of_energies[iconf].second));
          log_stream_(0) << list_of_energies[iconf].first.transpose() << std::endl;
        }

        // An empty list is not a failure: a particle type with a single
        // symmetry block has nowhere to move a particle to, so the
        // search has nothing to enumerate and the reference is the
        // answer by default. Indexing the list anyway reads past its
        // end on exactly the configurations that are already settled.
        if(!list_of_energies.empty() &&
           list_of_energies[0].second < reference_energy) {
          log_(0, "Energy changed by %e by improved reference\n", (double) (list_of_energies[0].second - reference_energy));

          // Update the reference
          fixed_number_of_particles_per_block_ = list_of_energies[0].first;
          auto trial_occupations = update_occupations(orbital_energies);
          initialize_with_orbitals(reference_orbitals, trial_occupations);
          run();

          reference_solution = orbital_history_[0];
          reference_orbitals = get_orbitals();
          reference_occupations = get_orbital_occupations();
          reference_energy = get_energy();
          reference_fock = get_fock_matrix();
        } else {
          // Restore the reference calculation, pinned to the block
          // counts it won with. Every trial above cleared the pinning
          // to enumerate freely, so leaving it cleared here hands back
          // a solution whose counts are not fixed to anything -- and
          // the configuration this search exists to find is in general
          // not the Aufbau one, so the counts are then promptly
          // measured as an Aufbau error of a whole particle and
          // reported as unconverged occupations.
          fixed_number_of_particles_per_block_ = number_of_particles_per_block;
          initialize_with_orbitals(reference_orbitals, reference_occupations);
          run();
          log_(0, "Search converged!\n");
          break;
        }
      }
    }

    void callback_function(std::function<void(const std::map<std::string,std::any> &)> callback_function = nullptr) {
      callback_function_ = callback_function;
    }

    void callback_convergence_function(std::function<bool(const std::map<std::string,std::any> &)> callback_convergence_function = nullptr) {
      callback_convergence_function_ = callback_convergence_function;
    }

    void logger(std::function<void(int, const std::string &)> sink = nullptr) {
      logger_ = std::move(sink);
    }

    bool has_logger() const {
      return static_cast<bool>(logger_);
    }
  };
}
```


