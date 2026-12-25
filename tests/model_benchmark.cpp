/*
 Copyright (C) 2023- Susi Lehtola

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

// Compares solver settings on the model energies: how many runs converge,
// how many of those reach the lowest energy, and how many Fock builds
// they take.
//
//   openorbopt-model-benchmark [--starts N] [--set key=value]... [methods]...
//
// for example
//
//   openorbopt-model-benchmark --set orbital_rotation_steps_after_oda=3
//       "ODA + LBFGS" "DIIS + ODA + LBFGS"

#include "model_energies.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ooo_models;
using Solver = SCFSolver<double, double>;
using Settings = std::vector<std::pair<std::string, std::string>>;

/// Set an option, converting the value to the type the solver says it has
void set_option(Solver & s, const std::string & key,
                const std::string & value) {
  for (const auto & option : Solver::options()) {
    if (key != option.key) continue;
    const std::string type = option.type;
    if (type == "int")
      s.set(key, std::stoi(value));
    else if (type == "real")
      s.set(key, std::stod(value));
    else
      s.set(key, value);
    return;
  }
  throw std::invalid_argument("unknown setting " + key);
}

struct Result {
  bool converged;
  double energy;
  int builds;
};

template <typename Model>
Result run(const Model & model, const std::vector<Matrix<double>> & guess,
           const std::string & methods, const Settings & settings) {
  auto s = model.solver();
  s.set(std::string("verbosity"), 0);
  s.set(std::string("methods"), methods);
  for (const auto & setting : settings)
    set_option(s, setting.first, setting.second);
  s.initialize_with_fock(guess);
  s.run();
  return {s.converged(), s.get_energy(),
          (int) s.get_int("number_of_fock_evaluations")};
}

struct Tally {
  int runs = 0, converged = 0, lowest = 0;
  long builds = 0;
  double worst = 0.0;

  void add(const Result & result, double reference) {
    ++runs;
    builds += result.builds;
    if (!result.converged) return;
    ++converged;
    const double above = result.energy - reference;
    if (above < 1e-6) ++lowest;
    worst = std::max(worst, above);
  }

  void print(const char * family, const std::string & methods) const {
    std::printf("%-18s %-22s %4d %9d %6d %8.1f %9.1e\n", family,
                methods.c_str(), runs, converged, lowest,
                (double) builds / runs, worst);
    std::fflush(stdout);
  }
};

void run_fractional_minima(const std::vector<std::string> & methods,
                           const Settings & settings, int starts) {
  const std::vector<std::vector<double>> divisions =
    {{0.8, 0.2}, {0.4, 0.6}, {0.7, 0.6, 0.4, 0.3}};
  for (const auto & m : methods) {
    Tally tally;
    for (const auto & fractions : divisions)
      for (double quartic : {1.0, 3.0, 10.0})
        for (int seed = 1; seed <= starts; ++seed) {
          const FractionalMinimum model(fractions, 0.1, 0.4, quartic, seed);
          tally.add(run(model, model.guess, m, settings), 0.0);
        }
    tally.print("known minimum", m);
  }
}

void run_shells(const char * family, Shell kind,
                const std::vector<std::string> & methods,
                const Settings & settings, int starts) {
  std::vector<Tally> tallies(methods.size());
  for (int width : {3, 4, 5})
    for (int particles : {1, 2})
      for (int seed : {1, 2, 3}) {
        const DegenerateShell model(width, particles, kind, seed);
        // The lowest energy found with the default settings, from random
        // guesses and from every whole-number filling. It does not depend
        // on the methods that are compared.
        double reference = std::numeric_limits<double>::infinity();
        std::vector<std::vector<Matrix<double>>> guesses;
        for (int start = 101; start <= 106; ++start)
          guesses.push_back(model.guess(start));
        for (int filling = 0; filling < (1 << width); ++filling) {
          Vector<double> levels = Vector<double>::Ones(width + 3);
          levels(0) = -2.0;
          int filled = 0;
          for (int i = 0; i < width; ++i)
            if ((filling >> i) & 1) {
              levels(i + 1) = -1.0;
              ++filled;
            }
          if (filled == particles)
            guesses.push_back({Matrix<double>(levels.asDiagonal())});
        }
        for (const auto & guess : guesses)
          for (const char * m : {"ODA + ARH", "ODA + LBFGS"}) {
            const Result r = run(model, guess, m, {});
            if (r.converged) reference = std::min(reference, r.energy);
          }
        std::vector<std::vector<Result>> results;
        for (const auto & m : methods) {
          results.emplace_back();
          for (int start = 1; start <= starts; ++start)
            results.back().push_back(
                run(model, model.guess(start), m, settings));
        }
        for (size_t i = 0; i < methods.size(); ++i)
          for (const auto & r : results[i]) tallies[i].add(r, reference);
      }
  for (size_t i = 0; i < methods.size(); ++i)
    tallies[i].print(family, methods[i]);
}

}  // namespace

int main(int argc, char ** argv) {
  std::vector<std::string> methods;
  Settings settings;
  int starts = 3;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--starts" && i + 1 < argc) {
        starts = std::atoi(argv[++i]);
        if (starts < 1) throw std::invalid_argument("--starts must be positive");
      } else if (arg == "--set" && i + 1 < argc) {
        const std::string setting = argv[++i];
        const size_t equals = setting.find('=');
        if (equals == std::string::npos)
          throw std::invalid_argument("expected key=value, got " + setting);
        settings.emplace_back(setting.substr(0, equals),
                              setting.substr(equals + 1));
      } else if (arg.rfind("--", 0) == 0) {
        std::printf("Usage: %s [--starts N] [--set key=value]... "
                    "[methods]...\n", argv[0]);
        return arg == "--help" ? 0 : 1;
      } else {
        methods.push_back(arg);
      }
    }
    if (methods.empty())
      methods = {"DIIS + ODA + LBFGS", "ODA + LBFGS", "ODA + CG", "ODA + ARH"};

    std::printf("%-18s %-22s %4s %9s %6s %8s %9s\n", "energies", "methods",
                "runs", "converged", "lowest", "builds", "worst/Eh");
    run_fractional_minima(methods, settings, starts);
    run_shells("gapped shell", Shell::gapped, methods, settings, starts);
    run_shells("integer shell", Shell::integer, methods, settings, starts);
    run_shells("fractional shell", Shell::fractional, methods, settings,
               starts);
  } catch (const std::exception & error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  return 0;
}
