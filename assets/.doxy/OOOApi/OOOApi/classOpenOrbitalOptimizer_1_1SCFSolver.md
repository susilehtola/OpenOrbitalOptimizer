

# Class OpenOrbitalOptimizer::SCFSolver

**template &lt;typename Torb, typename Tbase&gt;**



[**ClassList**](annotated.md) **>** [**OpenOrbitalOptimizer**](namespaceOpenOrbitalOptimizer.md) **>** [**SCFSolver**](classOpenOrbitalOptimizer_1_1SCFSolver.md)



[More...](#detailed-description)

* `#include <scfsolver.hpp>`















## Classes

| Type | Name |
| ---: | :--- |
| struct | [**OptionInfo**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1OptionInfo.md) <br>_Descriptor for a single option in the catalog._  |






















## Public Functions

| Type | Name |
| ---: | :--- |
|   | [**SCFSolver**](#function-scfsolver-22) (const [**IndexVector**](namespaceOpenOrbitalOptimizer.md#typedef-indexvector) & number\_of\_blocks\_per\_particle\_type, const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & maximum\_occupation, const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & number\_of\_particles, const [**FockBuilder**](namespaceOpenOrbitalOptimizer.md#typedef-fockbuilder)&lt; Torb, Tbase &gt; & fock\_builder, const std::vector&lt; std::string &gt; & block\_descriptions) <br>_Constructor._  |
|  bool | [**add\_entry**](#function-add_entry-12) (const [**DensityMatrix**](namespaceOpenOrbitalOptimizer.md#typedef-densitymatrix)&lt; Torb, Tbase &gt; & density) <br> |
|  bool | [**add\_entry**](#function-add_entry-22) (const [**DensityMatrix**](namespaceOpenOrbitalOptimizer.md#typedef-densitymatrix)&lt; Torb, Tbase &gt; & density, const [**FockBuilderReturn**](namespaceOpenOrbitalOptimizer.md#typedef-fockbuilderreturn)&lt; Torb, Tbase &gt; & fock) <br> |
|  Tbase | [**aufbau\_error**](#function-aufbau_error) () const<br> |
|  void | [**brute\_force\_search\_for\_lowest\_configuration**](#function-brute_force_search_for_lowest_configuration) () <br> |
|  void | [**callback\_convergence\_function**](#function-callback_convergence_function) (std::function&lt; bool(const std::map&lt; std::string, std::any &gt; &)&gt; callback\_convergence\_function=nullptr) <br> |
|  void | [**callback\_function**](#function-callback_function) (std::function&lt; void(const std::map&lt; std::string, std::any &gt; &)&gt; callback\_function=nullptr) <br> |
|  [**DiagonalizedFockMatrix**](namespaceOpenOrbitalOptimizer.md#typedef-diagonalizedfockmatrix)&lt; Torb, Tbase &gt; | [**compute\_orbitals**](#function-compute_orbitals) (const FockMatrix&lt; Torb &gt; & fock) const<br>_Computes orbitals and orbital energies by diagonalizing the Fock matrix._  |
|  bool | [**converged**](#function-converged) () const<br>_Check if we are converged._  |
|  Tbase | [**density\_matrix\_difference**](#function-density_matrix_difference) (size\_t ihist, size\_t jhist) const<br>_Density matrix difference norm._  |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**determine\_number\_of\_particles\_by\_aufbau**](#function-determine_number_of_particles_by_aufbau) (const [**OrbitalEnergies**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalenergies)&lt; Tbase &gt; & orbital\_energies) const<br>_Determine number of particles in each block._  |
|  Tbase | [**diis\_error\_norm**](#function-diis_error_norm) (size\_t ihist=0) const<br> |
|  Tbase | [**fermi\_level\_error**](#function-fermi_level_error-12) () const<br> |
|  Tbase | [**fermi\_level\_error**](#function-fermi_level_error-22) (size\_t ihist) const<br>_The same for the ihist:th history entry._  |
|  void | [**fixed\_number\_of\_particles\_per\_block**](#function-fixed_number_of_particles_per_block) (const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & number\_of\_particles\_per\_block) <br> |
|  Tbase | [**get\_energy**](#function-get_energy) (size\_t ihist=0) const<br>_Get the energy for the n:th entry._  |
|  [**FockBuilderReturn**](namespaceOpenOrbitalOptimizer.md#typedef-fockbuilderreturn)&lt; Torb, Tbase &gt; | [**get\_fock\_build**](#function-get_fock_build) (size\_t ihist=0) const<br>_Get the Fock matrix builder return._  |
|  FockMatrix&lt; Torb &gt; | [**get\_fock\_matrix**](#function-get_fock_matrix) (size\_t ihist=0) const<br>_Get the Fock matrix for the ihist:th entry._  |
|  int | [**get\_int**](#function-get_int) (const std::string & key) const<br>_Get an integer-valued option or diagnostic._  |
|  OrbitalOccupations&lt; Tbase &gt; | [**get\_orbital\_occupations**](#function-get_orbital_occupations) (size\_t ihist=0) const<br>_Get the orbital occupations._  |
|  [**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals)&lt; Torb &gt; | [**get\_orbitals**](#function-get_orbitals) (size\_t ihist=0) const<br>_Get the orbitals._  |
|  Tbase | [**get\_real**](#function-get_real) (const std::string & key) const<br>_Get a real-valued option or diagnostic._  |
|  [**DensityMatrix**](namespaceOpenOrbitalOptimizer.md#typedef-densitymatrix)&lt; Torb, Tbase &gt; | [**get\_solution**](#function-get_solution) (size\_t ihist=0) const<br>_Get the SCF solution._  |
|  std::string | [**get\_string**](#function-get_string) (const std::string & key) const<br>_Get a string-valued option._  |
|  bool | [**has\_batched\_fock\_builder**](#function-has_batched_fock_builder) () const<br>_Whether a batched Fock builder is registered._  |
|  bool | [**has\_logger**](#function-has_logger) () const<br>_True iff a caller-supplied log sink is currently installed._  |
|  void | [**initialize\_with\_fock**](#function-initialize_with_fock) (const FockMatrix&lt; Torb &gt; & fock\_guess) <br> |
|  void | [**initialize\_with\_orbitals**](#function-initialize_with_orbitals) (const [**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals)&lt; Torb &gt; & orbitals, const OrbitalOccupations&lt; Tbase &gt; & orbital\_occupations) <br>_Initialize with precomputed orbitals and occupations._  |
|  void | [**logger**](#function-logger) (std::function&lt; void(int, const std::string &)&gt; sink=nullptr) <br> |
|  [**OrbitalHistoryEntry**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalhistoryentry)&lt; Torb, Tbase &gt; | [**make\_history\_entry**](#function-make_history_entry) (const [**DensityMatrix**](namespaceOpenOrbitalOptimizer.md#typedef-densitymatrix)&lt; Torb, Tbase &gt; & density\_matrix, const [**FockBuilderReturn**](namespaceOpenOrbitalOptimizer.md#typedef-fockbuilderreturn)&lt; Torb, Tbase &gt; & fock) const<br> |
|  Tbase | [**norm**](#function-norm) (const [**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; & mat, std::string norm="") const<br>_Evaluate the norm._  |
|  bool | [**occupations\_converged**](#function-occupations_converged) () const<br> |
|  std::vector&lt; std::tuple&lt; Tbase, size\_t, size\_t &gt; &gt; | [**order\_orbitals\_by\_energy**](#function-order_orbitals_by_energy) (const [**OrbitalEnergies**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalenergies)&lt; Tbase &gt; & orbital\_energies, size\_t iparticle) const<br> |
|  [**Index**](namespaceOpenOrbitalOptimizer.md#typedef-index) | [**particle\_block\_offset**](#function-particle_block_offset) (size\_t iparticle) const<br>_Determines the offset for the blocks of the iparticle:th particle._  |
|  Tbase | [**particle\_number\_error**](#function-particle_number_error) () const<br> |
|  void | [**print\_history**](#function-print_history) () const<br>_Print the DIIS history._  |
|  void | [**print\_settings**](#function-print_settings) (std::ostream & os=std::cout) const<br> |
|  void | [**reset\_history**](#function-reset_history) () <br>_Reset the DIIS history._  |
|  void | [**run**](#function-run) () <br> |
|  void | [**set**](#function-set-14) (const std::string & key, T value) <br> |
|  void | [**set**](#function-set-14) (const std::string & key, T value) <br> |
|  void | [**set**](#function-set-34) (const std::string & key, const std::string & value) <br> |
|  void | [**set**](#function-set-44) (const std::string & key, const char \* value) <br> |
|  void | [**set\_batched\_fock\_builder**](#function-set_batched_fock_builder) ([**BatchedFockBuilder**](namespaceOpenOrbitalOptimizer.md#typedef-batchedfockbuilder)&lt; Torb, Tbase &gt; builder) <br> |
|  void | [**set\_int**](#function-set_int) (const std::string & key, int v) <br>_Set an integer-valued option. Bool-like settings ride here as 0/1._  |
|  void | [**set\_real**](#function-set_real) (const std::string & key, Tbase v) <br>_Set a real-valued option._  |
|  void | [**set\_string**](#function-set_string) (const std::string & key, const std::string & v) <br>_Set a string-valued option._  |
|  OrbitalOccupations&lt; Tbase &gt; | [**update\_occupations**](#function-update_occupations) (const [**OrbitalEnergies**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalenergies)&lt; Tbase &gt; & orbital\_energies) const<br>_Determines occupations based on the current orbital energies._  |


## Public Static Functions

| Type | Name |
| ---: | :--- |
|  std::string | [**citation**](#function-citation) () <br> |
|  const std::vector&lt; [**OptionInfo**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1OptionInfo.md) &gt; & | [**options**](#function-options) () <br> |
|  void | [**print\_citation**](#function-print_citation) (std::ostream & os=std::cout) <br>_Print a two-line "please cite" block to_ `os` _._ |


























## Detailed Description


SCF solver class.


Parallelism: when compiled with OpenMP enabled (`-fopenmp` / `_OPENMP` defined), per-block linear-algebra loops across symmetry blocks execute in parallel via `#pragma omp parallel for` with serial fixed-order reductions so floating-point summation order stays bit-reproducible across thread counts. The library takes no position on OpenMP nesting: a caller that already parallelises over outer work should set `omp_set_max_active_levels(1)` (or `OMP_MAX_ACTIVE_LEVELS=1`) or accept oversubscription. 


    
## Public Functions Documentation




### function SCFSolver [2/2]

_Constructor._ 
```C++
inline OpenOrbitalOptimizer::SCFSolver::SCFSolver (
    const IndexVector & number_of_blocks_per_particle_type,
    const Vector < Tbase > & maximum_occupation,
    const Vector < Tbase > & number_of_particles,
    const FockBuilder < Torb, Tbase > & fock_builder,
    const std::vector< std::string > & block_descriptions
) 
```




<hr>



### function add\_entry [1/2]

```C++
inline bool OpenOrbitalOptimizer::SCFSolver::add_entry (
    const DensityMatrix < Torb, Tbase > & density
) 
```



Add entry to history, return value is True if it became the current iterate; see `newest_entry_is_better_`. 


        

<hr>



### function add\_entry [2/2]

```C++
inline bool OpenOrbitalOptimizer::SCFSolver::add_entry (
    const DensityMatrix < Torb, Tbase > & density,
    const FockBuilderReturn < Torb, Tbase > & fock
) 
```



Add entry to history, return value is True if it became the current iterate; see `newest_entry_is_better_`. 


        

<hr>



### function aufbau\_error 

```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::aufbau_error () const
```



How far the occupations are from Aufbau: the largest occupation sitting above the Fermi level, or missing from below it, measured against the Aufbau filling of the current orbital energies.


[**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals) inside the degenerate cluster the Fermi level lands in are exempt, since that is where fractional occupation is legitimate; the window is the same `optimal_damping_degeneracy_threshold_` the ODA skeleton walk uses. The comparison is against the whole particle type's energy ordering rather than each block's, because the Fermi level is filled across blocks and its degeneracies routinely span them.


Unlike the particle-number error this _is_ a convergence measure: the iterate is a mixed density whose occupations are only Aufbau once the mixing has collapsed onto the minimiser, so this falls as the SCF converges. Returns 0 when the occupations are not the solver's to choose. 


        

<hr>



### function brute\_force\_search\_for\_lowest\_configuration 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::brute_force_search_for_lowest_configuration () 
```



Finds the lowest "Aufbau" configuration by moving particles between symmetries by brute force search. Deliberately overwrites `fixed_number_of_particles_per_block_` (discarding any counts previously set by the caller) with the lowest-energy configuration found. 


        

<hr>



### function callback\_convergence\_function 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::callback_convergence_function (
    std::function< bool(const std::map< std::string, std::any > &)> callback_convergence_function=nullptr
) 
```




<hr>



### function callback\_function 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::callback_function (
    std::function< void(const std::map< std::string, std::any > &)> callback_function=nullptr
) 
```




<hr>



### function compute\_orbitals 

_Computes orbitals and orbital energies by diagonalizing the Fock matrix._ 
```C++
inline DiagonalizedFockMatrix < Torb, Tbase > OpenOrbitalOptimizer::SCFSolver::compute_orbitals (
    const FockMatrix< Torb > & fock
) const
```




<hr>



### function converged 

_Check if we are converged._ 
```C++
inline bool OpenOrbitalOptimizer::SCFSolver::converged () const
```




<hr>



### function density\_matrix\_difference 

_Density matrix difference norm._ 
```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::density_matrix_difference (
    size_t ihist,
    size_t jhist
) const
```




<hr>



### function determine\_number\_of\_particles\_by\_aufbau 

_Determine number of particles in each block._ 
```C++
inline Vector < Tbase > OpenOrbitalOptimizer::SCFSolver::determine_number_of_particles_by_aufbau (
    const OrbitalEnergies < Tbase > & orbital_energies
) const
```




<hr>



### function diis\_error\_norm 

```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::diis_error_norm (
    size_t ihist=0
) const
```



Norm of the error vector of the ihist:th history entry  the quantity [**converged()**](classOpenOrbitalOptimizer_1_1SCFSolver.md#function-converged) compares against the threshold.


Defaults to the current iterate. The index is there because picking among stored iterates on their gradients is something the solver already does when a walk stalls, and something a caller may want for the same reason: whether the gradient of a given entry clears the threshold is not always a question the solver's own verdict answers, since the occupation cleanup can spend gradient on settling the occupations and the repair  worth about g^2/2H, far under what a Fock builder reproduces  cannot be verified by any line search. 


        

<hr>



### function fermi\_level\_error [1/2]

```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::fermi_level_error () const
```



Residual of the conditions the occupations have to satisfy at a minimum, in energy units.


Minimising the energy over the occupations subject to a fixed particle number and 0 &lt;= n &lt;= n\_max gives, with a chemical potential mu and Janak's dE/dn\_k = eps\_k, 


This returns the largest violation of any of the three over the particle types. `aufbau_error` tests the two inequalities in occupation units and exempts everything inside the Fermi-level cluster, fractional occupation being legitimate exactly there  so the equality, which is the condition that fixes _where_ inside the cluster the fractions sit, went unmeasured.


Measuring it in energy units rather than occupation units is the point. Near a stationary point the energy is quadratic in the occupation displacement while these residuals are linear, so a criterion built on energy decrease is insensitive to exactly the displacements this catches. Measured on a spin-restricted iron atom, two runs of the same command settled at 4s/3d fractions 0.005 apart, 2e-6 Eh apart, both reporting convergence by every other diagnostic the solver carries.


mu is taken as the mean orbital energy over the fractionally occupied orbitals. Where there are none it is not determined by the equality at all, and any value between the highest full and the lowest empty orbital satisfies the inequalities, so the residual is how far those two have crossed. 


        

<hr>



### function fermi\_level\_error [2/2]

_The same for the ihist:th history entry._ 
```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::fermi_level_error (
    size_t ihist
) const
```




<hr>



### function fixed\_number\_of\_particles\_per\_block 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::fixed_number_of_particles_per_block (
    const Vector < Tbase > & number_of_particles_per_block
) 
```



Fix the number of particles in every symmetry block for the whole SCF run. When set to a vector of length `number_of_blocks_`, each block keeps its assigned particle count and is filled in ascending orbital-energy order; ODA enumerates only within-block degenerate clusters so charge is never transferred between blocks, the post-convergence Aufbau cleanup and KKT occupation refinement steps are skipped, and `aufbau_error()` / `fermi_level_error()` are measured within each block. `brute_force_search_for_lowest_configuration()` is the one call that deliberately replaces these counts. Pass an empty vector to restore global Aufbau occupation assignment. 


        

<hr>



### function get\_energy 

_Get the energy for the n:th entry._ 
```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::get_energy (
    size_t ihist=0
) const
```




<hr>



### function get\_fock\_build 

_Get the Fock matrix builder return._ 
```C++
inline FockBuilderReturn < Torb, Tbase > OpenOrbitalOptimizer::SCFSolver::get_fock_build (
    size_t ihist=0
) const
```




<hr>



### function get\_fock\_matrix 

_Get the Fock matrix for the ihist:th entry._ 
```C++
inline FockMatrix< Torb > OpenOrbitalOptimizer::SCFSolver::get_fock_matrix (
    size_t ihist=0
) const
```




<hr>



### function get\_int 

_Get an integer-valued option or diagnostic._ 
```C++
inline int OpenOrbitalOptimizer::SCFSolver::get_int (
    const std::string & key
) const
```




<hr>



### function get\_orbital\_occupations 

_Get the orbital occupations._ 
```C++
inline OrbitalOccupations< Tbase > OpenOrbitalOptimizer::SCFSolver::get_orbital_occupations (
    size_t ihist=0
) const
```




<hr>



### function get\_orbitals 

_Get the orbitals._ 
```C++
inline Orbitals < Torb > OpenOrbitalOptimizer::SCFSolver::get_orbitals (
    size_t ihist=0
) const
```




<hr>



### function get\_real 

_Get a real-valued option or diagnostic._ 
```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::get_real (
    const std::string & key
) const
```




<hr>



### function get\_solution 

_Get the SCF solution._ 
```C++
inline DensityMatrix < Torb, Tbase > OpenOrbitalOptimizer::SCFSolver::get_solution (
    size_t ihist=0
) const
```




<hr>



### function get\_string 

_Get a string-valued option._ 
```C++
inline std::string OpenOrbitalOptimizer::SCFSolver::get_string (
    const std::string & key
) const
```




<hr>



### function has\_batched\_fock\_builder 

_Whether a batched Fock builder is registered._ 
```C++
inline bool OpenOrbitalOptimizer::SCFSolver::has_batched_fock_builder () const
```




<hr>



### function has\_logger 

_True iff a caller-supplied log sink is currently installed._ 
```C++
inline bool OpenOrbitalOptimizer::SCFSolver::has_logger () const
```




<hr>



### function initialize\_with\_fock 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::initialize_with_fock (
    const FockMatrix< Torb > & fock_guess
) 
```



Initialize the solver with a guess Fock matrix. [**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals) that are degenerate at the Fermi level of the guess share their particles evenly: the guess says nothing about how to divide them, and the choice would otherwise fall to roundoff. 


        

<hr>



### function initialize\_with\_orbitals 

_Initialize with precomputed orbitals and occupations._ 
```C++
inline void OpenOrbitalOptimizer::SCFSolver::initialize_with_orbitals (
    const Orbitals < Torb > & orbitals,
    const OrbitalOccupations< Tbase > & orbital_occupations
) 
```




<hr>



### function logger 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::logger (
    std::function< void(int, const std::string &)> sink=nullptr
) 
```



Register a log sink. The callback receives `(level, message)` where `level` is the minimum verbosity\_ at which the message would normally print and `message` is the finished, formatted text (newlines included). Pass a default-constructed std::function (or nullptr) to restore the stdout default. 


        

<hr>



### function make\_history\_entry 

```C++
inline OrbitalHistoryEntry < Torb, Tbase > OpenOrbitalOptimizer::SCFSolver::make_history_entry (
    const DensityMatrix < Torb, Tbase > & density_matrix,
    const FockBuilderReturn < Torb, Tbase > & fock
) const
```



Make an orbital history entry, stamping it with a monotonically increasing index.


The index is a per-solver member rather than a function-local static. The DIIS caches key on it, so it is correctness-critical that it be unique within a solver, and a static is shared by every instance of a given instantiation while `index++` is a non-atomic read-modify-write: two solvers driven from different threads could lose an update and hand one solver a repeated index, making a cache return another entry's commutator and silently corrupt the DIIS extrapolation. 


        

<hr>



### function norm 

_Evaluate the norm._ 
```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::norm (
    const Matrix < Tbase > & mat,
    std::string norm=""
) const
```




<hr>



### function occupations\_converged 

```C++
inline bool OpenOrbitalOptimizer::SCFSolver::occupations_converged () const
```



Whether the occupations are Aufbau to within `aufbau_convergence_threshold_`. The other half of convergence: `converged()` asks whether the orbitals are at a stationary point, this asks whether the occupations are at one.


Kept separate rather than folded into `converged()` because the two are established differently. The gradient criterion is a pure observation, but occupation space is only put right by `aufbau_cleanup_step`, which needs the gradient to have converged first  so a single predicate that demanded both would be circular, blocking on an error that nothing had yet been allowed to fix. `run()` therefore orders them: gradient, then cleanup, then this. 


        

<hr>



### function order\_orbitals\_by\_energy 

```C++
inline std::vector< std::tuple< Tbase, size_t, size_t > > OpenOrbitalOptimizer::SCFSolver::order_orbitals_by_energy (
    const OrbitalEnergies < Tbase > & orbital_energies,
    size_t iparticle
) const
```



Collect orbital energies for a given particle type, sorted in increasing energy. Each tuple holds (energy, iblock, iorb). 


        

<hr>



### function particle\_block\_offset 

_Determines the offset for the blocks of the iparticle:th particle._ 
```C++
inline Index OpenOrbitalOptimizer::SCFSolver::particle_block_offset (
    size_t iparticle
) const
```




<hr>



### function particle\_number\_error 

```C++
inline Tbase OpenOrbitalOptimizer::SCFSolver::particle_number_error () const
```



How far the occupations are from carrying the requested number of particles: the largest `|sum(n) - N|` over the particle types.


This is an invariant rather than a convergence measure. Every step forms densities out of ingredients that already carry the right particle number, so the only way to lose any is for something to discard it, and iterating will not bring it back. It is reported so that a run cannot quietly finish carrying a micro-electron of error, but deliberately does not gate `converged()`: a solver that cannot converge is worse than one that tells you its answer is off. 


        

<hr>



### function print\_history 

_Print the DIIS history._ 
```C++
inline void OpenOrbitalOptimizer::SCFSolver::print_history () const
```




<hr>



### function print\_settings 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::print_settings (
    std::ostream & os=std::cout
) const
```



Print every catalog entry with its current value to `os`. Read-only diagnostics that require a populated orbital history (converged; anything derived from the current Fock) print as "n/a" before the first `initialize_with_*`. 


        

<hr>



### function reset\_history 

_Reset the DIIS history._ 
```C++
inline void OpenOrbitalOptimizer::SCFSolver::reset_history () 
```




<hr>



### function run 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::run () 
```



Run the SCF


Consumes the `methods` string setting, a `+`-separated case-insensitive list drawn from `"DIIS"` (Pulay's A/EDIIS-bracketed direct inversion in the iterative subspace), `"LCIIS"` (Li & Yaron's least-squares commutator variant of the same extrapolation step  it replaces the CDIIS coefficients and implies `"DIIS"`, so asking for both is an error rather than a silent preference), `"ODA"` (optimal-damping polytope step on the skeleton density matrices), and `"CG"` (preconditioned PR+ scaled steepest descent on orbital rotations at fixed occupations). The orbital-rotation slot also accepts `"LBFGS"` and `"ARH"` (augmented Roothaan-Hall: the Roothaan-Hall diagonal made exact on the directions the density history spans). Configure via `set ("methods", ...)`; default is `"DIIS + ODA + LBFGS"`. Examples:


`"DIIS"` pure A/EDIIS extrapolation `"LCIIS"` least-squares commutator extrapolation `"ODA"` standalone polytope minimisation `"DIIS + ODA + LBFGS"` full compound algorithm (default) `"DIIS + ODA + CG"` PR+ CG in place of L-BFGS `"DIIS + ODA + ARH"` augmented Roothaan-Hall rotations `"ODA + CG"` DIIS-less compound


State-transition rules: from DIIS we leave to ODA (or to CG when ODA is not allowed) on stall or large error, and for one step on a degenerate Fermi level or on returning to an earlier density. While ODA finds fractional occupations and no gap, DIIS is off. From ODA we hand to DIIS on integer occupations or to CG on fractional / failed occupations; from CG we burst `orbital_rotation_steps_after_oda_` (or the polytope dimension when that is left at zero) steps and then hand back to DIIS. The state-machine collapses gracefully when only a subset of the methods is allowed: `"DIIS"` alone keeps retrying DIIS until `maximum_iterations_` runs out; other subsets terminate early when every allowed method has failed in succession. 


        

<hr>



### function set [1/4]

```C++
template<typename T, std::enable_if_t< std::is_integral_v< T >, int >>
inline void OpenOrbitalOptimizer::SCFSolver::set (
    const std::string & key,
    T value
) 
```



Set an option, dispatching on the argument type: integral arguments go to `set_int`, floating-point (and `Tbase`) arguments to `set_real`, strings to `set_string`.


These are SFINAE-constrained templates rather than plain overloads on `(Tbase)` and `(int)`: with plain overloads a literal like `1e-9` converts to both `int` and a non-double `Tbase` at the same rank, so `set ("convergence_threshold", 1e-9)` was ambiguous — i.e. it did not compile at all — for the `float` and `_Float128` instantiations, and `set(key, 100u)` was ambiguous for every instantiation. Dispatching on `is_integral` removes the tie. 


        

<hr>



### function set [1/4]

```C++
template<typename T, std::enable_if_t<!std::is_integral_v< T > &&(std::is_floating_point_v< T >||std::is_same_v< T, Tbase >), int >>
inline void OpenOrbitalOptimizer::SCFSolver::set (
    const std::string & key,
    T value
) 
```




<hr>



### function set [3/4]

```C++
inline void OpenOrbitalOptimizer::SCFSolver::set (
    const std::string & key,
    const std::string & value
) 
```




<hr>



### function set [4/4]

```C++
inline void OpenOrbitalOptimizer::SCFSolver::set (
    const std::string & key,
    const char * value
) 
```



String-literal overload; without it a `const char *` argument would not match the `std::string` overload any better than the numeric templates reject it, and the diagnostic would be poor. 


        

<hr>



### function set\_batched\_fock\_builder 

```C++
inline void OpenOrbitalOptimizer::SCFSolver::set_batched_fock_builder (
    BatchedFockBuilder < Torb, Tbase > builder
) 
```



Register a batched Fock builder. When set, optimal\_damping\_step uses it for the axis-vertex sweep, sharing integral / grid setup across the N\_par builds. The single-density fock\_builder remains in use for mixed-density trials (model minimum, cubic edges, backoff scales). Passing a default-constructed std::function clears the override and restores the loop-over- fock\_builder default. 


        

<hr>



### function set\_int 

_Set an integer-valued option. Bool-like settings ride here as 0/1._ 
```C++
inline void OpenOrbitalOptimizer::SCFSolver::set_int (
    const std::string & key,
    int v
) 
```




<hr>



### function set\_real 

_Set a real-valued option._ 
```C++
inline void OpenOrbitalOptimizer::SCFSolver::set_real (
    const std::string & key,
    Tbase v
) 
```




<hr>



### function set\_string 

_Set a string-valued option._ 
```C++
inline void OpenOrbitalOptimizer::SCFSolver::set_string (
    const std::string & key,
    const std::string & v
) 
```




<hr>



### function update\_occupations 

_Determines occupations based on the current orbital energies._ 
```C++
inline OrbitalOccupations< Tbase > OpenOrbitalOptimizer::SCFSolver::update_occupations (
    const OrbitalEnergies < Tbase > & orbital_energies
) const
```




<hr>
## Public Static Functions Documentation




### function citation 

```C++
static inline std::string OpenOrbitalOptimizer::SCFSolver::citation () 
```



Canonical citation for the library. Downstream drivers should forward this to their users; the string is deliberately kept as a single line so it wraps cleanly in log output. 


        

<hr>



### function options 

```C++
static inline const std::vector< OptionInfo > & OpenOrbitalOptimizer::SCFSolver::options () 
```



Enumerate every option the solver understands, in declaration order. Read straight off the settings themselves, so it cannot drift out of step with what set\_\* and get\_\* accept.


Static, so callers can inspect the catalog without building a solver  the Python layer does exactly that. The settings own their values, so describing them needs _an_ object; a private default-constructed prototype supplies one. Every setting carries its own default initialiser, so the prototype has the right metadata even though its other members are empty. 


        

<hr>



### function print\_citation 

_Print a two-line "please cite" block to_ `os` _._
```C++
static inline void OpenOrbitalOptimizer::SCFSolver::print_citation (
    std::ostream & os=std::cout
) 
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

