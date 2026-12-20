

# Struct OpenOrbitalOptimizer::SCFSolver::PseudoCanonCache



[**ClassList**](annotated.md) **>** [**PseudoCanonCache**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1PseudoCanonCache.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  [**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals)&lt; Torb &gt; | [**C\_pseudo**](#variable-c_pseudo)  <br> |
|  FockMatrix&lt; Torb &gt; | [**F\_pseudo**](#variable-f_pseudo)  <br> |
|  [**OrbitalEnergies**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalenergies)&lt; Tbase &gt; | [**eps**](#variable-eps)  <br> |
|  bool | [**has\_F\_pseudo**](#variable-has_f_pseudo)   = `false`<br> |
|  bool | [**has\_vectors**](#variable-has_vectors)   = `false`<br> |
|  size\_t | [**history\_index**](#variable-history_index)   = `0`<br> |
|  Tbase | [**occ\_tol**](#variable-occ_tol)   = `Tbase(0)`<br> |
|  bool | [**valid**](#variable-valid)   = `false`<br> |












































## Detailed Description


Cache for `pseudo_canonicalise_` at history entry 0, keyed by `get_index(0)` and `occupation_change_threshold_`. Eliminates redundant pseudo-canonicalisations across `compute_active_rotation_count`, burst watch checks, `build_rotation_step_context_`, and convergence diagnostics on the same iterate. 


    
## Public Attributes Documentation




### variable C\_pseudo 

```C++
Orbitals<Torb> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::PseudoCanonCache::C_pseudo;
```




<hr>



### variable F\_pseudo 

```C++
FockMatrix<Torb> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::PseudoCanonCache::F_pseudo;
```




<hr>



### variable eps 

```C++
OrbitalEnergies<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::PseudoCanonCache::eps;
```




<hr>



### variable has\_F\_pseudo 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::PseudoCanonCache::has_F_pseudo;
```




<hr>



### variable has\_vectors 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::PseudoCanonCache::has_vectors;
```




<hr>



### variable history\_index 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::PseudoCanonCache::history_index;
```




<hr>



### variable occ\_tol 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::PseudoCanonCache::occ_tol;
```




<hr>



### variable valid 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::PseudoCanonCache::valid;
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

