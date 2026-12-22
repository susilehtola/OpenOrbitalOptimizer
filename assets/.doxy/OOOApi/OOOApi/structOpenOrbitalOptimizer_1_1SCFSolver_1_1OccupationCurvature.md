

# Struct OpenOrbitalOptimizer::SCFSolver::OccupationCurvature



[**ClassList**](annotated.md) **>** [**OccupationCurvature**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1OccupationCurvature.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  [**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; | [**H**](#variable-h)  <br> |
|  std::vector&lt; std::pair&lt; size\_t, size\_t &gt; &gt; | [**active**](#variable-active)  <br> |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**eps\_previous**](#variable-eps_previous)  <br> |
|  bool | [**has\_curvature**](#variable-has_curvature)   = `false`<br> |
|  bool | [**has\_pair**](#variable-has_pair)   = `false`<br> |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**step\_previous**](#variable-step_previous)  <br> |












































## Detailed Description


Curvature carried between sweeps, over the active orbitals of all particle types. `probe_occupation_curvature_` measures the curvature at _fixed_ orbitals, but every step is judged after the orbitals have relaxed, and relaxation screens the occupation curvature  the fixed-orbital value is an upper bound on the one that governs the iteration. On a spin-restricted iron atom the two happen to agree and the refinement converges quadratically; on the M = 5 atom the fixed-orbital curvature is about four times too stiff, every Newton step comes out four times too short, and the residual then contracts by a constant 0.758 a sweep  linear convergence, which runs out of sweeps at 1e-5 instead of arriving. Raising the arithmetic does not touch it: the residual is the same in double, in long double and in quadruple precision.


The relaxed curvature does not have to be modelled, only read. Each accepted sweep leaves a step dn and, at the head of the next sweep, the orbital energies it produced _after_ relaxation, so the secant condition H dn = deps holds for exactly the curvature that governs the iteration. The symmetric rank-one update imposes it while keeping H symmetric, and costs nothing: both halves of the pair are already computed. 


    
## Public Attributes Documentation




### variable H 

```C++
Matrix<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::OccupationCurvature::H;
```




<hr>



### variable active 

```C++
std::vector<std::pair<size_t, size_t> > OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::OccupationCurvature::active;
```




<hr>



### variable eps\_previous 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::OccupationCurvature::eps_previous;
```




<hr>



### variable has\_curvature 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::OccupationCurvature::has_curvature;
```




<hr>



### variable has\_pair 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::OccupationCurvature::has_pair;
```




<hr>



### variable step\_previous 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::OccupationCurvature::step_previous;
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

