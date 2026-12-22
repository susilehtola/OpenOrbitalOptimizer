

# Struct OpenOrbitalOptimizer::SCFSolver::KktStepStart



[**ClassList**](annotated.md) **>** [**KktStepStart**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1KktStepStart.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  [**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals)&lt; Torb &gt; | [**C\_pseudo**](#variable-c_pseudo)  <br>_Pseudo-canonical orbitals and their energies._  |
|  std::vector&lt; std::pair&lt; size\_t, size\_t &gt; &gt; | [**active**](#variable-active)  <br>_Block and orbital index of each active orbital, and its energy._  |
|  Tbase | [**energy**](#variable-energy)   = `0`<br> |
|  [**OrbitalEnergies**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalenergies)&lt; Tbase &gt; | [**eps**](#variable-eps)  <br> |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**eps\_active**](#variable-eps_active)  <br> |
|  OrbitalOccupations&lt; Tbase &gt; | [**occupations**](#variable-occupations)  <br> |
|  Tbase | [**residual**](#variable-residual)   = `0`<br> |
|  [**DensityMatrix**](namespaceOpenOrbitalOptimizer.md#typedef-densitymatrix)&lt; Torb, Tbase &gt; | [**state**](#variable-state)  <br> |
|  std::vector&lt; [**Index**](namespaceOpenOrbitalOptimizer.md#typedef-index) &gt; | [**types**](#variable-types)  <br>_Particle type of each active orbital._  |












































## Detailed Description


The iterate a step starts from, with the orbitals the step may move particles between. 


    
## Public Attributes Documentation




### variable C\_pseudo 

_Pseudo-canonical orbitals and their energies._ 
```C++
Orbitals<Torb> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::C_pseudo;
```




<hr>



### variable active 

_Block and orbital index of each active orbital, and its energy._ 
```C++
std::vector<std::pair<size_t, size_t> > OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::active;
```




<hr>



### variable energy 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::energy;
```




<hr>



### variable eps 

```C++
OrbitalEnergies<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::eps;
```




<hr>



### variable eps\_active 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::eps_active;
```




<hr>



### variable occupations 

```C++
OrbitalOccupations<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::occupations;
```




<hr>



### variable residual 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::residual;
```




<hr>



### variable state 

```C++
DensityMatrix<Torb, Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::state;
```




<hr>



### variable types 

_Particle type of each active orbital._ 
```C++
std::vector<Index> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktStepStart::types;
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

