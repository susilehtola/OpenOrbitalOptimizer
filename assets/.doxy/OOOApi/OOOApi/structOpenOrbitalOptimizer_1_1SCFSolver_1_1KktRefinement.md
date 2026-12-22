

# Struct OpenOrbitalOptimizer::SCFSolver::KktRefinement



[**ClassList**](annotated.md) **>** [**KktRefinement**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1KktRefinement.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  [**DensityMatrix**](namespaceOpenOrbitalOptimizer.md#typedef-densitymatrix)&lt; Torb, Tbase &gt; | [**accepted\_density**](#variable-accepted_density)  <br> |
|  [**FockBuilderReturn**](namespaceOpenOrbitalOptimizer.md#typedef-fockbuilderreturn)&lt; Torb, Tbase &gt; | [**accepted\_fock**](#variable-accepted_fock)  <br> |
|  std::vector&lt; OccupationCurvature &gt; | [**curvature**](#variable-curvature)  <br>_One record per particle type._  |
|  Tbase | [**entry\_energy**](#variable-entry_energy)   = `0`<br> |
|  bool | [**improved**](#variable-improved)   = `false`<br>_The iterate of the last accepted step, once there is one._  |
|  Tbase | [**trust**](#variable-trust)   = `0`<br>_Largest change of an occupation in one step._  |












































## Detailed Description


Everything `kkt_occupation_refinement_` carries between its steps, apart from the iterate itself. 


    
## Public Attributes Documentation




### variable accepted\_density 

```C++
DensityMatrix<Torb, Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktRefinement::accepted_density;
```




<hr>



### variable accepted\_fock 

```C++
FockBuilderReturn<Torb, Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktRefinement::accepted_fock;
```




<hr>



### variable curvature 

_One record per particle type._ 
```C++
std::vector<OccupationCurvature> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktRefinement::curvature;
```




<hr>



### variable entry\_energy 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktRefinement::entry_energy;
```



Where the refinement started, so that the climb it is allowed is bounded over the whole of it rather than per step. 


        

<hr>



### variable improved 

_The iterate of the last accepted step, once there is one._ 
```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktRefinement::improved;
```




<hr>



### variable trust 

_Largest change of an occupation in one step._ 
```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::KktRefinement::trust;
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

