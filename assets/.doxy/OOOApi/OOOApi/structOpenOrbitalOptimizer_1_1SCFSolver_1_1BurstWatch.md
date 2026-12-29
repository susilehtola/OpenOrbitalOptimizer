

# Struct OpenOrbitalOptimizer::SCFSolver::BurstWatch



[**ClassList**](annotated.md) **>** [**BurstWatch**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1BurstWatch.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  [**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals)&lt; Torb &gt; | [**C\_pseudo**](#variable-c_pseudo)  <br> |
|  std::vector&lt; std::vector&lt; std::tuple&lt; [**Index**](namespaceOpenOrbitalOptimizer.md#typedef-index), [**Index**](namespaceOpenOrbitalOptimizer.md#typedef-index), Tbase &gt; &gt; &gt; | [**diff\_occ\_pairs**](#variable-diff_occ_pairs)  <br> |
|  [**OrbitalEnergies**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalenergies)&lt; Tbase &gt; | [**eps**](#variable-eps)  <br> |
|  OrbitalOccupations&lt; Tbase &gt; | [**occ**](#variable-occ)  <br> |
|  std::vector&lt; [**IndexVector**](namespaceOpenOrbitalOptimizer.md#typedef-indexvector) &gt; | [**subblock\_id**](#variable-subblock_id)  <br> |
|  bool | [**until\_relaxed**](#variable-until_relaxed)   = `false`<br> |












































## Detailed Description


Snapshot of the pseudo-canonical orbitals, canonical-orbital energies, and equal-occupation sub-block partition captured at the start of each ODA -&gt; orbital-rotation burst. After every rotation step the new pseudo-canonical energies are compared against this snapshot to detect events the rotation step itself cannot see: (i) a sign flip of eps\_i - eps\_j for two differently-occupied orbitals (level crossing across an occupation boundary), or (ii) an orbital that has lost majority overlap with its initial equal- occupation sub-block (qualitative change of orbital character). Either trip ends the burst and hands control back through the {DIIS, ODA} preference list so occupations can be re-evaluated. 


    
## Public Attributes Documentation




### variable C\_pseudo 

```C++
Orbitals<Torb> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::BurstWatch::C_pseudo;
```




<hr>



### variable diff\_occ\_pairs 

```C++
std::vector<std::vector<std::tuple<Index, Index, Tbase> > > OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::BurstWatch::diff_occ_pairs;
```



Per block: list of (i, j, eps\_i - eps\_j at burst start) for every differently-occupied (i, j) pair, i &lt; j. A pair trips tripwire 1 when \|delta\_t - delta\_0\| exceeds optimal\_damping\_degeneracy\_threshold\_, i.e. the gap has moved by more than the energy window ODA uses to cluster orbitals. 


        

<hr>



### variable eps 

```C++
OrbitalEnergies<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::BurstWatch::eps;
```




<hr>



### variable occ 

```C++
OrbitalOccupations<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::BurstWatch::occ;
```




<hr>



### variable subblock\_id 

```C++
std::vector<IndexVector> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::BurstWatch::subblock_id;
```



Per block: index map orbital -&gt; equal-occupation sub-block id at burst start. Two orbitals share an id iff their occupations differ by less than occupation\_change\_threshold\_. 


        

<hr>



### variable until\_relaxed 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::BurstWatch::until_relaxed;
```



Whether the burst relaxes the orbitals for as long as that pays, instead of taking a set number of steps. 


        

<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

