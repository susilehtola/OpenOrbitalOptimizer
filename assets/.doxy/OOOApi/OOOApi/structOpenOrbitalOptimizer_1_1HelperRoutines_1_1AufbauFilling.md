

# Struct OpenOrbitalOptimizer::HelperRoutines::AufbauFilling

**template &lt;class Tbase&gt;**



[**ClassList**](annotated.md) **>** [**OpenOrbitalOptimizer**](namespaceOpenOrbitalOptimizer.md) **>** [**HelperRoutines**](namespaceOpenOrbitalOptimizer_1_1HelperRoutines.md) **>** [**AufbauFilling**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AufbauFilling.md)



[More...](#detailed-description)

* `#include <skeletons.hpp>`















## Classes

| Type | Name |
| ---: | :--- |
| struct | [**Cluster**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AufbauFilling_1_1Cluster.md) <br> |
| struct | [**Orbital**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AufbauFilling_1_1Orbital.md) <br> |






## Public Attributes

| Type | Name |
| ---: | :--- |
|  std::vector&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; &gt; | [**closed**](#variable-closed)  <br> |
|  std::vector&lt; [**Cluster**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AufbauFilling_1_1Cluster.md) &gt; | [**clusters**](#variable-clusters)  <br> |












































## Detailed Description


The Aufbau filling of one particle type, with the degenerate clusters the Fermi level lands in left open.


How the particles of a cluster are shared among its orbitals is what the optimal-damping step searches over, so this records the cluster rather than a choice: `vertex_skeletons` lists every extremal way to fill it, or spreads the particles evenly if there are too many. 


    
## Public Attributes Documentation




### variable closed 

```C++
std::vector<Vector<Tbase> > OpenOrbitalOptimizer::HelperRoutines::AufbauFilling< Tbase >::closed;
```



Occupations of each block, zero on the orbitals of a cluster. Empty when the particle type has no particles to place. 


        

<hr>



### variable clusters 

```C++
std::vector<Cluster> OpenOrbitalOptimizer::HelperRoutines::AufbauFilling< Tbase >::clusters;
```



At most one cluster when the blocks share the particles; at most one per block when each block has its own particle count. 


        

<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/skeletons.hpp`

