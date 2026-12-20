

# Struct OpenOrbitalOptimizer::SCFSolver::RotationStepContext



[**ClassList**](annotated.md) **>** [**RotationStepContext**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1RotationStepContext.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  [**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals)&lt; Torb &gt; | [**C\_pseudo**](#variable-c_pseudo)  <br> |
|  Tbase | [**E\_ref**](#variable-e_ref)   = `0`<br> |
|  std::vector&lt; [**OrbitalRotation**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalrotation) &gt; | [**dofs**](#variable-dofs)  <br> |
|  std::vector&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; &gt; | [**eps**](#variable-eps)  <br> |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**g**](#variable-g)  <br> |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**g\_occ**](#variable-g_occ)  <br> |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**h**](#variable-h)  <br> |
|  bool | [**is\_complex**](#variable-is_complex)   = `false`<br> |
|  size\_t | [**n\_dof**](#variable-n_dof)   = `0`<br> |
|  size\_t | [**n\_occ**](#variable-n_occ)   = `0`<br> |
|  size\_t | [**n\_par**](#variable-n_par)   = `0`<br> |
|  OrbitalOccupations&lt; Tbase &gt; | [**n\_ref**](#variable-n_ref)  <br> |
|  std::vector&lt; size\_t &gt; | [**occupation\_block**](#variable-occupation_block)  <br> |
|  std::vector&lt; size\_t &gt; | [**occupation\_offset**](#variable-occupation_offset)  <br> |












































## Detailed Description


Take one preconditioned scaled-steepest-descent step on the orbital-rotation manifold. Pseudo-diagonalizes the reference Fock matrix within each equal-occupation sub-block to obtain canonical-orbital energy estimates; uses those for a Newton- like diagonal-Hessian preconditioner so that rotations whose natural energy scales span many orders of magnitude are still scaled appropriately. Line-searches along the unitary curve C(t) = C\_pseudo \* exp(t K) by parabolic-fit refinement. Returns true if a strictly lower-energy entry was added to the history, false on stall (no descent, no rotation degrees of freedom, or line search exhausted). 


    
## Public Attributes Documentation




### variable C\_pseudo 

```C++
Orbitals<Torb> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::C_pseudo;
```




<hr>



### variable E\_ref 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::E_ref;
```




<hr>



### variable dofs 

```C++
std::vector<OrbitalRotation> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::dofs;
```




<hr>



### variable eps 

```C++
std::vector<Vector<Tbase> > OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::eps;
```




<hr>



### variable g 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::g;
```




<hr>



### variable g\_occ 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::g_occ;
```



Janak gradient dE/dn\_k = eps\_k on those coordinates.


The chemical potential is deliberately not subtracted: it is the multiplier of the particle-number constraint, and `arh_joint_direction_` recovers it from the constrained solve rather than estimating it. Since every feasible occupation direction conserves the particle number of each type, sum\_k eps\_k d\_k and sum\_k (eps\_k - mu) d\_k agree. 


        

<hr>



### variable h 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::h;
```




<hr>



### variable is\_complex 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::is_complex;
```




<hr>



### variable n\_dof 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::n_dof;
```




<hr>



### variable n\_occ 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::n_occ;
```




<hr>



### variable n\_par 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::n_par;
```




<hr>



### variable n\_ref 

```C++
OrbitalOccupations<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::n_ref;
```




<hr>



### variable occupation\_block 

```C++
std::vector<size_t> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::occupation_block;
```




<hr>



### variable occupation\_offset 

```C++
std::vector<size_t> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationStepContext::occupation_offset;
```



Occupation coordinates, laid out after the n\_par rotation amplitudes: one per orbital of every block that has any, in block order. `occupation_offset` indexes the start of each block and `occupation_block` names the block a coordinate belongs to. The curvature pairs and the joint step share the layout, so a displacement and the gradient change paired with it describe the same coordinate. 


        

<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

