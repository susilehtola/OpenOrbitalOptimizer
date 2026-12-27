

# Struct OpenOrbitalOptimizer::SCFSolver::RotationHistory



[**ClassList**](annotated.md) **>** [**RotationHistory**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1RotationHistory.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**direction**](#variable-direction)  <br> |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**displacement**](#variable-displacement)  <br> |
|  std::vector&lt; [**OrbitalRotation**](namespaceOpenOrbitalOptimizer.md#typedef-orbitalrotation) &gt; | [**dofs**](#variable-dofs)  <br> |
|  [**Orbitals**](namespaceOpenOrbitalOptimizer.md#typedef-orbitals)&lt; Torb &gt; | [**frame**](#variable-frame)  <br> |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**gradient**](#variable-gradient)  <br> |
|  std::deque&lt; Tbase &gt; | [**rho**](#variable-rho)  <br> |
|  std::deque&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; &gt; | [**s**](#variable-s)  <br> |
|  Tbase | [**slope**](#variable-slope)   = `0`<br> |
|  std::deque&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; &gt; | [**y**](#variable-y)  <br> |












































## Detailed Description


What the CG and L-BFGS steps remember of earlier rotations.


`gradient` is the gradient the last accepted step started from, and `displacement` the rotation it made. CG continues from the `direction` of that step, with `slope` the product of the gradient and its preconditioned self. L-BFGS turns the first two into a curvature pair once the gradient at the end of the step is known, and keeps the last maximum\_history\_length\_ of the pairs in `s`, `y` and `rho`.


All of these are expressed in the orbitals `frame`, those the step ended at. The next step works in other orbitals, since canonicalisation mixes the ones with equal occupations and can flip their signs, so `transport_rotation_history_` carries the vectors over first. 


    
## Public Attributes Documentation




### variable direction 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::direction;
```




<hr>



### variable displacement 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::displacement;
```




<hr>



### variable dofs 

```C++
std::vector<OrbitalRotation> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::dofs;
```




<hr>



### variable frame 

```C++
Orbitals<Torb> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::frame;
```




<hr>



### variable gradient 

```C++
Vector<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::gradient;
```




<hr>



### variable rho 

```C++
std::deque<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::rho;
```




<hr>



### variable s 

```C++
std::deque<Vector<Tbase> > OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::s;
```




<hr>



### variable slope 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::slope;
```




<hr>



### variable y 

```C++
std::deque<Vector<Tbase> > OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RotationHistory::y;
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

