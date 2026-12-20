

# Struct OpenOrbitalOptimizer::SCFSolver::ARHModel



[**ClassList**](annotated.md) **>** [**ARHModel**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1ARHModel.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  [**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; | [**B**](#variable-b)  <br> |
|  [**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; | [**Q**](#variable-q)  <br> |
|  [**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; | [**W**](#variable-w)  <br> |
|  size\_t | [**n\_occupation**](#variable-n_occupation)   = `0`<br> |
|  size\_t | [**n\_rotation**](#variable-n_rotation)   = `0`<br> |
|  Tbase | [**occupation\_scale**](#variable-occupation_scale)   = `1`<br> |
|  Tbase | [**rotation\_curvature**](#variable-rotation_curvature)   = `0`<br> |
















## Public Functions

| Type | Name |
| ---: | :--- |
|  ARHModel | [**rotation\_block**](#function-rotation_block) () const<br> |




























## Detailed Description


Low-rank factors of the augmented Roothaan-Hall Hessian model, H = Omega + W Q^T + Q W^T - Q B Q^T, in the joint rotation-occupation coordinates the curvature pairs are built in. 


    
## Public Attributes Documentation




### variable B 

```C++
Matrix<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::ARHModel::B;
```




<hr>



### variable Q 

```C++
Matrix<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::ARHModel::Q;
```




<hr>



### variable W 

```C++
Matrix<Tbase> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::ARHModel::W;
```




<hr>



### variable n\_occupation 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::ARHModel::n_occupation;
```




<hr>



### variable n\_rotation 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::ARHModel::n_rotation;
```




<hr>



### variable occupation\_scale 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::ARHModel::occupation_scale;
```



Metric factor the occupation coordinates carry, from rescale\_occupation\_coordinates\_: a displacement reads occupation\_scale \* dn in these coordinates, so a gradient handed to the solve is divided by it and a step that comes back is divided by it again to return to electrons. 


        

<hr>



### variable rotation\_curvature 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::ARHModel::rotation_curvature;
```



Average curvature the rotation directions report, which after the scaling is what the occupation ones carry too, and is therefore the diagonal both halves add the level shift to. Zero where the history reported none. 


        

<hr>
## Public Functions Documentation




### function rotation\_block 

```C++
inline ARHModel ARHModel::rotation_block () const
```



The rotation-rotation block of the model. Q and W are restricted to their rotation rows and B  built from the full inner products, and so carrying what the occupation coordinates contributed  is left alone. 


        

<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

