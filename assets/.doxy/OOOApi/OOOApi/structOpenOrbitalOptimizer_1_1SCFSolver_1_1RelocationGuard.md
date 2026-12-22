

# Struct OpenOrbitalOptimizer::SCFSolver::RelocationGuard



[**ClassList**](annotated.md) **>** [**RelocationGuard**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1RelocationGuard.md)



_Raises_ `relocating_iterate_` _for the lifetime of the guard._






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  bool & | [**flag**](#variable-flag)  <br> |
|  const bool | [**saved**](#variable-saved)  <br> |
















## Public Functions

| Type | Name |
| ---: | :--- |
|   | [**RelocationGuard**](#function-relocationguard-12) (bool & relocating) <br> |
|   | [**RelocationGuard**](#function-relocationguard-22) (const RelocationGuard &) = delete<br> |
|  RelocationGuard & | [**operator=**](#function-operator) (const RelocationGuard &) = delete<br> |
|   | [**~RelocationGuard**](#function-relocationguard) () <br> |




























## Public Attributes Documentation




### variable flag 

```C++
bool& OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RelocationGuard::flag;
```




<hr>



### variable saved 

```C++
const bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RelocationGuard::saved;
```




<hr>
## Public Functions Documentation




### function RelocationGuard [1/2]

```C++
inline explicit RelocationGuard::RelocationGuard (
    bool & relocating
) 
```




<hr>



### function RelocationGuard [2/2]

```C++
RelocationGuard::RelocationGuard (
    const RelocationGuard &
) = delete
```




<hr>



### function operator= 

```C++
RelocationGuard & RelocationGuard::operator= (
    const RelocationGuard &
) = delete
```




<hr>



### function ~RelocationGuard 

```C++
inline RelocationGuard::~RelocationGuard () 
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

