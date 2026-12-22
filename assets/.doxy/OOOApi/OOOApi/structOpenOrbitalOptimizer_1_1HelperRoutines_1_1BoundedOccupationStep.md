

# Struct OpenOrbitalOptimizer::HelperRoutines::BoundedOccupationStep

**template &lt;class Tbase&gt;**



[**ClassList**](annotated.md) **>** [**OpenOrbitalOptimizer**](namespaceOpenOrbitalOptimizer.md) **>** [**HelperRoutines**](namespaceOpenOrbitalOptimizer_1_1HelperRoutines.md) **>** [**BoundedOccupationStep**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1BoundedOccupationStep.md)



_Result of_ `bounded_occupation_step` _._

* `#include <occupation_newton.hpp>`















## Classes

| Type | Name |
| ---: | :--- |
| struct | [**Pin**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1BoundedOccupationStep_1_1Pin.md) <br>_An occupation that reached a bound during the walk._  |






## Public Attributes

| Type | Name |
| ---: | :--- |
|  bool | [**found**](#variable-found)   = `false`<br>_Whether any step was found. It may still hold non-finite values._  |
|  std::vector&lt; [**Pin**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1BoundedOccupationStep_1_1Pin.md) &gt; | [**pins**](#variable-pins)  <br>_Occupations that hit a bound, in the order they did._  |
|  [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; | [**step**](#variable-step)  <br>_Change of each occupation. The changes sum to zero._  |












































## Public Attributes Documentation




### variable found 

_Whether any step was found. It may still hold non-finite values._ 
```C++
bool OpenOrbitalOptimizer::HelperRoutines::BoundedOccupationStep< Tbase >::found;
```




<hr>



### variable pins 

_Occupations that hit a bound, in the order they did._ 
```C++
std::vector<Pin> OpenOrbitalOptimizer::HelperRoutines::BoundedOccupationStep< Tbase >::pins;
```




<hr>



### variable step 

_Change of each occupation. The changes sum to zero._ 
```C++
Vector<Tbase> OpenOrbitalOptimizer::HelperRoutines::BoundedOccupationStep< Tbase >::step;
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/occupation_newton.hpp`

