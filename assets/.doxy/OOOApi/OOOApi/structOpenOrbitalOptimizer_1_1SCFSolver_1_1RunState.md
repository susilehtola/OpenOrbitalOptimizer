

# Struct OpenOrbitalOptimizer::SCFSolver::RunState



[**ClassList**](annotated.md) **>** [**RunState**](structOpenOrbitalOptimizer_1_1SCFSolver_1_1RunState.md)



[More...](#detailed-description)






















## Public Attributes

| Type | Name |
| ---: | :--- |
|  AllowedMethods | [**allowed**](#variable-allowed)  <br>_Methods the caller allows._  |
|  BurstWatch | [**burst**](#variable-burst)  <br> |
|  std::map&lt; std::string, std::any &gt; | [**callback\_data**](#variable-callback_data)  <br>_Data to pass to the callback function._  |
|  bool | [**degeneracy\_checked**](#variable-degeneracy_checked)   = `false`<br> |
|  std::vector&lt; FockMatrix&lt; Torb &gt; &gt; | [**diis\_densities**](#variable-diis_densities)  <br>_Density matrices of the latest DIIS steps, oldest first._  |
|  Tbase | [**diis\_error**](#variable-diis_error)   = `0`<br> |
|  Tbase | [**diis\_max\_error**](#variable-diis_max_error)   = `0`<br> |
|  int | [**failed\_iterations**](#variable-failed_iterations)   = `0`<br>_Consecutive DIIS steps that have not lowered the energy._  |
|  bool | [**fractional**](#variable-fractional)   = `false`<br> |
|  size\_t | [**iteration**](#variable-iteration)   = `0`<br> |
|  bool | [**occupations\_blocked\_reported**](#variable-occupations_blocked_reported)   = `false`<br> |
|  bool | [**oda\_failed**](#variable-oda_failed)   = `false`<br> |
|  size\_t | [**rescue\_iterations**](#variable-rescue_iterations)   = `0`<br> |
|  bool | [**rotation\_failed**](#variable-rotation_failed)   = `false`<br> |
|  size\_t | [**rotation\_steps\_remaining**](#variable-rotation_steps_remaining)   = `0`<br> |
|  StepKind | [**step**](#variable-step)   = `StepKind::DIIS`<br>_Kind of step the next iteration takes._  |
|  bool | [**stopped\_on\_stall**](#variable-stopped_on_stall)   = `false`<br> |


## Public Static Attributes

| Type | Name |
| ---: | :--- |
|  size\_t | [**maximum\_rescue\_iterations**](#variable-maximum_rescue_iterations)   = `2`<br> |














## Public Functions

| Type | Name |
| ---: | :--- |
|  bool | [**diis\_enabled**](#function-diis_enabled) () const<br> |
|  StepKind | [**pick\_next**](#function-pick_next) (std::initializer\_list&lt; StepKind &gt; preferences, StepKind fallback) const<br>_First kind of step in_ `preferences` _that is allowed._ |




























## Detailed Description


Everything one call of `run()` carries between its iterations, apart from the iterate itself. 


    
## Public Attributes Documentation




### variable allowed 

_Methods the caller allows._ 
```C++
AllowedMethods OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::allowed;
```




<hr>



### variable burst 

```C++
BurstWatch OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::burst;
```




<hr>



### variable callback\_data 

_Data to pass to the callback function._ 
```C++
std::map<std::string, std::any> OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::callback_data;
```




<hr>



### variable degeneracy\_checked 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::degeneracy_checked;
```



Whether an ODA step has been taken because DIIS met a degenerate Fermi level. 


        

<hr>



### variable diis\_densities 

_Density matrices of the latest DIIS steps, oldest first._ 
```C++
std::vector<FockMatrix<Torb> > OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::diis_densities;
```




<hr>



### variable diis\_error 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::diis_error;
```



DIIS error of the current iterate, in the norm of `error_norm_` and as the largest element. 


        

<hr>



### variable diis\_max\_error 

```C++
Tbase OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::diis_max_error;
```




<hr>



### variable failed\_iterations 

_Consecutive DIIS steps that have not lowered the energy._ 
```C++
int OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::failed_iterations;
```




<hr>



### variable fractional 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::fractional;
```



Whether the last ODA step left fractional occupations without a gap at the Fermi level. Extrapolating between whole-number fillings cannot reach such a solution, so DIIS is then off. 


        

<hr>



### variable iteration 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::iteration;
```




<hr>



### variable occupations\_blocked\_reported 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::occupations_blocked_reported;
```



Whether the "gradient converged, occupations have not" notice has already been given at full volume this run. 


        

<hr>



### variable oda\_failed 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::oda_failed;
```



For termination when DIIS is not in the allowed set: whether ODA / the orbital rotation have failed since the most recent successful step. The loop exits when every allowed non-DIIS method has failed in succession. 


        

<hr>



### variable rescue\_iterations 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::rescue_iterations;
```



Iterations the stall rescue gave back. The rescue restarts from a better history entry instead of taking a step, so the iteration it spends buys no SCF progress; charging the caller for it would let a rescue on the last iteration end the run on an entry whose convergence was never judged. Capped so that `maximum_iterations` still bounds the work: a rescue needs a history of more than one entry, and leaves one behind, so it cannot fire again until a step has added one. 


        

<hr>



### variable rotation\_failed 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::rotation_failed;
```




<hr>



### variable rotation\_steps\_remaining 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::rotation_steps_remaining;
```



Number of orbital-rotation steps still owed by the current ODA -&gt; orbital-rotation burst, budgeted by orbital\_rotation\_steps\_after\_oda\_ at the ODA transition. 


        

<hr>



### variable step 

_Kind of step the next iteration takes._ 
```C++
StepKind OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::step;
```




<hr>



### variable stopped\_on\_stall 

```C++
bool OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::stopped_on_stall;
```



Whether the loop was left because every method had failed, as opposed to running out of iterations. 


        

<hr>
## Public Static Attributes Documentation




### variable maximum\_rescue\_iterations 

```C++
size_t OpenOrbitalOptimizer::SCFSolver< Torb, Tbase >::RunState::maximum_rescue_iterations;
```




<hr>
## Public Functions Documentation




### function diis\_enabled 

```C++
inline bool RunState::diis_enabled () const
```



Whether DIIS may take the next step. It stands down for fractional occupations only if the other two kinds of step are there to optimise the occupations and the orbitals. 


        

<hr>



### function pick\_next 

_First kind of step in_ `preferences` _that is allowed._
```C++
inline StepKind RunState::pick_next (
    std::initializer_list< StepKind > preferences,
    StepKind fallback
) const
```




<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/scfsolver.hpp`

