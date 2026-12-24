

# Namespace OpenOrbitalOptimizer::HelperRoutines



[**Namespace List**](namespaces.md) **>** [**OpenOrbitalOptimizer**](namespaceOpenOrbitalOptimizer.md) **>** [**HelperRoutines**](namespaceOpenOrbitalOptimizer_1_1HelperRoutines.md)




















## Classes

| Type | Name |
| ---: | :--- |
| struct | [**AEDIISResult**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AEDIISResult.md) &lt;class Tbase&gt;<br>_Minimised weights plus how the minimisation ended._  |
| struct | [**AufbauFilling**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AufbauFilling.md) &lt;class Tbase&gt;<br> |
| struct | [**BoundedOccupationStep**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1BoundedOccupationStep.md) &lt;class Tbase&gt;<br>_Result of_ `bounded_occupation_step` _._ |


## Public Types

| Type | Name |
| ---: | :--- |
| enum  | [**AEDIISExit**](#enum-aediisexit)  <br> |




















## Public Functions

| Type | Name |
| ---: | :--- |
|  [**AEDIISResult**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AEDIISResult.md)&lt; Tbase &gt; | [**aediis\_weights**](#function-aediis_weights) (const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & b, const [**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; & A) <br>_Calculate ADIIS weights by minimizing quadratic form._  |
|  [**BoundedOccupationStep**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1BoundedOccupationStep.md)&lt; Tbase &gt; | [**bounded\_occupation\_step**](#function-bounded_occupation_step) (const [**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; & H, const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & energies, const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & occupations, const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & maximum\_occupations, const std::vector&lt; [**Index**](namespaceOpenOrbitalOptimizer.md#typedef-index) &gt; & types={}) <br> |
|  std::pair&lt; T, T &gt; | [**cubic\_polynomial\_zeros**](#function-cubic_polynomial_zeros) (T a0, T a1, T a2, T a3) <br> |
|  void | [**enumerate\_cluster\_vertices**](#function-enumerate_cluster_vertices) (const std::vector&lt; Tbase &gt; & capacities, Tbase particles, Tbase total\_capacity, Tbase tol, Emit && emit) <br> |
|  T | [**evaluate\_polynomial**](#function-evaluate_polynomial) (const std::array&lt; T, N &gt; & coeffs, T x) <br> |
|  std::tuple&lt; T, T, T, T &gt; | [**fit\_cubic\_polynomial\_with\_derivatives**](#function-fit_cubic_polynomial_with_derivatives) (T E0, T dE0, T x1, T E1, T dE1) <br> |
|  std::vector&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; &gt; | [**mean\_skeleton**](#function-mean_skeleton) (const std::vector&lt; std::vector&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; &gt; &gt; & skeletons) <br>_Mean of a non-empty set of skeletons._  |
|  void | [**project\_onto\_unit\_simplex**](#function-project_onto_unit_simplex) ([**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; T &gt; & v) <br> |
|  std::vector&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; &gt; | [**proportional\_skeleton**](#function-proportional_skeleton) (const [**AufbauFilling**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AufbauFilling.md)&lt; Tbase &gt; & filling) <br> |
|  std::pair&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt;, Tbase &gt; | [**solve\_polytope\_qp**](#function-solve_polytope_qp) (const [**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; & H, const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & g, Tbase E\_orig, const std::vector&lt; size\_t &gt; & particle\_off, const std::vector&lt; size\_t &gt; & particle\_len) <br> |
|  bool | [**symmetric\_rank\_one\_update**](#function-symmetric_rank_one_update) ([**Matrix**](namespaceOpenOrbitalOptimizer.md#typedef-matrix)&lt; Tbase &gt; & H, const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & step, const [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; & change) <br> |
|  std::vector&lt; std::vector&lt; [**Vector**](namespaceOpenOrbitalOptimizer.md#typedef-vector)&lt; Tbase &gt; &gt; &gt; | [**vertex\_skeletons**](#function-vertex_skeletons) (const [**AufbauFilling**](structOpenOrbitalOptimizer_1_1HelperRoutines_1_1AufbauFilling.md)&lt; Tbase &gt; & filling, Tbase tol) <br> |




























## Public Types Documentation




### enum AEDIISExit 

```C++
enum OpenOrbitalOptimizer::HelperRoutines::AEDIISExit {
    trivial,
    converged,
    iteration_cap
};
```



How the A/EDIIS weight minimisation finished. The caller logs this; the routine itself takes no log sink, which is what lets it live outside the solver. 


        

<hr>
## Public Functions Documentation




### function aediis\_weights 

_Calculate ADIIS weights by minimizing quadratic form._ 
```C++
template<class Tbase>
AEDIISResult < Tbase > OpenOrbitalOptimizer::HelperRoutines::aediis_weights (
    const Vector < Tbase > & b,
    const Matrix < Tbase > & A
) 
```




<hr>



### function bounded\_occupation\_step 

```C++
template<class Tbase>
BoundedOccupationStep < Tbase > OpenOrbitalOptimizer::HelperRoutines::bounded_occupation_step (
    const Matrix < Tbase > & H,
    const Vector < Tbase > & energies,
    const Vector < Tbase > & occupations,
    const Vector < Tbase > & maximum_occupations,
    const std::vector< Index > & types={}
) 
```



Newton step to occupations at which the orbitals share a chemical potential, within the bounds on each occupation. `H` holds the derivatives of the orbital energies by the occupations.


The step is expressed in the occupations themselves, with the particle number carried by an explicit multiplier, rather than as transfers against one chosen orbital. What we want is the point where every orbital shares a chemical potential,


eps\_k + sum\_l H\_kl dn\_l = mu, sum\_l dn\_l = 0,


which is the bordered system solved here. Two things follow from writing it this way. mu comes out of the solve instead of being averaged over the fractional orbitals, and taking an orbital out of the active set is the deletion of a row and a column  which is what makes the bound handling expressible at all. In the transfer parametrisation the reference orbital appears in every coordinate, so pinning _it_ redefines all of them.


`types` gives the particle type of each orbital, counted from zero. Every type conserves its own particle number and has its own mu, so it gets its own border; `H` couples them. An empty `types` means that all orbitals are of one type.


If the step drives an occupation past zero or past its maximum, the model is telling us that orbital belongs at the bound. Take the step as far as the bound, pin the orbital there, and solve again over what is left  the standard primal active-set walk, which terminates in at most one pass per orbital. Scaling the whole step back instead, so that nothing ever quite pins, would keep an orbital the model wants empty in the active set indefinitely, creeping toward a bound it never reaches. 


        

<hr>



### function cubic\_polynomial\_zeros 

```C++
template<typename T>
std::pair< T, T > OpenOrbitalOptimizer::HelperRoutines::cubic_polynomial_zeros (
    T a0,
    T a1,
    T a2,
    T a3
) 
```



Return the (real) zeros of the derivative f'(x) = a1 + 2\*a2\*x + 3\*a3\*x^2 of the cubic polynomial f(x) = a0 + a1\*x + a2\*x^2 + a3\*x^3, i.e. the candidate extrema of f. Throws if no real roots exist. 


        

<hr>



### function enumerate\_cluster\_vertices 

```C++
template<class Tbase, class Emit>
void OpenOrbitalOptimizer::HelperRoutines::enumerate_cluster_vertices (
    const std::vector< Tbase > & capacities,
    Tbase particles,
    Tbase total_capacity,
    Tbase tol,
    Emit && emit
) 
```



Enumerate the extremal vertices of a single degenerate cluster's filling polytope V = { n in R^N : 0 &lt;= n\_k &lt;= c\_k, sum\_k n\_k = m } via branch-and-bound DFS with O(K \* N\_group) compact-key deduplication (no 63-orbital bitmask ceiling, no O(K^2) full-block comparisons). Each vertex has a subset S fully filled (n\_k = c\_k) and at most one residual index carrying m - sum\_{k in S} c\_k.


`emit` is called with the occupations of each vertex. Two occupations closer than `tol` count as equal. 


        

<hr>



### function evaluate\_polynomial 

```C++
template<typename T, size_t N>
T OpenOrbitalOptimizer::HelperRoutines::evaluate_polynomial (
    const std::array< T, N > & coeffs,
    T x
) 
```



Evaluate a polynomial with the given coefficients (index i = coefficient of x^i) at `x` via Horner's scheme. 


        

<hr>



### function fit\_cubic\_polynomial\_with\_derivatives 

```C++
template<typename T>
std::tuple< T, T, T, T > OpenOrbitalOptimizer::HelperRoutines::fit_cubic_polynomial_with_derivatives (
    T E0,
    T dE0,
    T x1,
    T E1,
    T dE1
) 
```



Fit cubic polynomial f(x) = a0 + a1\*x + a2\*x^2 + a3\*x^3 to the data {f(0)=E0, f'(0)=dE0, f(x1)=E1, f'(x1)=dE1}. 


        

<hr>



### function mean\_skeleton 

_Mean of a non-empty set of skeletons._ 
```C++
template<class Tbase>
std::vector< Vector < Tbase > > OpenOrbitalOptimizer::HelperRoutines::mean_skeleton (
    const std::vector< std::vector< Vector < Tbase > > > & skeletons
) 
```




<hr>



### function project\_onto\_unit\_simplex 

```C++
template<typename T>
void OpenOrbitalOptimizer::HelperRoutines::project_onto_unit_simplex (
    Vector < T > & v
) 
```



Project `v` onto the simplex {v\_i &gt;= 0, sum(v) &lt;= 1}: negative entries are clamped to zero, and if the sum then still exceeds one the whole vector is rescaled by 1/sum.


Rescaling rather than merely capping the sum matters wherever the individual entries are used as weights in their own right: capping the sum alone would leave the entries summing to more than one while the complementary weight (1 - sum) went to zero, which shifts the total.


Used on the ODA polytope parameters, where the QP solver enforces the simplex only to the accuracy of its constrained linear solve. An ill-conditioned reduced Hessian  what a density projected between two different basis sets produces  can leave the sum above one by of order cond \* eps, which hands the reference density a negative weight and yields a non-positive-semidefinite mixed density. 


        

<hr>



### function proportional\_skeleton 

```C++
template<class Tbase>
std::vector< Vector < Tbase > > OpenOrbitalOptimizer::HelperRoutines::proportional_skeleton (
    const AufbauFilling < Tbase > & filling
) 
```



`filling` with the particles of each cluster spread over its orbitals in proportion to their capacities. This lies strictly inside the polytope, conserves the particle number, and coincides with the centroid of the vertices when the capacities are equal. 


        

<hr>



### function solve\_polytope\_qp 

```C++
template<class Tbase>
std::pair< Vector < Tbase >, Tbase > OpenOrbitalOptimizer::HelperRoutines::solve_polytope_qp (
    const Matrix < Tbase > & H,
    const Vector < Tbase > & g,
    Tbase E_orig,
    const std::vector< size_t > & particle_off,
    const std::vector< size_t > & particle_len
) 
```



Minimise ½ lam^T H lam + g^T lam on the product-of-simplices polytope { lam : lam\_i &gt;= 0, sum\_{i in particle p} lam\_i &lt;= 1 } via a primal active-set QP. Working set is the indices of axes pinned at zero plus the particles whose sum-cap is binding; each iteration solves for the Newton step from the current iterate among the directions that keep every binding sum unchanged, walks the longest feasible step in that direction, and either drops the most-negative Lagrange multiplier or adds the blocking constraint to the working set. The cost is polynomial in the polytope dimension, which matters because enumerating faces instead would cost 2^(n\_p+1)-1 per particle  intractable for the npars in the tens that show up when several differently-occupied orbitals straddle the Aufbau Fermi level in a large degenerate group. H is symmetric but not necessarily positive-definite; the algorithm still terminates because of the iteration cap. Directions without curvature are followed to the boundary. Scaling H and g by a common factor leaves the minimiser unchanged. 


        

<hr>



### function symmetric\_rank\_one\_update 

```C++
template<class Tbase>
bool OpenOrbitalOptimizer::HelperRoutines::symmetric_rank_one_update (
    Matrix < Tbase > & H,
    const Vector < Tbase > & step,
    const Vector < Tbase > & change
) 
```



Symmetric rank-one update of `H` that makes it satisfy the secant condition `H step = change`. Returns whether it was applied.


The usual safeguard: the rank-one update is unbounded where the pair says nothing about the curvature along the step, and applying it there is worse than keeping the stale value. The bound may not lie below the roundoff in the overlap of two orthogonal vectors, which would pass for signal. 


        

<hr>



### function vertex\_skeletons 

```C++
template<class Tbase>
std::vector< std::vector< Vector < Tbase > > > OpenOrbitalOptimizer::HelperRoutines::vertex_skeletons (
    const AufbauFilling < Tbase > & filling,
    Tbase tol
) 
```



Every way to fill the clusters of `filling` extremally: the product, over the clusters, of the vertices of each. A filling without clusters has one skeleton, and one without particles none. 


        

<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/occupation_newton.hpp`

