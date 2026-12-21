

# File quad\_support.hpp



[**FileList**](files.md) **>** [**openorbitaloptimizer**](dir_3072c93c56dfbbd2cb4eee0809487533.md) **>** [**quad\_support.hpp**](quad__support_8hpp.md)

[Go to the source code of this file](quad__support_8hpp_source.md)



* `#include <complex>`
* `#include <limits>`
* `#include <ostream>`
* `#include <Eigen/Core>`













## Namespaces

| Type | Name |
| ---: | :--- |
| namespace | [**Eigen**](namespaceEigen.md) <br> |


## Classes

| Type | Name |
| ---: | :--- |
| struct | [**NumTraits&lt; \_Float128 &gt;**](structEigen_1_1NumTraits_3_01__Float128_01_4.md) &lt;&gt;<br> |






















## Public Functions

| Type | Name |
| ---: | :--- |
|  std::ostream & | [**operator&lt;&lt;**](#function-operator) (std::ostream & os, \_Float128 x) <br> |
|  std::basic\_ostream&lt; CharT, Traits &gt; & | [**operator&lt;&lt;**](#function-operator_1) (std::basic\_ostream&lt; CharT, Traits &gt; & os, const std::complex&lt; \_Float128 &gt; & z) <br> |




























## Public Functions Documentation




### function operator&lt;&lt; 

```C++
inline std::ostream & operator<< (
    std::ostream & os,
    _Float128 x
) 
```



Opt-in glue making `_Float128` (the ISO C23 quad-precision type, available in GCC 13+/Clang 18+ with libstdc++ &gt;= 14) usable as a Tbase for SCFSolver. libstdc++ already specialises std::numeric\_limits and provides std::abs/sqrt/exp/log/pow/isnan/... for \_Float128, but only when compiled as C++23 or newer (the overloads are gated by \_\_cpp\_lib\_extended\_float). The missing pieces are an Eigen::NumTraits specialisation and an ostream insertion operator that resolves the otherwise-ambiguous lookup chain.


Requirements for consumers of this header:
* compile with -std=c++23 (or newer)
* link against libquadmath (system library for some helpers; Eigen itself only needs the language type) Include this header BEFORE the first Eigen header — the operator&lt;&lt;(ostream, \_Float128) declaration needs to be visible during Eigen's two-phase template lookup, and that means it must precede Eigen's IO.h definition. libstdc++ does not provide a stream output operator for \_Float128. Without one, any ostream insertion on x86-64 is ambiguous because the implicit conversions to float / double / long double all rank equally. Provide an explicit overload routed through long double — precision past ~19 digits is lost in print, but this is a development-time diagnostic path, not a serialisation format.




On targets where long double already is binary128 (aarch64, PowerPC IEEE long double, ...) the existing operator&lt;&lt;(long double) is an exact match for \_Float128 too, and adding our overload would itself create an ambiguity. Skip it there. 


        

<hr>



### function operator&lt;&lt; 

```C++
template<class CharT, class Traits>
std::basic_ostream< CharT, Traits > & operator<< (
    std::basic_ostream< CharT, Traits > & os,
    const std::complex< _Float128 > & z
) 
```



The same insertion for a complex quad, which does not follow from the one above.


libstdc++ streams a std::complex by inserting its two components from inside namespace std. Ordinary unqualified lookup there stops at the first scope holding any declaration of the name, and std is full of operator&lt;&lt; declarations, so it never reaches the one above in the global namespace. Argument-dependent lookup does not recover it either: \_Float128 is a built-in type and so contributes no associated namespace, while the stream contributes only std. What remains are the member overloads for float, double and long double, each needing a conversion and all ranking equally  so streaming a std::complex&lt;\_Float128&gt; is not merely imprecise but ambiguous, and the quad instantiation fails to compile the moment a caller prints one.


Inserting the complex itself is what callers actually write, and this overload is found by the ordinary lookup that runs from their scope. It beats the std template on partial ordering, holding std::complex&lt;\_Float128&gt; fixed where that one takes any std::complex&lt;T&gt;, so the components are inserted here  in the global namespace, where the operator above is visible  rather than inside std, where it is not. The layout matches libstdc++'s own. 


        

<hr>

------------------------------
The documentation for this class was generated from the following file `openorbitaloptimizer/quad_support.hpp`

