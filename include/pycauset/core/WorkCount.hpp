#pragma once
// Work counted where it is handed out (documentation/dev/design/LAYER_ENFORCEMENT.md §4.9): the
// third quantity of a call's cost beside its device bytes and its peak memory. Every BLAS / LAPACK
// call adds its multiply-adds here (compute/cpu/Blas.hpp's typed routines: the only door to the
// library), so a call's arithmetic is measured, not reported by the routine that did it, and a
// term of the wrong order (a c^3 per step where c per step was declared: the block eigensolver's
// Ritz step at k = 300) shows at CI scale as counted work against the declared formula.
//
// Units: multiply-adds (a real m x k by k x n product is m n k; a complex one 4 m n k). BLAS's
// counts are exact; a LAPACK driver's is its textbook count (LAWN 41) and, for the iterative ones
// (eigenvalues, SVD, Schur), a model. The progress line's first estimate of a blocking call is the
// same figure over a learned rate (compute/cpu/WorkEstimate.hpp): one count, no second estimate.
// The total is the process's: a meter takes the difference over a call.
//
// Two kinds, each piece of arithmetic counted once, where it is done: `library`, the BLAS / LAPACK
// calls; `kernels`, the engine's own loops: a family's elements (map, zip, reduce, scan, gather:
// one unit an element of the region the loop walks, counted as the loop is handed out) and the
// operator applications that reach no library (the order layer's products, the closure and bit
// operators of the iterative eigensolvers among them: a stored pair times a lane each; the packed
// and half-precision matrix-vector kernels: a stored value times a vector each). A kernel that
// hands its work to BLAS counts nothing itself (the library call counts it).

#include <cstdint>

namespace pycauset::work {

enum class Kind : int { library = 0, kernels = 1 };

void add(double units, Kind kind = Kind::library);
// Units counted so far by this process, of both kinds.
double total();
// Of one kind.
double of(Kind kind);

}  // namespace pycauset::work
