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

#include <cstdint>

namespace pycauset::work {

void add(double units);
// Multiply-adds counted so far by this process.
double total();

}  // namespace pycauset::work
