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
// Each piece of arithmetic is counted once, where it is done, under the shared route that did it
// (Route): `library`, the BLAS / LAPACK calls; the engine's own loops under theirs, together called
// `kernels`: a family's elements (map, zip, reduce, scan, gather: one unit an element of the region the
// loop walks, counted as the loop is handed out), the product kernels that reach no library (the bit and
// integer products; the packed and half-precision matrix-vector kernels: a stored value times a vector
// each) and the order layer's families (a stored pair times a lane each). A kernel that hands its work to
// BLAS counts nothing itself (the library call counts it).
//
// So the difference over a call also says which shared routes its values went through, and how many
// of them. The operator table names each public operation's routes (core/Operators.hpp), and
// tests/engine/test_operation_routes.py holds the two together: a loop of an operation's own counts
// nothing here. The routes are a closed set: a new one is a new shared layer.

#include <cstdint>
#include <string_view>

namespace pycauset::work {

enum class Route : int { library, map, zip, reduce, scan, gather, product, order };
inline constexpr std::string_view kRouteNames[] = {"library", "map", "zip", "reduce", "scan", "gather", "product", "order"};
inline constexpr int kRoutes = 8;

void add(double units, Route route = Route::library);
// Units counted so far by this process, over every route.
double total();
// Of one route.
double of(Route route);

}  // namespace pycauset::work
