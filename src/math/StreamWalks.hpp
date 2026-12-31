#pragma once
// The walk of the steps without a running value (StreamFamily.hpp: elements_of), compiled here and nowhere else: a unit
// StreamWalks*.cpp per kind of compute type lists the types the map and zip families have (a pair that is missing
// does not link).
#define PYCAUSET_STREAM_WALKS
#include "StreamFamily.hpp"

// One walk: compute type, stored type, operands, kMeasured, kOnlyRead, kSame.
#define PYCAUSET_WALK(C, Out, N, M, O, S)                                                                         \
    template void elements_of(const AnyStep<C, Out, N, M, O, S>&, const std::array<const MatrixBase*, N>&, MatrixBase&, bool);
// A bool result: a predicate of one operand, comparisons and logic of two and three.
#define PYCAUSET_WALKS_BOOL(C)            \
    PYCAUSET_WALK(C, bool, 1, false, false, false) \
    PYCAUSET_WALK(C, bool, 2, true, false, false)  \
    PYCAUSET_WALK(C, bool, 3, true, false, false)
// A result of one operand: an operation, a conversion.
#define PYCAUSET_WALKS_ONE(C, Out)        \
    PYCAUSET_WALK(C, Out, 1, false, false, false) \
    PYCAUSET_WALK(C, Out, 1, false, false, true)
// Of one, two and three operands.
#define PYCAUSET_WALKS(C, Out)            \
    PYCAUSET_WALKS_ONE(C, Out)            \
    PYCAUSET_WALK(C, Out, 2, true, false, false) \
    PYCAUSET_WALK(C, Out, 3, true, false, false)
// An integer result: also of an operation whose results are not measured (& | ^).
#define PYCAUSET_WALKS_INT(C, Out)        \
    PYCAUSET_WALKS(C, Out)                \
    PYCAUSET_WALK(C, Out, 2, false, false, false)
