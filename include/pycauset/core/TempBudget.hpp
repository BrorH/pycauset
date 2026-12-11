#pragma once
// A bound on the storage an operation creates for itself while it computes a small result.
//
// A matrix-vector product returns n values; the storage it may need on the way (a vector, a
// copy of a window of the matrix) is of the order of its operands. A route that wrote the
// matrix out in a wider dtype instead took far more: (2 * C) @ x of a causal matrix (bits) and
// int64 values went to the general integer product, which wrote 2 * C out as a dense integer
// matrix (n = 5,000: 818 MB for a 40 KB result), and at n = 200,000 it filled the machine's
// memory and disk until Windows stopped responding. Under a TempBudget scope every new storage (RAM or file) counts; past the bound the creation raises MemoryError
// (storage_error) and nothing more is written. The bound is the caller's (matrix-vector
// products: the operands' own size, or a fraction of the free memory (set_temp_budget_ram_fraction,
// default one half), whichever is larger).
//
// The outermost scope on a thread governs (a product inside a product shares its bound).
// Storage that a lazy result is realized into is the user's object, not a temporary:
// MemoryMapper's realization pauses the count (TempBudgetPause).

#include <cstdint>

namespace pycauset::core {

class TempBudget {
public:
    TempBudget(uint64_t bytes, const char* op);
    ~TempBudget();
    TempBudget(const TempBudget&) = delete;
    TempBudget& operator=(const TempBudget&) = delete;
};

class TempBudgetPause {
public:
    TempBudgetPause();
    ~TempBudgetPause();
    TempBudgetPause(const TempBudgetPause&) = delete;
    TempBudgetPause& operator=(const TempBudgetPause&) = delete;
};

// Called where new storage is created: throws pycauset::storage_error past the bound.
void temp_budget_charge(uint64_t bytes);

// The part of the free memory a bound may use beside its own (default 0.5). Tests set 0 to see a
// refusal at a small size without ever allocating a large temporary. Returns the previous value.
double temp_budget_ram_fraction();
double set_temp_budget_ram_fraction(double f);

}  // namespace pycauset::core
