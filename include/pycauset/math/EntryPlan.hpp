// The plan every family entry makes (E4 site 31; MEMORY_PLAN.md §3.2), one
// line at each: the element-wise families (zip::run, map::run), scan, reduce, gather, save. Built from
// what the entry already has: its operands' storages and the result's class. The operands become
// the plan's records (core::Plan::of: Resident or Streamed, once a call), the result is claimed
// beside them while it fits (placed in RAM by the claim; past it the room places it), and nothing
// below the entry asks the budget again about them.
#pragma once

#include <cstdint>
#include <span>

#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/Types.hpp"

namespace pycauset {

class MatrixBase;

// The bytes of a new result's storage (a triangle's or the symmetric family's packed rows, a
// diagonal's values, bit-packed bool dense and triangular storage, nothing for an identity).
uint64_t result_bytes_of(uint64_t rows, uint64_t cols, DataType dtype, Structure structure);

// The plan of `op` reading `in` (a pending operand by the storages it is made from) into a new
// result of `result` bytes: past the memory a file in the backing directory, checked against its
// disk before it is made, unless `result_file` is false (save's payload, written into the saved
// file). The trivial plan (no state) when nothing it touches is past
// budget::kSmallBytes: every answer is RAM / Resident then by the same rule, and a small call
// reads no figure (an element-wise op of 4 x 4 matrices is a few microseconds).
core::Plan entry_plan(const char* op, std::span<const MatrixBase* const> in, uint64_t result, bool result_file = true);

}  // namespace pycauset
