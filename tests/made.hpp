// A new matrix for a C++ test, made as the engine makes one: by its plan (core/Keys.hpp, key::New).
#pragma once
#include <memory>

#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/math/EntryPlan.hpp"

// `in_file`: in a temporary file, as past the memory; else in RAM.
template <class C>
std::unique_ptr<C> made(const pycauset::core::Shape& shape, bool in_file = false) {
    const int64_t before = pycauset::core::budget::set_thread_request(in_file ? 0 : pycauset::core::budget::kInRam);
    auto out = pycauset::as_class<C>(pycauset::new_matrix(shape, pycauset::core::How::Placed).out);
    pycauset::core::budget::set_thread_request(before);
    return out;
}
