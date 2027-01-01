// The plan every family entry makes (E4 site 31; MEMORY_PLAN.md §3.2): the element-wise families (zip::run,
// map::made), scan, reduce, gather, save. Built from what the entry already has: its operands' storages and the
// storages it makes, each declared once (EntryCost, core::Stores) and made by the plan (core::Plan::make). The
// operands become the plan's records (core::Plan::of: Resident or Streamed, once a call), the result is claimed
// beside them while it fits (placed in RAM by the claim), and nothing below the entry asks the budget again about them.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <span>

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/vector/DenseVector.hpp"

namespace pycauset {

class MatrixBase;

// The bytes of a new result's storage: the class's own size (ObjectFactory::storage_bytes), its rows'
// padding included (the bit rows' 64 bytes, the packed rows' 64 bits). Counted without it, a bool
// or small-element triangle's claim did not cover its placement (Plan::place), and the result went
// to a file between one and about two results of room (PR 533).
uint64_t result_bytes_of(uint64_t rows, uint64_t cols, DataType dtype, Structure structure);
// The same for a kernel that makes its storage by its own element type T.
template <typename T>
uint64_t result_bytes_of(uint64_t rows, uint64_t cols, Structure structure) {
    return result_bytes_of(rows, cols, MatrixTraits<T>::data_type, structure);
}

// A call's working memory: refused where the room does not hold it, or claimed as far as it goes.
enum class Work { needed, wanted };

// The most a walk that takes `a` once, in bands (values::walk_bands, stream::flat_walk), holds of its file: two bands of a
// 32nd of it, at most 64 MB each; nothing of one in memory. An entry's `work`.
uint64_t band_walk_bytes(const MatrixBase& a);

// What a call on the once-through loop declares: the matrices it reads (a pending operand by the storages it is made
// from), the storages it makes (core::Stores: result, temp) and its working memory (as below).
//
//     EntryCost cost(in, stream::walk_bytes(a), Work::wanted);
//     const auto id = cost.result({rows, cols, dtype, structure, has_diagonal}, core::How::Once, in);
//     core::Plan plan = entry_plan(cost);
//     auto out = plan.make(id);
//
// The trivial plan (no state) when nothing it reads, writes or holds is past budget::kSmallBytes: every answer is
// RAM / Resident then by the same rule, and a small call reads no figure (an element-wise op of 4 x 4 matrices is a
// few microseconds).
struct EntryCost : core::Stores {
    explicit EntryCost(std::span<const MatrixBase* const> reads, uint64_t held = 0, Work how = Work::needed)
        : in(reads), work(held), need(how) {}
    std::span<const MatrixBase* const> in;
    uint64_t work;
    Work need;
    const MemoryMapper* copied = nullptr;  // a storage read whole that is no matrix's (PersistentObject::open_write's old one)
};
core::Plan entry_plan(const EntryCost& cost);

// The working buffers of a step whose route is known only below its call's entry (a kernel's tiles on every thread, its
// copy of a vector), granted to the call while the plan lives: core::Stores::scratch.
template <typename T>
core::Plan scratch_plan(uint64_t count, core::Per per = core::Per::Call) {
    EntryCost cost({});
    cost.scratch<T>(count, per);
    return entry_plan(cost);
}

// What a kernel sized by the `work` its plan gave it holds past that: its least buffers (one block, a slab), held whatever the room.
inline core::Plan past_work(uint64_t held, uint64_t work) { return scratch_plan<char>(held > work ? held - work : 0); }

// A new storage its caller fills while `plan` lives: a gather's result, an array read in, zeros. Never the open
// destination's (an operand may be read in while it is open: made_matrix for a result that may go there).
template <class M>
struct Made {
    core::Plan plan;
    std::unique_ptr<M> out;
};
// `reads`: the matrices read whole while it is filled.
Made<MatrixBase> new_matrix(const core::Shape& shape, core::How how, std::span<const MatrixBase* const> reads = {});
Made<VectorBase> new_vector(uint64_t n, DataType dtype, core::How how, std::span<const MatrixBase* const> reads = {});
template <typename T>
Made<VectorBase> new_vector(uint64_t n, core::How how) {
    return new_vector(n, MatrixTraits<T>::data_type, how);
}
// A new storage as the class it was made of.
template <class C, class M>
std::unique_ptr<C> as_class(std::unique_ptr<M> made) {
    C& typed = cls::expect<C>(*made);
    made.release();
    return std::unique_ptr<C>(&typed);
}
// How a caller that writes every value of a dense matrix or a vector fills it: bits among zeros (a row's padding).
inline core::How every_value(DataType dtype) { return rules::element_bits(dtype) < 8 ? core::How::Placed : core::How::Once; }

// The one storage of a step below a call's entry, where its class or dtype is known only there (a product's route
// picks it): made by a plan of its own, inside the call's. A matrix may be the call's result (Destination.hpp).
std::unique_ptr<MatrixBase> made_matrix(const core::Shape& shape, core::How how);
std::unique_ptr<VectorBase> made_vector(uint64_t n, DataType dtype, core::How how);

template <typename T>
std::unique_ptr<VectorBase> made_vector(uint64_t n, core::How how) {
    return made_vector(n, MatrixTraits<T>::data_type, how);
}

// A result that is all zeros, whatever it reads.
inline std::unique_ptr<MatrixBase> zeros(const core::Shape& shape) { return made_matrix(shape, core::How::Placed); }

// A vector of n values, f(i) each (an operand or a result made from values already in memory).
template <typename T, typename F>
std::unique_ptr<VectorBase> vector_of(uint64_t n, const F& f) {
    auto out = made_vector<T>(n, core::How::Once);
    cls::expect<DenseVector<T>>(*out).fill(f);
    return out;
}

// The plan of a routine that makes its own storage still (gather, save, the products' entries
// until they declare it: MEMORY_PLAN.md §10): a call reading `in` into a new
// result of `result` bytes: past the memory a file in the backing directory, checked against its
// disk before it is made, unless `result_file` is false (save's payload, written into the saved
// file). `work`: the
// working memory the call holds beside its result (an operand copied whole into the heap),
// claimed for the call (refused past the room, before anything is made), or
// as far as the room goes (`Work::wanted`: a call that runs whatever is free).
core::Plan entry_plan(std::span<const MatrixBase* const> in, uint64_t result, bool result_file = true,
                      uint64_t work = 0, Work need = Work::needed);

// The same plan from the storages read directly (the order layer's families read a relation's
// storage, not a matrix: order::family_plan), each read `passes` times.
core::Plan entry_plan(std::span<const core::Operand> in, uint64_t result, bool result_file = true,
                      uint64_t work = 0, double passes = 1.0, Work need = Work::needed);

// The plan of a call whose kernel has its own cost (the LAPACK routines', the slabs', the tiled
// product's: its routes and working memory). `reads`: the matrices the call reads (null: none). A
// storage of theirs the cost does not name is declared to the plan here, read once, so no call
// reads a file its plan does not know of; a composed cost (Cost::parts) names all its own. `part`:
// the part of a composed plan this one is (core::Plan::part).
core::Plan entry_plan(std::initializer_list<const MatrixBase*> reads, core::Cost&& cost, core::Plan::Handed part = {});

}  // namespace pycauset
