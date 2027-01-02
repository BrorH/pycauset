// Bindings for tests and measurements: the memory governor's margin and pressure, the
// write-behind, explicit reads and IO hints, and the kernel / IO traces and the access counter.
#include "../compute/ooc/TiledGemm.hpp"
#include "../compute/ooc/SlabLu.hpp"
#include "bindings_common.hpp"
#include "pycauset/core/AccessCounter.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/ReadGate.hpp"
#include "pycauset/core/IoLedger.hpp"
#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"

#include <string>

struct pycauset_bindings::PlanRecords {
    static pycauset::core::NameKey key() { return {}; }
};

namespace pycauset::detail {
uint64_t pool_loops();  // (ParallelUtils.cpp: loops handed to the pool's workers so far)
}

namespace {
py::dict decision_dict(const pycauset::core::Decision& d) {
    py::dict out;
    out["refused"] = d.refused;
    out["at_most"] = d.at_most;
    py::list parts;
    for (int p = 0; p < d.n_parts; ++p) {
        py::dict q;
        q["op"] = d.parts[p].label;
        q["route"] = d.parts[p].route_name;
        q["work"] = d.parts[p].work;
        q["passes"] = d.parts[p].passes;
        q["arithmetic"] = d.parts[p].arithmetic;
        parts.append(q);
    }
    out["parts"] = parts;
    py::list stores;
    static const char* kinds[] = {"operand", "temp", "result"};
    for (const auto& st : d.storages) {
        py::dict q;
        q["name"] = st.name;
        q["kind"] = kinds[static_cast<int>(st.kind)];
        q["bytes"] = st.bytes;
        q["kept"] = st.kept;
        q["read"] = st.read;
        q["write"] = st.write;
        stores.append(q);
    }
    out["storages"] = stores;
    out["work"] = d.work;
    out["peak"] = d.peak;
    out["read"] = d.read;
    out["write"] = d.write;
    out["arithmetic"] = d.arithmetic;
    out["text"] = d.text();
    return out;
}

// A call's steps as one decision: the bytes and the arithmetic of them all, the largest peak and work, refused when
// one is; "steps" holds each. None for no step.
py::object call_dict(const std::vector<pycauset::core::Decision>& steps) {
    if (steps.empty()) return py::none();
    py::list each;
    pycauset::core::Decision sum;
    sum.n_parts = 0;
    py::list parts, stores;
    std::string text;
    for (const auto& d : steps) {
        py::dict one = decision_dict(d);
        for (const auto& p : one["parts"].cast<py::list>()) parts.append(p);
        for (const auto& s : one["storages"].cast<py::list>()) stores.append(s);
        sum.refused |= d.refused, sum.at_most |= d.at_most;
        sum.work = std::max(sum.work, d.work), sum.peak = std::max(sum.peak, d.peak);
        sum.read += d.read, sum.write += d.write, sum.arithmetic += d.arithmetic;
        text += (text.empty() ? "" : " | then ") + d.text();
        each.append(one);
    }
    py::dict out = decision_dict(sum);
    out["parts"] = parts;
    out["storages"] = stores;
    out["text"] = text;
    out["steps"] = each;
    return out;
}
}  // namespace

void bind_diagnostics(py::module_& m) {
    // Test-only: the governor's RAM safety margin. A huge margin makes every operation
    // "not fit in RAM": every new object is file-backed (tests/engine/test_out_of_core.py).
    m.def("_get_ram_safety_margin", []() { return pycauset::core::MemoryGovernor::instance().get_safety_margin(); });
    m.def(
        "_set_ram_safety_margin",
        [](uint64_t bytes) { pycauset::core::MemoryGovernor::instance().set_safety_margin(bytes); },
        py::arg("bytes"));
    // Write-behind (core/WriteBehind.hpp): passes so far, a pass now, the throttle flag (tests).
    m.def("_pool_loops", []() { return pycauset::detail::pool_loops(); },
          "Loops handed to the thread pool's workers so far (a test that small work runs inline).");
    m.def("_write_behind_passes", []() { return pycauset::core::write_behind_passes(); });
    m.def("_set_gemm_panel_flops", [](double flops) { return pycauset::ooc::set_gemm_panel_flops(flops); },
          py::arg("flops"), "Tests only: the flops of one panel of a large product's grid (TiledGemm.hpp; default 2e11, "
                            "0 restores it). Returns the previous setting.");
    m.def("_set_slab_bytes", [](uint64_t bytes) { return pycauset::ooc::set_slab_bytes(bytes); }, py::arg("bytes"),
          "Tests only: the bytes of one column slab of the slab LU (SlabLu.hpp; default 256 MiB, 0 restores it). "
          "Returns the previous setting.");
    m.def("_set_sparse_files", [](bool on) { return pycauset::set_sparse_files(on); }, py::arg("on"),
          "Tests only: new backing files sparse and no disk-room check, for the operands of a previewed call "
          "(never read or written: MemoryMapper.hpp). Returns the previous setting.");
    m.def("_fill_new_storage", [](bool on) { pycauset::UninitializedStorage::fill(on); }, py::arg("on"),
          "Tests only: new storage a call says it writes whole (core::How::Once) comes filled with a pattern, so what "
          "the call left unwritten shows.");
    m.def("_set_slab_group", [](uint64_t group) { return pycauset::ooc::set_slab_group(group); }, py::arg("group"),
          "Tests only: the slabs the slab LU and Cholesky take at a time past the memory (SlabLu.hpp; 0, the default: "
          "as many as the plan's claim holds). Returns the previous setting.");
    m.def("_write_behind_flush_now", []() {
        GilRelease nogil;
        pycauset::core::write_behind_flush_now();
    });
    m.def("_write_behind_throttled", []() { return pycauset::core::write_behind_throttled(); });
    // Memory safety (core/MemoryGovernor.hpp read_pressure, core/WriteBehind.hpp): one reading of
    // the OS's pressure and of PyCauset's own share, with the write-behind's counters (the
    // memory-safety test samples it).
    m.def("_memory_pressure", []() {
        const auto r = pycauset::core::MemoryGovernor::instance().read_pressure();
        const auto w = pycauset::core::write_behind_stats();
        py::dict d;
        d["level"] = static_cast<int>(r.level);
        d["total"] = r.total;
        d["available"] = r.available;
        d["commit_room"] = r.commit_room;
        d["floor"] = r.floor;
        d["system_dirty"] = r.system_dirty;
        d["stall"] = r.stall;
        d["full_stall"] = r.full_stall;
        d["os_low"] = r.os_low;
        d["process_private"] = r.process_private;
        d["process_file_resident"] = r.process_file_resident;
        d["pending"] = w.pending;
        d["budget"] = w.budget;
        d["max_pending"] = w.max_pending;
        d["pauses"] = w.pauses;
        d["budget_waits"] = w.budget_waits;
        d["passes"] = w.passes;
        d["throttled"] = w.throttled;
        d["write_speed"] = w.write_speed;
        d["resident"] = pycauset::core::resident_bytes();
        using pycauset::core::budget::Held;  // (the budget's ledger of what the engine holds)
        d["held_dirty"] = pycauset::core::budget::held(Held::dirty);
        d["held_resident"] = pycauset::core::budget::held(Held::resident);
        d["held_closing"] = pycauset::core::budget::held(Held::closing);
        return d;
    }, "Internal (memory safety): the OS's memory pressure and PyCauset's share, as a dict.");
    m.def("_reset_write_behind_stats", []() { pycauset::core::reset_write_behind_stats(); });
    m.def("_set_pressure_override", [](int level) { pycauset::core::MemoryGovernor::instance().set_pressure_override(level); },
          py::arg("level"), "Internal (tests): every pressure reading reports `level` (0-2); -1: the OS decides.");
    m.def("_set_available_override", [](uint64_t bytes) { pycauset::core::MemoryGovernor::instance().set_available_override(bytes); },
          py::arg("bytes"), "Internal (tests): every reading's available memory and commit room are `bytes`; 0: the system's.");
    m.def("_set_file_pages_override", [](uint64_t bytes) { pycauset::core::MemoryGovernor::instance().set_file_pages_override(bytes); },
          py::arg("bytes"), "Internal (tests): every reading's process file pages in memory are `bytes`; 0: the system's.");
    m.def("_set_held_resident", [](uint64_t bytes) {
              using pycauset::core::budget::Held;
              const uint64_t previous = pycauset::core::budget::held(Held::resident);
              pycauset::core::budget::hold(Held::resident, bytes);
              return previous;
          },
          py::arg("bytes"), "Internal (tests): sets the ledger's held resident bytes (the write-behind's, Windows); returns the previous.");
    m.def("_set_write_budget", [](uint64_t bytes) { pycauset::core::set_write_budget_override(bytes); },
          py::arg("bytes"), "Internal (tests): a fixed dirty-data budget in bytes; 0: the measured one.");
    m.def("_set_io_hints", [](bool write_behind, bool read_ahead, bool resident) {
              pycauset::core::set_io_hints(write_behind, read_ahead, resident);
          },
          py::arg("write_behind"), py::arg("read_ahead"), py::arg("resident") = true,
          "Internal (measurements): write-behind passes / read-ahead hints / resident parts on or off.");
    m.def("_resident_bytes", []() { return pycauset::core::resident_bytes(); },
          "Internal (diagnostics): the bytes file-backed storage keeps resident in total.");
    // Tests: one storage's pages in this process's memory now (IOAccelerator resident_bytes: Windows
    // the working set's, Linux the page cache's), against which the process-wide reading
    // (_memory_pressure's process_file_resident) is checked.
    m.def("_io_resident_bytes", [](const pycauset::MatrixBase& a) {
              const auto mapper = a.shared_mapper();
              if (!mapper || mapper->is_heap()) return uint64_t{0};
              return pycauset::core::resident_bytes(*mapper);
          },
          py::arg("a"), "Internal (tests): the bytes of a's storage resident in this process now.");
    // The memory budget's room and claims (core/MemoryBudget.hpp), for the tests' memory settings.
    m.def("_memory_budget", []() {
        return py::make_tuple(pycauset::core::budget::room(), pycauset::core::budget::claimed());
    });
    // The budget's figures and the terms of its one account (tests/engine/test_room_conservation.py).
    // A file-backed matrix's write-behind view given a resident part of `bytes` (held by choice, as
    // Windows gives a new view: tests/engine/test_room_conservation.py).
    m.def("_write_behind_set_keep", [](const pycauset::MatrixBase& a, uint64_t bytes) {
        const auto mapper = a.shared_mapper();
        if (!mapper || mapper->is_heap()) throw std::invalid_argument("a file-backed matrix");
        pycauset::core::write_behind_set_keep(*mapper, bytes);
    }, py::arg("a"), py::arg("bytes"));
    m.def("_budget_figures", []() {
        namespace b = pycauset::core::budget;
        py::dict d;
        d["room"] = b::room();
        d["machine_room"] = b::machine_room();
        d["room_for_files"] = b::room_for_files();
        d["room_giving_back_files"] = b::room_giving_back_files();
        d["room_for_held"] = b::room_for_held();
        d["room_giving_back_held"] = b::room_giving_back_held();
        d["claimed"] = b::claimed();
        d["held_dirty"] = b::held(b::Held::dirty);
        d["held_resident"] = b::held(b::Held::resident);
        d["held_closing"] = b::held(b::Held::closing);
        d["pool_in_use"] = pycauset::core::pool_in_use();
        d["pool_held"] = pycauset::core::pool_held();
        return d;
    }, "Internal (memory budget): every figure of room, and the ledger's terms, as a dict.");
    // A write-behind pass (what="pass") or the resident parts' release before a refusal
    // ("release_resident", Windows) while a call's plan holds `a` resident (hold) or while no plan
    // does: what it released of it (the process's file pages before and after) and what it spared
    // (tests/engine/test_room_conservation.py: nothing acts on a call's memory but its plan).
    m.def("_plan_hold_probe", [](const pycauset::MatrixBase& a, bool hold, const std::string& what, uint64_t keep) {
        namespace core = pycauset::core;
        const auto mapper = a.shared_mapper();
        if (!mapper || mapper->is_heap()) throw std::invalid_argument("a file-backed matrix");
        auto& gov = core::MemoryGovernor::instance();
        const uint64_t spared0 = core::write_behind_spared();
        py::dict d;
        {
            core::Plan plan;
            if (hold) {
                core::Cost cost;
                cost.label = "a test's plan";
                plan = core::Plan(cost);
                d["residency"] = core::Plan::of(*mapper) == core::Residency::Resident ? "resident" : "streamed";
            }
            gov.forget_reading();
            d["before"] = gov.read_pressure().process_file_resident;
            if (keep) core::write_behind_set_keep(*mapper, keep);
            d["kept"] = core::resident_part(*mapper);
            if (what == "release_resident") core::write_behind_release_resident();
            else core::write_behind_flush_now();
            gov.forget_reading();
            d["after"] = gov.read_pressure().process_file_resident;
        }
        d["spared"] = core::write_behind_spared() - spared0;
        return d;
    }, py::arg("a"), py::arg("hold"), py::arg("what") = "pass", py::arg("keep") = 0);
    // A claim of working memory held from open to close, as a call's plan holds one.
    m.def("_budget_claim_open", [](uint64_t min, uint64_t want) {
        auto* c = new pycauset::core::budget::Claim(min, want);
        return reinterpret_cast<uintptr_t>(c);
    }, py::arg("min"), py::arg("want"));
    m.def("_budget_claim_bytes", [](uintptr_t id) { return reinterpret_cast<pycauset::core::budget::Claim*>(id)->bytes(); },
          py::arg("id"));
    m.def("_budget_claim_close", [](uintptr_t id) { delete reinterpret_cast<pycauset::core::budget::Claim*>(id); },
          py::arg("id"));
    m.def("_set_explicit_reads", [](int mode, uint64_t min_bytes) {
              if (mode < 0 || mode > 2) throw py::value_error("_set_explicit_reads: mode is 0 (off), 1 (auto) or 2 (always)");
              pycauset::core::set_explicit_reads(static_cast<pycauset::core::ExplicitReads>(mode), min_bytes);
          },
          py::arg("mode"), py::arg("min_bytes") = uint64_t{64} << 20,
          "Internal (tests, measurements): explicit reads off (0), automatic (1, the default) or for every "
          "file with a read handle (2); files of at least min_bytes get a read handle when mapped.");
    m.def("_explicit_reads", []() {
              return py::make_tuple(static_cast<int>(pycauset::core::explicit_reads_mode()),
                                    pycauset::core::explicit_read_min_bytes());
          },
          "Internal: the explicit-read (mode, min_bytes).");
    m.def("_set_explicit_writes", [](int mode) {
              if (mode < 0 || mode > 2) throw py::value_error("_set_explicit_writes: mode is 0 (off), 1 (auto) or 2 (always)");
              pycauset::core::set_explicit_writes(static_cast<pycauset::core::ExplicitWrites>(mode));
          },
          py::arg("mode"),
          "Internal (tests, measurements): explicit writes of fresh results off (0), automatic (1, the default: "
          "past the memory) or for every fresh result with a write handle (2).");
    m.def("_explicit_write_bytes", []() { return pycauset::core::explicit_write_bytes(); },
          "Internal (tests): bytes written by explicit writes so far in the process.");
    m.def("_explicit_write_unfilled_stripes", []() { return pycauset::core::explicit_write_unfilled_stripes(); },
          "Internal (tests): stripes the explicit writes' finish() wrote with bytes never put, so far in the process.");
    m.def("_explicit_reads_issued", []() { return pycauset::core::explicit_reads_issued(); },
          "Internal (tests): explicit reads issued so far in the process.");

    m.def("_files_created_bytes", []() { return MemoryMapper::files_created_bytes(); },
          "Internal (tests): bytes of new backing files made so far in the process, temporaries included.");
    m.def("_debug_last_kernel_trace", []() { return pycauset::debug_trace::get_last(); });
    m.def("_debug_clear_kernel_trace", []() { pycauset::debug_trace::clear(); });
    m.def("_debug_kernel_log_start", []() { pycauset::debug_trace::start_log(); });
    m.def("_debug_kernel_log_stop", []() { return pycauset::debug_trace::stop_log(); });
    // The IO trace's per-call work in one call (in Python it cost ~2.6 us per
    // traced call): on this thread's outermost traced call, start the kernel log and return each
    // operand's facts (shape, dtype name, backing file or ":pending:"; None for a non-PyCauset
    // operand, which Python describes); a nested call returns None and logs nothing.
    static thread_local int trace_depth = 0;
    m.def("_trace_open", [](const py::sequence& operands) -> py::object {
        if (trace_depth) return py::none();
        py::list facts(operands.size());
        for (size_t i = 0; i < operands.size(); ++i) {
            const py::handle o = operands[i];
            if (is_matrix_object(o)) {
                const auto& m = o.cast<const pycauset::MatrixBase&>();
                const auto mp = m.shared_mapper();
                facts[i] = py::make_tuple(py::make_tuple(m.rows(), m.cols()),
                                          pycauset::dtype_name(m.get_data_type()),
                                          (mp && mp->is_pending()) ? std::string(":pending:") : m.get_backing_file());
            } else if (is_vector_object(o)) {
                const auto& v = o.cast<const pycauset::VectorBase&>();
                facts[i] = py::make_tuple(py::make_tuple(v.size()),
                                          pycauset::dtype_name(v.get_data_type()), v.get_backing_file());
            } else {
                facts[i] = py::none();
            }
        }
        trace_depth = 1;
        pycauset::debug_trace::start_log();
        return facts;
    }, py::arg("operands"));
    m.def("_trace_close", []() {
        trace_depth = 0;
        return pycauset::debug_trace::stop_log();
    });
    // Virtual per-element accessor counter (operation atlas): start resets and enables,
    // stop disables and returns the count since start.
    m.def("_debug_access_count_start", []() {
        pycauset::access_counter::g_count.store(0);
        pycauset::access_counter::g_enabled.store(true);
    });
    m.def("_debug_access_count_stop", []() {
        pycauset::access_counter::g_enabled.store(false);
        return pycauset::access_counter::g_count.load();
    });

    m.def("_debug_last_io_trace", []() { return pycauset::debug_trace::get_last_io(); });
    m.def("_debug_clear_io_trace", []() { pycauset::debug_trace::clear_io(); });

    // The read gate (core/ReadGate.hpp; tests/atlas/reads.py): the storage of each operand
    // (matrices, vectors; views share their base's) taken away page by page, a `window` share of
    // them given back at a time; stop returns the counts.
    m.def("_debug_read_gate_supported", []() { return pycauset::core::read_gate::supported(); });
    m.def("_debug_read_gate_start", [](const py::list& operands, double window, double cap, bool files) {
        std::vector<pycauset::core::read_gate::Region> regions;
        for (const py::handle& h : operands) {
            const PersistentObject* o = nullptr;
            if (py::isinstance<pycauset::MatrixBase>(h)) o = h.cast<const pycauset::MatrixBase*>();
            else if (py::isinstance<pycauset::VectorBase>(h)) o = h.cast<const pycauset::VectorBase*>();
            else throw py::type_error("_debug_read_gate_start: matrices and vectors only");
            const ::MemoryMapper* mp = o->require_mapper();
            // (A file's mapping too, for the I/O ledger: its explicit reads do not fault, its mapped
            // reads do; tests/engine/io_ledger.py adds the two.)
            if (!mp->is_heap() && !files) throw py::value_error("_debug_read_gate_start: RAM storage only");
            regions.push_back({mp->get_data(PYCAUSET_READ), mp->get_data_size()});
        }
        pycauset::core::read_gate::start(regions, window, cap);
    }, py::arg("operands"), py::arg("window"), py::arg("cap"), py::arg("files") = false);
    // The scratch the last governing plan held against its claims (core/MemoryPlan.hpp,
    // Plan::last_scratch; LAYER_ENFORCEMENT.md §2.3).
    m.def("_plan_scratch", [](bool reset) {
        const auto r = pycauset::core::Plan::last_scratch(pycauset_bindings::PlanRecords::key(), reset);
        py::dict d;
        d["op"] = r.op;
        d["claimed"] = r.claimed;
        d["peak"] = r.peak;
        d["over"] = r.over;
        d["unplanned"] = r.unplanned;
        return d;
    }, py::arg("reset") = false);
    // The memory account checked against the process's private memory (core/MemoryPlan.hpp,
    // Plan::last_account; MEMORY_PLAN.md §10 step 1).
    m.def("_plan_account", [](bool worst, bool reset) {
        const auto r = pycauset::core::Plan::last_account(pycauset_bindings::PlanRecords::key(), worst, reset);
        py::dict d;
        d["op"] = r.op;
        d["claimed"] = r.claimed;
        d["grown"] = r.grown;
        d["unaccounted"] = r.unaccounted;
        d["unaccounted_resident"] = r.unaccounted_resident;
        d["tolerance"] = r.tolerance();
        d["samples"] = r.samples;
        d["within"] = r.within();
        d["within_resident"] = r.within(true);
        return d;
    }, py::arg("worst") = false, py::arg("reset") = false);
    m.def("_account_check", [](bool every) { pycauset::core::Plan::check_account(every); }, py::arg("every"));
    // The steps of `fn` (a call, or several): every governing plan it makes, in order (core/MemoryPlan.hpp,
    // Plan::Steps). _plan_preview: each decides at `room` bytes and no work is done; None when the call made no plan;
    // "whole": whether the preview got to the call's end (else a step read what the preview has no values of).
    // _plan_steps: as the call really runs, now.
    // (How a preview's unwinding crosses Python: past its `except Exception`.)
    static const py::handle previewed = PyErr_NewException("pycauset._pycauset._Previewed", PyExc_BaseException, nullptr);
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const pycauset::core::Plan::Previewed&) {
            PyErr_SetString(previewed.ptr(), "previewed: no work was done");
        }
    });
    m.def("_plan_preview", [](const py::function& fn, uint64_t room) -> py::object {
        pycauset::core::Plan::Steps steps(room);
        bool whole = true;
        try {
            fn();
        } catch (py::error_already_set& e) {
            // (An error after an assumed answer may be that answer's: a mask's count against the values given for it.)
            if (!e.matches(previewed) && !(steps.assumed() && e.matches(PyExc_Exception))) throw;
            whole = false;
        }
        py::object out = call_dict(steps.decisions());
        if (!out.is_none()) out["whole"] = whole;
        return out;
    }, py::arg("fn"), py::arg("room"));
    // (Before a finished file takes its name.)
    m.def("_refuse_in_preview", []() {
        if (pycauset::core::Plan::previews()) throw pycauset::core::Plan::Previewed{};
    });
    m.def("_plan_steps", [](const py::function& fn) -> py::object {
        pycauset::core::Plan::Steps steps;
        fn();
        return call_dict(steps.decisions());
    }, py::arg("fn"));
    // The I/O ledger (core/IoLedger.hpp): a window's counts per storage, keyed as _storage_key.
    m.def("_io_ledger_start", []() { return pycauset::core::io_ledger::start(); });
    m.def("_io_ledger_stop", [](int slot) {
        py::list out;
        for (const auto& e : pycauset::core::io_ledger::stop(slot)) {
            py::dict d;
            d["key"] = reinterpret_cast<uintptr_t>(e.storage);
            d["read"] = e.read;
            d["put"] = e.put;
            d["written"] = e.written;
            d["created"] = e.created;
            d["size"] = e.size;
            d["mapped_read"] = e.mapped_read;
            d["mapped_written"] = e.mapped_written;
            d["route"] = e.route;
            out.append(d);
        }
        return out;
    }, py::arg("slot") = pycauset::core::io_ledger::kNewest);
    m.def("_io_ledger_checking", []() { return pycauset::core::io_ledger::checking(); });
    m.def("_io_ledger_set_checking", [](bool on) { pycauset::core::io_ledger::set_checking(on); }, py::arg("on"));
    m.def("_io_ledger_seen", []() { return pycauset::core::io_ledger::take_seen(); });
    m.def("_io_ledger_breaches", []() { return pycauset::core::io_ledger::take_breaches(); });
    // Planted I/O violations (tests/engine/test_io_gate.py): each must be caught, by the call
    // boundary's check (core/IoLedger.hpp) and by the atlas's I/O column (tests/atlas/io_column.py).
    // kind: "double_read" (a plain dense file walked twice through the stored-rows source),
    // "mapped_read" (its bytes summed through the mapping, past the source), "double_write" (a new
    // dense result put through the shared writer twice), "raw_write" (a new dense result written
    // and handed back with none of its rows put through the writer). Returns the result (the writes) or the sum.
    // A walk of a plain dense file of 8-byte values (read as float64): its stored rows by pieces [starts[p], starts[p + 1]), each
    // with its window of columns [j0[p], j1[p]) (io::Pieces::cols), on its read route; returns
    // each piece's sum of its window's values (tests of the windowed reads: values and bytes read).
    m.def("_debug_window_walk", [](const pycauset::MatrixBase& a, const std::vector<uint64_t>& starts,
                                   const std::vector<uint64_t>& j0, const std::vector<uint64_t>& j1, bool backward) {
        auto L = pycauset::io::dense_file_rows(a);
        if (!L || L->stride != a.cols() * sizeof(double) || starts.size() != j0.size() + 1 || j0.size() != j1.size())
            throw py::value_error("_debug_window_walk: a plain dense file of 8-byte values (read as float64), one window per piece");
        L->elem = sizeof(double), L->cols = a.cols();
        pycauset::io::Pieces pieces{starts};
        pieces.backward = backward;
        for (size_t p = 0; p < j0.size(); ++p) pieces.cols.push_back({j0[p], j1[p]});
        const auto route = pycauset::io::explicit_route(&a, L->base);
        std::vector<double> sums(j0.size(), 0.0);
        pycauset::io::StoredRows(*L, std::move(pieces), pycauset::io::Passes::once, {}, route ? &*route : nullptr)
            .for_each([&](const pycauset::io::RowPiece& q) {
                const double* x = reinterpret_cast<const double*>(q.data);
                for (uint64_t r = q.r0; r < q.r1; ++r)
                    for (uint64_t j = j0[q.index]; j < j1[q.index]; ++j) sums[q.index] += x[(r - q.r0) * a.cols() + j];
            });
        return sums;
    }, py::arg("a"), py::arg("starts"), py::arg("j0"), py::arg("j1"), py::arg("backward") = false,
          "Internal (tests): each piece's sum of its window's values, the file walked by windowed pieces.");
    m.def("_debug_io_plant", [](const std::string& kind, const pycauset::MatrixBase& a) -> py::object {
        // Judged at its own call boundary, as a public call is; not one (core/Operators.inc lists those).
        struct Boundary {
            Boundary() { pycauset::core::io_ledger::call_begin("planted I/O violation"); }
            ~Boundary() { pycauset::core::io_ledger::call_end(); }
        } boundary;
        const uint64_t rows = a.rows(), cols = a.cols();
        if (kind == "double_read" || kind == "mapped_read") {
            const auto L = pycauset::io::dense_file_rows(a);
            if (!L) throw py::value_error("_debug_io_plant: a plain dense float64 file");
            double sum = 0;
            if (kind == "mapped_read") {
                const double* x = reinterpret_cast<const double*>(L->base);
                for (uint64_t k = 0; k < L->bytes / sizeof(double); k += 512 / sizeof(double)) sum += x[k];
                return py::float_(sum);
            }
            const auto route = pycauset::io::explicit_route(&a, L->base);
            for (int pass = 0; pass < 2; ++pass)
                pycauset::io::StoredRows(*L, pycauset::io::pieces_by_bytes(*L, 0, rows, 1, std::max<uint64_t>(L->bytes / 16, 4096)),
                                         pycauset::io::Passes::once, {}, route ? &*route : nullptr)
                    .for_each([&](const pycauset::io::RowPiece& q) {
                        const double* x = reinterpret_cast<const double*>(q.data);
                        for (uint64_t k = 0; k < (q.r1 - q.r0) * cols; ++k) sum += x[k];
                    });
            return py::float_(sum);
        }
        if (kind == "late") {  // (a working buffer no plan was asked for)
            const pycauset::core::PoolScratch<char> buffer(size_t{4} << 20);
            return py::none();
        }
        // A plan's storages (core::Plan::make): one its cost did not declare, one asked for twice, and one placed
        // under the plan of a family's entry without it (below).
        auto [plan, out] = pycauset::new_matrix({rows, cols, pycauset::DataType::FLOAT64}, pycauset::core::How::Placed);
        if (kind == "not_declared") plan.make({1});
        if (kind == "made_twice") plan.make({0});
        // (Storage cannot be made without its plan: key::New. Its placement is asked as a copy or a file of its own asks it.)
        if (kind == "undeclared") pycauset::core::Plan::place(rows * cols * sizeof(double));
        if (kind == "undeclared") return py::cast(std::shared_ptr<pycauset::MatrixBase>(std::move(out)));
        // raw_write: a result made and handed back with none of its rows put through the shared
        // writer (what a write past it looks like to the ledger; a writable mapping does not compile here).
        if (kind == "raw_write") {
        } else if (kind == "double_write") {
            for (int pass = 0; pass < 2; ++pass) {
                pycauset::io::Stored w(*out, false);
                auto r = w.rows<double>();
                for (uint64_t i = 0; i < rows; ++i) {
                    double* o = r.span(i, cols);
                    std::fill(o, o + cols, 1.0);
                    r.put_span(o, i, cols);
                }
                w.finish();
            }
        } else {
            throw py::value_error("_debug_io_plant: double_read, mapped_read, double_write, raw_write, "
                                  "late, not_declared, made_twice or undeclared");
        }
        return py::cast(std::shared_ptr<pycauset::MatrixBase>(std::move(out)));
    }, py::arg("kind"), py::arg("a"));
    m.def("_storage_key", [](const py::handle& h) -> py::object {
        const PersistentObject* o = nullptr;
        if (py::isinstance<pycauset::MatrixBase>(h)) o = h.cast<const pycauset::MatrixBase*>();
        else if (py::isinstance<pycauset::VectorBase>(h)) o = h.cast<const pycauset::VectorBase*>();
        else return py::none();
        const ::MemoryMapper* mp = o->require_mapper();
        if (mp->is_pending()) return py::none();  // (never computed to be named)
        return py::make_tuple(reinterpret_cast<uintptr_t>(mp->get_data(PYCAUSET_READ)), static_cast<uint64_t>(mp->get_data_size()));
    }, py::arg("obj"));
    m.def("_debug_read_gate_stop", []() {
        const auto c = pycauset::core::read_gate::stop();
        py::dict d;
        d["stored_pages"] = c.stored_pages;
        d["faults"] = c.faults;
        d["distinct"] = c.distinct;
        d["jumps"] = c.jumps;
        d["capped"] = c.capped;
        d["declared"] = c.declared;
        d["per_region"] = c.per_region;
        return d;
    });
}
