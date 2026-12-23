// Bindings for saving and loading: the derived-value cache's export and import (the values a
// file keeps beside its payload), storage versions, the payload's checksum and its positioned
// write into the container (persistence.py is the caller).
#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <unistd.h>
#endif
#include "bindings_common.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/order/Edges.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <chrono>
#include <cstring>
#include <future>
#include <string>
#include <tuple>

namespace {
// A 64-bit checksum of an object's storage bytes (four multiply-rotate lanes, ~GB/s), fed in
// order by update(): saved beside the payload (computed in save's copy), checked before a load
// trusts derived values, so a payload edited outside PyCauset (np.memmap r+) no longer serves
// the old determinant. Every update but the last must be a multiple of 32 bytes.
class PayloadHash {
public:
    void update(const unsigned char* p, uint64_t len) {
        uint64_t i = 0;
        for (; i + 32 <= len; i += 32) {
            uint64_t w[4];
            std::memcpy(w, p + i, 32);
            for (int l = 0; l < 4; ++l) v_[l] = mix(v_[l], w[l]);
        }
        n_ += len;
        tail_len_ = len - i;
        std::memcpy(tail_, p + i, tail_len_);
    }
    uint64_t finish() const {
        uint64_t h = rotl(v_[0], 1) + rotl(v_[1], 7) + rotl(v_[2], 12) + rotl(v_[3], 18) + n_;
        uint64_t i = 0;
        for (; i + 8 <= tail_len_; i += 8) {
            uint64_t w;
            std::memcpy(&w, tail_ + i, 8);
            h = rotl(h ^ mix(0, w), 27) * P1 + P4;
        }
        for (; i < tail_len_; ++i) h = rotl(h ^ (tail_[i] * P5), 11) * P1;
        h ^= h >> 33;
        h *= P2;
        h ^= h >> 29;
        h *= P3;
        h ^= h >> 32;
        return h;
    }

private:
    static constexpr uint64_t P1 = 11400714785074694791ULL, P2 = 14029467366897019727ULL,
                              P3 = 1609587929392839161ULL, P4 = 9650029242287828579ULL, P5 = 2870177450012600261ULL;
    static uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    static uint64_t mix(uint64_t acc, uint64_t in) { return rotl(acc + in * P2, 31) * P1; }
    uint64_t v_[4] = {P1 + P2, P2, 0, 0 - P1};
    uint64_t n_ = 0;
    unsigned char tail_[32] = {};  // the last update's bytes past its 32-byte blocks
    uint64_t tail_len_ = 0;
};

// A payload walked whole as plain bytes through the stored-rows source, in stream pieces (each but
// the last a multiple of PayloadHash's 32-byte block).
static_assert(pycauset::io::kStreamPieceBytes % 32 == 0);
pycauset::io::StoredRows payload_bytes(const pycauset::core::ReadRoute& route) {
    const pycauset::access::Layout L = pycauset::io::pitched_rows(route.data, route.size, 1, route.file_backed);
    return {L, pycauset::io::pieces_by_bytes(L, 0, route.size, 1, pycauset::io::kStreamPieceBytes), pycauset::io::Passes::once};
}

// The checksum of a storage's bytes (load's check; a saved derived value's check, run by the
// first lookup). Watched: one pass over a file can take minutes.
uint64_t storage_hash(const MemoryMapper& mapper) {
    const uint64_t n = mapper.get_data_size();
    const pycauset::core::ReadRoute route = pycauset::core::choose_read_route(mapper);
    pycauset::core::OperationPhase phase("checking the checksum");
    const auto started = std::chrono::steady_clock::now();
    bool reported = false;
    PayloadHash hash;
    const pycauset::io::StoredRows bytes = payload_bytes(route);
    pycauset::io::StoredRows::Cursor reader(bytes, route);
    for (size_t p = 0; p < bytes.pieces(); ++p) {
        const pycauset::io::RowPiece q = reader.get(p);
        pycauset::core::long_run_tick(std::chrono::steady_clock::now(), q.r0, n, started, reported);
        if (p + 1 < bytes.pieces()) reader.prefetch(p + 1);
        hash.update(reinterpret_cast<const unsigned char*>(q.data), q.r1 - q.r0);
    }
    if (reported) pycauset::core::long_run_finish(started);
    return hash.finish();
}

// A 128-bit integer as decimal text and back (the container's integers are 64-bit).
std::string int128_digits(pycauset::int128 v) {
    const bool neg = v < 0;
    pycauset::uint128 u = neg ? static_cast<pycauset::uint128>(-(v + 1)) + 1 : static_cast<pycauset::uint128>(v);
    std::string digits;
    do { digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(u % 10))); u /= 10; } while (u);
    if (neg) digits.insert(digits.begin(), '-');
    return digits;
}
pycauset::int128 int128_parse(const std::string& digits) {
    pycauset::uint128 v = 0;
    const bool neg = !digits.empty() && digits[0] == '-';
    for (size_t k = neg ? 1 : 0; k < digits.size(); ++k) v = v * 10 + static_cast<unsigned>(digits[k] - '0');
    return neg ? -static_cast<pycauset::int128>(v - 1) - 1 : static_cast<pycauset::int128>(v);
}
}  // namespace

void bind_persistence(py::module_& m) {
    // Derived-value cache (math/DerivedCache.hpp): counters and an off switch for tests and
    // for timing cold computations; the storage version of an object (moves on every write).
    m.def("_derived_cache_stats", []() {
        return py::make_tuple(pycauset::derived_cache::hits().load(), pycauset::derived_cache::stores().load());
    });
    m.def("_set_derived_cache", [](bool on) { pycauset::derived_cache::enabled().store(on); }, py::arg("on"));
    // With the cache off, still remember each object's value range (the integer dtype rule's
    // input): an operation timed as it runs by default from its second call on an operand.
    m.def("_keep_value_ranges", [](bool on) { pycauset::derived_cache::ranges_kept().store(on); }, py::arg("on"));
    // Saving derived values with a file (DERIVED_CACHE.md D.3): the scalar entries of the
    // object's storage as [key, kind, values...] (vector entries stay in memory), and back.
    m.def("_derived_cache_export", [](const pycauset::MatrixBase& mat) {
        py::list out;
        if (!mat.shared_mapper()) return out;
        using pycauset::ReductionValue;
        for (const auto& [key, value] : mat.require_mapper()->cache_snapshot()) {
            if (const auto* c = std::any_cast<std::complex<double>>(&value)) {
                out.append(py::make_tuple(key, "complex", c->real(), c->imag()));
            } else if (const auto* sl = std::any_cast<std::pair<std::complex<double>, double>>(&value)) {
                out.append(py::make_tuple(key, "slogdet", sl->first.real(), sl->first.imag(), sl->second));
            } else if (const auto* d = std::any_cast<double>(&value)) {
                out.append(py::make_tuple(key, "real", *d));
            } else if (const auto* i = std::any_cast<int64_t>(&value)) {
                out.append(py::make_tuple(key, "int", *i));
            } else if (const auto* r = std::any_cast<ReductionValue>(&value)) {
                out.append(py::make_tuple(key, "reduction", static_cast<int>(r->kind), int128_digits(r->i), r->r, r->c.real(), r->c.imag()));
            } else if (const auto* x = std::any_cast<pycauset::Extremes>(&value)) {
                const ReductionValue& a = x->lo;
                const ReductionValue& b = x->hi;
                out.append(py::make_tuple(key, "extremes", static_cast<int>(a.kind), int128_digits(a.i), a.r, a.c.real(),
                                          a.c.imag(), int128_digits(b.i), b.r, b.c.real(), b.c.imag()));
            }
        }
        return out;
    }, py::arg("mat"));
    m.def("_derived_cache_import", [](const pycauset::MatrixBase& mat, const py::list& entries,
                                      const MemoryMapper::CacheChecks& checks) {
        const auto& mapper = mat.shared_mapper();
        if (!mapper) return;
        const uint64_t version = mapper->version();
        for (const auto& item : entries) {
            const py::sequence e = py::reinterpret_borrow<py::sequence>(item);
            const std::string key = e[0].cast<std::string>();
            const std::string kind = e[1].cast<std::string>();
            std::any value;
            if (kind == "complex") value = std::complex<double>(e[2].cast<double>(), e[3].cast<double>());
            else if (kind == "slogdet")
                value = std::pair<std::complex<double>, double>({e[2].cast<double>(), e[3].cast<double>()}, e[4].cast<double>());
            else if (kind == "real") value = e[2].cast<double>();
            else if (kind == "int") value = e[2].cast<int64_t>();
            else if (kind == "reduction") {
                pycauset::ReductionValue r;
                r.kind = static_cast<pycauset::ReductionValue::Kind>(e[2].cast<int>());
                r.i = int128_parse(e[3].cast<std::string>());
                r.r = e[4].cast<double>();
                r.c = {e[5].cast<double>(), e[6].cast<double>()};
                value = r;
            } else if (kind == "extremes") {
                pycauset::Extremes x;
                x.lo.kind = x.hi.kind = static_cast<pycauset::ReductionValue::Kind>(e[2].cast<int>());
                x.lo.i = int128_parse(e[3].cast<std::string>());
                x.lo.r = e[4].cast<double>();
                x.lo.c = {e[5].cast<double>(), e[6].cast<double>()};
                x.hi.i = int128_parse(e[7].cast<std::string>());
                x.hi.r = e[8].cast<double>();
                x.hi.c = {e[9].cast<double>(), e[10].cast<double>()};
                value = x;
            } else {
                throw py::value_error("derived-value entry of unknown kind: " + kind);
            }
            mapper->cache_put(key, version, std::move(value), checks);
        }
    }, py::arg("mat"), py::arg("entries"), py::arg("checks"));
    // Saving the object-valued entries (eigenvalue vectors, the inverse, eigenvector
    // matrices, factorizations) as payload sections of the container: [(key, signature,
    // [objects])], the signature naming the held form ("M", "V", "VM", "MM", "VMM", "MVM";
    // M a matrix, V a vector), each object a copy-on-write clone. And back.
    m.def("_derived_cache_export_objects", [](const pycauset::MatrixBase& mat) {
        using MP = std::shared_ptr<const pycauset::MatrixBase>;
        using VP = std::shared_ptr<const pycauset::VectorBase>;
        auto mc = [](const MP& p) {
            return py::cast(std::shared_ptr<pycauset::MatrixBase>(static_cast<pycauset::MatrixBase*>(p->clone().release())));
        };
        auto vc = [](const VP& p) {
            return py::cast(std::shared_ptr<pycauset::VectorBase>(static_cast<pycauset::VectorBase*>(p->clone().release())));
        };
        py::list out;
        if (!mat.shared_mapper()) return out;
        for (const auto& [key, value] : mat.require_mapper()->cache_snapshot()) {
            py::list objs;
            std::string sig;
            if (const auto* a = std::any_cast<MP>(&value)) {
                sig = "M"; objs.append(mc(*a));
            } else if (const auto* b = std::any_cast<VP>(&value)) {
                sig = "V"; objs.append(vc(*b));
            } else if (const auto* c = std::any_cast<std::pair<VP, MP>>(&value)) {
                sig = "VM"; objs.append(vc(c->first)); objs.append(mc(c->second));
            } else if (const auto* d = std::any_cast<std::tuple<MP, MP>>(&value)) {
                sig = "MM"; objs.append(mc(std::get<0>(*d))); objs.append(mc(std::get<1>(*d)));
            } else if (const auto* e = std::any_cast<std::tuple<VP, MP, MP>>(&value)) {
                sig = "VMM";
                objs.append(vc(std::get<0>(*e))); objs.append(mc(std::get<1>(*e))); objs.append(mc(std::get<2>(*e)));
            } else if (const auto* f = std::any_cast<std::tuple<MP, VP, MP>>(&value)) {
                sig = "MVM";
                objs.append(mc(std::get<0>(*f))); objs.append(vc(std::get<1>(*f))); objs.append(mc(std::get<2>(*f)));
            } else if (const auto* g = std::any_cast<std::shared_ptr<const pycauset::order::Relation>>(&value)) {
                // A relation held as lists (the links, order::links): its lists, ptr (uint64,
                // rows + 1) and cols (uint32). A relation without lists is not saved.
                const pycauset::order::SparseRows* lists = *g ? (*g)->sparse() : nullptr;
                if (!lists) continue;
                sig = "E";
                auto ptr = std::make_shared<pycauset::DenseVector<uint64_t>>(lists->rows + 1);
                auto cols = std::make_shared<pycauset::DenseVector<uint32_t>>(std::max<uint64_t>(lists->edges(), 1));
                std::copy(lists->ptr, lists->ptr + lists->rows + 1, ptr->data());
                std::copy(lists->cols, lists->cols + lists->edges(), cols->data());
                if (lists->edges() == 0) cols->data()[0] = 0;  // no zero-length storage: one unused entry
                objs.append(py::cast(std::shared_ptr<pycauset::VectorBase>(ptr)));
                objs.append(py::cast(std::shared_ptr<pycauset::VectorBase>(cols)));
            } else {
                continue;  // a scalar entry: _derived_cache_export
            }
            out.append(py::make_tuple(key, sig, objs));
        }
        return out;
    }, py::arg("mat"));
    m.def("_derived_cache_import_objects", [](const pycauset::MatrixBase& mat, const std::string& key,
                                              const std::string& sig, const py::list& objs,
                                              const MemoryMapper::CacheChecks& checks) {
        using MP = std::shared_ptr<const pycauset::MatrixBase>;
        using VP = std::shared_ptr<const pycauset::VectorBase>;
        const auto& mapper = mat.shared_mapper();
        if (!mapper) return;
        if (objs.size() != (sig == "E" ? 2 : sig.size())) throw  // E: an edges relation, two lists
            py::value_error("derived-value objects do not match their signature " + sig);
        // Clones (copy-on-write): the entry shares no object with Python.
        auto M = [&](size_t k) {
            const auto o = objs[k].cast<std::shared_ptr<pycauset::MatrixBase>>();
            return MP(static_cast<pycauset::MatrixBase*>(o->clone().release()));
        };
        auto V = [&](size_t k) {
            const auto o = objs[k].cast<std::shared_ptr<pycauset::VectorBase>>();
            return VP(static_cast<pycauset::VectorBase*>(o->clone().release()));
        };
        std::any value;
        if (sig == "M") value = M(0);
        else if (sig == "V") value = V(0);
        else if (sig == "VM") value = std::pair<VP, MP>(V(0), M(1));
        else if (sig == "MM") value = std::tuple<MP, MP>(M(0), M(1));
        else if (sig == "VMM") value = std::tuple<VP, MP, MP>(V(0), M(1), M(2));
        else if (sig == "MVM") value = std::tuple<MP, VP, MP>(M(0), V(1), M(2));
        else if (sig == "E") {
            // A relation held as lists (the export's "E"): checked by the Edges constructor.
            const auto ptr = objs[0].cast<std::shared_ptr<pycauset::VectorBase>>();
            const auto cols = objs[1].cast<std::shared_ptr<pycauset::VectorBase>>();
            if (!ptr || !cols || ptr->get_data_type() != pycauset::DataType::UINT64 ||
                cols->get_data_type() != pycauset::DataType::UINT32 || ptr->size() == 0)
                throw py::value_error("derived-value lists of the wrong type");
            const uint64_t rows = ptr->size() - 1;
            const uint64_t* pd = static_cast<const uint64_t*>(ptr->require_mapper()->get_data());
            const uint32_t* cd = static_cast<const uint32_t*>(cols->require_mapper()->get_data());
            if (pd[rows] > cols->size()) throw py::value_error("derived-value lists of the wrong length");
            value = std::shared_ptr<const pycauset::order::Relation>(std::make_shared<pycauset::order::Edges>(
                rows, std::vector<uint64_t>(pd, pd + rows + 1), std::vector<uint32_t>(cd, cd + pd[rows])));
        }
        else throw py::value_error("derived-value objects of unknown signature: " + sig);
        mapper->cache_put(key, mapper->version(), std::move(value), checks);
    }, py::arg("mat"), py::arg("key"), py::arg("signature"), py::arg("objects"), py::arg("checks"));
    m.def("_storage_version", [](const pycauset::MatrixBase& mat) -> uint64_t {
        return mat.shared_mapper() ? mat.shared_mapper()->version() : 0;
    }, py::arg("obj"));
    m.def("_storage_version", [](const pycauset::VectorBase& vec) -> uint64_t {
        return vec.shared_mapper() ? vec.shared_mapper()->version() : 0;
    }, py::arg("obj"));

    // pc.save's payload: the storage's bytes written straight into the container at `offset`,
    // with no staging copy, and their checksum computed in the same pass (one read of the
    // storage: a file-backed payload past the memory was read twice, once for the copy and once
    // for the checksum; catalog 502, 533). `handle` is the staging file Python has open (a file
    // descriptor on POSIX, the OS handle on Windows): a positioned write into it, so the file is
    // opened once per save (an open costs ~2.5 ms on Windows). Returns (bytes written,
    // checksum). The GIL is released during the write.
    // The storage is read through the stored-rows source as plain bytes (StoredRows::Cursor:
    // read-ahead on the mapping, or explicit reads), the next piece in flight while this one is
    // hashed and written.
    auto write_payload = [](const std::shared_ptr<MemoryMapper>& mapper, int64_t handle, uint64_t offset) {
        if (!mapper) throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
        const uint64_t size = mapper->get_data_size();
        const pycauset::core::ReadRoute route = pycauset::core::choose_read_route(*mapper);
        pycauset::require_disk_room(handle, size, "save");  // before a byte: a save must not fill the disk
        bool ok = true;
        unsigned long err = 0;  // errno / GetLastError() of a failed write
        // One chunk's positioned write (on a worker: the next chunk is read and hashed meanwhile).
        auto write_chunk = [&](const char* data, uint64_t len, uint64_t pos) {
            for (uint64_t done = 0; done < len;) {
#ifdef _WIN32
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>(pos + done);
                ov.OffsetHigh = static_cast<DWORD>((pos + done) >> 32);
                DWORD wrote = 0;
                if (!WriteFile(reinterpret_cast<HANDLE>(static_cast<intptr_t>(handle)), data + done,
                               static_cast<DWORD>(len - done), &wrote, &ov) || wrote == 0) {
                    err = GetLastError();
                    ok = false;
                    return;
                }
#else
                const ssize_t wrote = ::pwrite(static_cast<int>(handle), data + done, len - done, static_cast<off_t>(pos + done));
                if (wrote < 0 && errno == EINTR) continue;
                if (wrote <= 0) {
                    err = wrote < 0 ? static_cast<unsigned long>(errno) : static_cast<unsigned long>(ENOSPC);
                    ok = false;
                    return;
                }
#endif
                done += static_cast<uint64_t>(wrote);
            }
        };
        PayloadHash hash;
        pycauset::core::OperationPhase phase("writing");
        without_gil(static_cast<double>(size) / 8.0, [&] {
            const auto started = std::chrono::steady_clock::now();
            bool reported = false;
            const pycauset::io::StoredRows bytes = payload_bytes(route);
            pycauset::io::StoredRows::Cursor reader(bytes, route);
            std::future<void> writing;  // the previous piece's write (joined before its buffer is reused)
            for (size_t p = 0; p < bytes.pieces(); ++p) {
                const pycauset::io::RowPiece q = reader.get(p);
                pycauset::core::long_run_tick(std::chrono::steady_clock::now(), q.r0, size, started, reported);  // Ctrl-C, progress
                hash.update(reinterpret_cast<const unsigned char*>(q.data), q.r1 - q.r0);  // its pages read in
                if (writing.valid()) writing.get();
                if (!ok) break;
                if (p + 1 < bytes.pieces()) reader.prefetch(p + 1);
                writing = std::async(std::launch::async, write_chunk, q.data, q.r1 - q.r0, offset + q.r0);  // from the cache
            }
            if (writing.valid()) writing.get();
            if (reported) pycauset::core::long_run_finish(started);
        });
        // NumPy's class for a failed write, with the system's reason (a full disk is an OSError);
        // save adds the path.
        if (!ok) {
#ifdef _WIN32
            PyErr_SetFromWindowsErr(static_cast<int>(err));
#else
            errno = static_cast<int>(err);
            PyErr_SetFromErrno(PyExc_OSError);
#endif
            throw py::error_already_set();
        }
        return py::make_tuple(size, hash.finish());
    };
    // The checksum of an object's storage on its own (load's check; a section of an identity).
    auto payload_checksum = [](const std::shared_ptr<MemoryMapper>& mapper) -> uint64_t {
        if (!mapper) throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
        // `mapper` (by value) keeps the storage alive.
        return without_gil(static_cast<double>(mapper->get_data_size()) / 8.0, [&] { return storage_hash(*mapper); });
    };
    // A saved derived value's check (E6e): the storage's bytes against the checksum saved with
    // them, run by the value's first lookup, not by load (one read of the payload, against the
    // recomputation the value spares). `stale`: the warning when they differ (none: dropped silently).
    // `owner`: the matrix whose cache holds the check. The check keeps the storage it reads alive
    // (a section converted into lists on import, a causal set's points: nothing else holds them),
    // except the owner's own storage, which would then hold itself (held weakly: it lives while
    // its cache does).
    py::class_<MemoryMapper::CacheCheck, std::shared_ptr<MemoryMapper::CacheCheck>>(m, "_CacheCheck");
    auto check_of = [](const std::shared_ptr<MemoryMapper>& mapper, const pycauset::MatrixBase& owner,
                       const std::string& saved_hex, std::string stale) {
        const uint64_t saved = std::stoull(saved_hex, nullptr, 16);
        auto c = std::make_shared<MemoryMapper::CacheCheck>();
        const bool own = mapper == owner.shared_mapper();
        const std::weak_ptr<MemoryMapper> weak = mapper;
        std::shared_ptr<MemoryMapper> strong = own ? nullptr : mapper;
        c->run = [weak, strong = std::move(strong), saved, stale = std::move(stale)] {
            const auto held = strong ? strong : weak.lock();
            bool ok = false;
            try {
                ok = held && storage_hash(*held) == saved;
            } catch (const std::exception&) {
                ok = false;  // (a read that failed: recomputed, which reports the read's error)
            }
            if (!ok && !stale.empty()) pycauset_bindings::notice(stale, "PyCausetStorageWarning", false);
            return ok;
        };
        return c;
    };
    m.def("_payload_check", [check_of](const pycauset::MatrixBase& obj, const pycauset::MatrixBase& owner,
                                       const std::string& saved, std::string stale) {
        return check_of(obj.shared_mapper(), owner, saved, std::move(stale));
    }, py::arg("obj"), py::arg("owner"), py::arg("saved"), py::arg("stale") = "");
    m.def("_payload_check", [check_of](const pycauset::VectorBase& obj, const pycauset::MatrixBase& owner,
                                       const std::string& saved, std::string stale) {
        return check_of(obj.shared_mapper(), owner, saved, std::move(stale));
    }, py::arg("obj"), py::arg("owner"), py::arg("saved"), py::arg("stale") = "");
    m.def("_payload_checksum", [payload_checksum](const pycauset::MatrixBase& mat) { return payload_checksum(mat.shared_mapper()); },
          py::arg("obj"));
    m.def("_payload_checksum", [payload_checksum](const pycauset::VectorBase& vec) { return payload_checksum(vec.shared_mapper()); },
          py::arg("obj"));

    // Bytes of storage an object maps (load checks it against the file's payload length).
    m.def("_storage_bytes", [](const pycauset::MatrixBase& mat) -> uint64_t {
        return mat.shared_mapper() ? mat.require_mapper()->get_data_size() : 0;
    }, py::arg("obj"));
    m.def("_storage_bytes", [](const pycauset::VectorBase& vec) -> uint64_t {
        return vec.shared_mapper() ? vec.require_mapper()->get_data_size() : 0;
    }, py::arg("obj"));
    m.def("_write_payload", [write_payload](const pycauset::MatrixBase& mat, int64_t handle, uint64_t offset) {
        return write_payload(mat.shared_mapper(), handle, offset);
    }, py::arg("obj"), py::arg("handle"), py::arg("offset"));
    m.def("_write_payload", [write_payload](const pycauset::VectorBase& vec, int64_t handle, uint64_t offset) {
        return write_payload(vec.shared_mapper(), handle, offset);
    }, py::arg("obj"), py::arg("handle"), py::arg("offset"));
    // A pending (lazy) result saved (530): computed straight into its payload section of the
    // staging file `path` at `offset` (the section is the call's destination, core/Destination.hpp),
    // then its checksum read back: (bytes, checksum). None when the storage is not pending, the
    // save's plan would place it in RAM, or its route did not take the section (another class): save
    // then writes it as it writes any storage (computed first, as a realize computes it).
    m.def("_save_pending", [payload_checksum](const pycauset::MatrixBase& mat, const std::string& path,
                                              uint64_t offset) -> py::object {
        const auto mp = mat.shared_mapper();
        if (!mp || !mp->is_pending() || mat.is_subview()) return py::none();
        const bool t = mat.is_transposed();
        const uint64_t rows = t ? mat.cols() : mat.rows(), cols = t ? mat.rows() : mat.cols();  // the storage's shape
        const pycauset::MatrixOptions opts{pycauset::cls::stored_diagonal(mat)};
        std::unique_ptr<pycauset::MatrixBase> section;
        {
            const pycauset::SectionStorage writing;
            section = pycauset::open_matrix(mat.get_structure(), mat.get_data_type(), rows, cols, path, offset, 0, 1.0,
                                            false, opts);
        }
        // The save's plan (its operands' records, the result's place: pycauset::entry_plan): a result
        // it places in RAM is computed there and written once (the faster way: a file mapping's
        // first writes fault page by page); one it sends to a file goes here, under that plan.
        const pycauset::MatrixBase* const in[] = {&mat};
        const uint64_t payload = section->shared_mapper()->get_data_size();
        const pycauset::core::Plan plan = pycauset::entry_plan("save", in, payload, /*result_file=*/false);
        if (pycauset::core::Plan::place(payload)) return py::none();
        std::shared_ptr<MemoryMapper> produced;
        {
            pycauset::core::Destination into(*section);
            produced = mp->produce();
        }
        const bool taken = produced && produced == section->shared_mapper();
        section.reset();
        if (!taken) {
            if (produced) mp->fulfil(std::move(produced));
            return py::none();
        }
        const uint64_t checksum = payload_checksum(produced);
        const uint64_t bytes = produced->get_data_size();
        produced.reset();  // unmapped before the file is renamed
        return py::make_tuple(bytes, checksum);
    }, py::arg("obj"), py::arg("path"), py::arg("offset"));
    // The pending storage of a result `_save_pending` computed into its file takes that file's
    // payload, mapped copy-on-write as a load maps it (the values are the same).
    m.def("_take_saved", [](const pycauset::MatrixBase& mat, const std::string& path, uint64_t offset) {
        const auto mp = mat.shared_mapper();
        if (!mp || !mp->is_pending()) return;
        const bool t = mat.is_transposed();
        const uint64_t rows = t ? mat.cols() : mat.rows(), cols = t ? mat.rows() : mat.cols();
        auto opened = pycauset::open_matrix(mat.get_structure(), mat.get_data_type(), rows, cols, path, offset, 0, 1.0,
                                            false, pycauset::MatrixOptions{pycauset::cls::stored_diagonal(mat)});
        auto storage = opened->shared_mapper();
        opened.reset();
        mp->fulfil(std::move(storage));
    }, py::arg("obj"), py::arg("path"), py::arg("offset"));
    // `mat`'s values (any class and view, its dtype) written out dense, in its orientation, straight
    // into the section of `path` at `offset` (a .npy's payload, save_npy): the write-out's result
    // is the section (a Destination), so each value is written once, at the disk's speed. A
    // write-out of one dense panel of rows at a time made each panel a new storage first, a file
    // of its own past the memory: the result written twice (catalog 600). False when the plan
    // places the values in RAM (the export's panels are the faster way there).
    m.def("_write_dense_section", [](const pycauset::MatrixBase& mat, const std::string& path, uint64_t offset) {
        const pycauset::DataType dt = mat.get_data_type();
        if (dt == pycauset::DataType::BIT) throw std::invalid_argument("_write_dense_section: bool is not stored as NumPy's");
        std::unique_ptr<pycauset::MatrixBase> section;
        {
            const pycauset::SectionStorage writing;
            section = pycauset::open_matrix(pycauset::Structure::DENSE, dt, mat.rows(), mat.cols(), path, offset, 0,
                                            1.0, false, pycauset::MatrixOptions{});
        }
        const uint64_t bytes = section->shared_mapper()->get_data_size();
        const pycauset::MatrixBase* const in[] = {&mat};
        const pycauset::core::Plan plan = pycauset::entry_plan("save_npy", in, bytes, /*result_file=*/false);  // (as _save_pending's)
        if (pycauset::core::Plan::place(bytes)) return false;
        py::gil_scoped_release nogil;
        std::unique_ptr<pycauset::MatrixBase> out;
        {
            pycauset::core::Destination into(*section);
            out = pycauset::convert(mat, dt, pycauset::Keep::Dense);
        }
        if (out->shared_mapper() != section->shared_mapper()) {  // another storage: copied in once
            if (out->shared_mapper()->get_data_size() != bytes || !pycauset::is_plain(*out))
                throw std::logic_error("_write_dense_section: the write-out is not a plain dense storage");
            std::memcpy(section->require_mapper()->get_data(), out->require_mapper()->get_data(), bytes);
        }
        return true;
    }, py::arg("obj"), py::arg("path"), py::arg("offset"));
    // The disk reserve's check for a write PyCauset does not make itself (save_npy, save_npz).
    m.def("_require_disk_room", [](int64_t handle, uint64_t bytes, const std::string& what) {
        pycauset::require_disk_room(handle, bytes, what);
    }, py::arg("handle"), py::arg("bytes"), py::arg("what"));
}
