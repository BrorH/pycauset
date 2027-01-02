// Bindings for saving and loading: the derived-value cache's export and import (the values a
// file keeps beside its payload), storage versions, the payload's checksum and its write into
// the container through the shared writer (persistence.py is the caller).
#include "bindings_common.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/order/Edges.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <cstring>
#include <future>
#include <optional>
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
pycauset::io::StoredRows payload_rows(const pycauset::access::Layout& bytes) {
    return pycauset::io::StoredRows(bytes, pycauset::io::pieces_by_bytes(bytes, 0, bytes.bytes, 1, pycauset::io::kStreamPieceBytes));
}

// The plan of a call that writes `bytes` into a file the engine has no storage for (a save's, an export's: MEMORY_PLAN.md
// §10.3.5), reading `storages` once and holding `work` (wanted).
pycauset::core::Plan file_plan(std::span<const pycauset::core::Operand> storages, uint64_t bytes, uint64_t work) {
    pycauset::EntryCost cost({}, work, pycauset::Work::wanted);
    cost.storages = storages;
    cost.result_file = false;
    cost.over(bytes, /*in_ram=*/false);
    return pycauset::entry_plan(cost);
}

// The checksum of a storage's bytes (load's check; a saved derived value's check, run by the
// first lookup). Watched: one pass over a file can take minutes.
uint64_t storage_hash(const MemoryMapper& mapper) {
    const uint64_t n = mapper.get_data_size();
    const pycauset::access::Layout L = pycauset::io::bytes_of(mapper);
    const pycauset::io::Path path = pycauset::io::path_of(&mapper, L, pycauset::io::Style::Stream);
    pycauset::core::OperationPhase phase("checking the checksum");
    pycauset::core::LoopProgress progress(n);
    PayloadHash hash;
    const pycauset::io::StoredRows bytes = payload_rows(L);
    pycauset::io::StoredRows::Cursor reader(bytes, path);
    for (size_t p = 0; p < bytes.pieces(); ++p) {
        const pycauset::io::RowPiece q = reader.get(p);
        progress.check_interrupt(q.r0);
        if (p + 1 < bytes.pieces()) reader.prefetch(p + 1);
        hash.update(reinterpret_cast<const unsigned char*>(q.data), q.r1 - q.r0);
    }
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
                using pycauset::core::Shape;
                pycauset::EntryCost cost({});
                const auto at = cost.returned("row pointers", Shape::vector<uint64_t>(lists->rows + 1), pycauset::core::How::Once);
                const auto of = cost.returned("columns", Shape::vector<uint32_t>(std::max<uint64_t>(lists->edges(), 1)),
                                              pycauset::core::How::Placed);
                pycauset::core::Plan plan = pycauset::entry_plan(cost);
                const std::shared_ptr<pycauset::VectorBase> ptr = plan.make_vector(at), cols = plan.make_vector(of);
                pycauset::core::copy_into(*ptr->require_mapper(), lists->ptr, (lists->rows + 1) * sizeof(uint64_t));
                // (No edges: one unused entry, a new storage's 0.)
                pycauset::core::copy_into(*cols->require_mapper(), lists->cols, lists->edges() * sizeof(uint32_t));
                objs.append(py::cast(ptr));
                objs.append(py::cast(cols));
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
            const auto pd = pycauset::vector_values<uint64_t>(*ptr);
            const auto cd = pycauset::vector_values<uint32_t>(*cols);
            if (pd[rows] > cd.size()) throw py::value_error("derived-value lists of the wrong length");
            value = std::shared_ptr<const pycauset::order::Relation>(std::make_shared<pycauset::order::Edges>(
                rows, std::vector<uint64_t>(pd.begin(), pd.end()), std::vector<uint32_t>(cd.begin(), cd.begin() + pd[rows])));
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

    // pc.save's payload: the storage's bytes written into its section of the staging file `path` at
    // `offset` through the shared writer (io::Stored on the section, opened as plain bytes; core/Stored.hpp),
    // their checksum computed in the same pass (one read of the storage: a file-backed payload
    // past the memory was read twice, once for the copy and once for the checksum; catalog 502,
    // 533). The writer picks the route: a payload that fits goes into the section's mapping, one
    // past the memory as explicit write-through stripes (Windows: unbuffered), never as dirty pages.
    // The section's open checks the disk reserve and reserves the bytes before the first is
    // written. Returns (bytes written, checksum). The GIL is released during the write.
    // The storage is read through the stored-rows source as plain bytes (StoredRows::Cursor:
    // read-ahead on the mapping, or explicit reads), the next piece in flight while this one is
    // hashed and copied.
    auto write_payload = [](const std::shared_ptr<MemoryMapper>& mapper, const std::string& path, uint64_t offset) {
        if (!mapper) throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
        const uint64_t size = mapper->get_data_size();
        if (size == 0) return py::make_tuple(size, PayloadHash().finish());
        // (Planned outside without_gil: a preview goes no further, or a file never written would replace the user's.)
        const pycauset::core::Operand read{mapper.get(), size};
        const pycauset::core::Plan plan = file_plan({&read, 1}, size, pycauset::core::copy_held(size));
        const uint64_t checksum = without_gil(sized(static_cast<double>(size) / 8.0), [](auto& mapper, auto& path, uint64_t offset, uint64_t size) {
            PayloadHash hash;
            const pycauset::access::Layout L = pycauset::io::bytes_of(*mapper);
            const pycauset::io::Path from = pycauset::io::path_of(mapper.get(), L, pycauset::io::Style::Stream);
            std::unique_ptr<pycauset::DenseVector<uint8_t>> section;  // (unmapped before the file is synced and renamed)
            {
                const pycauset::SectionStorage writing;
                section = std::make_unique<pycauset::DenseVector<uint8_t>>(size, path, offset, 0, 1.0);
            }
            pycauset::core::OperationPhase phase("writing");
            pycauset::core::LoopProgress progress(size);
            const pycauset::io::StoredRows bytes = payload_rows(L);
            pycauset::io::StoredRows::Cursor reader(bytes, from);
            pycauset::io::Stored out(*section, /*whole=*/true);
            for (size_t p = 0; p < bytes.pieces(); ++p) {
                const pycauset::io::RowPiece q = reader.get(p);
                progress.check_interrupt(q.r0);  // Ctrl-C, progress
                if (p + 1 < bytes.pieces()) reader.prefetch(p + 1);
                const pycauset::io::Span s = out.write({q.r0, q.r1});
                // The copy on a worker while this thread hashes the same bytes (each a pass over
                // the piece at memory speed: one after the other, they were a fifth of a save past
                // the memory).
                auto copying = std::async(std::launch::async, [&] { std::memcpy(s.p, q.data, static_cast<size_t>(s.bytes)); });
                hash.update(reinterpret_cast<const unsigned char*>(q.data), q.r1 - q.r0);
                copying.get();
                out.done(s);
            }
            out.finish();
            return hash.finish();
        }, mapper, path, offset, size);
        return py::make_tuple(size, checksum);
    };
    // The checksum of an object's storage on its own (load's check; a section of an identity).
    auto payload_checksum = [](const std::shared_ptr<MemoryMapper>& mapper) -> uint64_t {
        if (!mapper) throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
        // `mapper` (by value) keeps the storage alive.
        return without_gil(sized(static_cast<double>(mapper->get_data_size()) / 8.0), [](auto& mapper) { return storage_hash(*mapper); }, mapper);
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
    // The plan of an export that runs over several of the engine's calls (save_npy's panels), held from `with` to its
    // end: each panel's own plan is then a step of it, and claims the panel's memory itself (claimed here, it was held
    // twice, and with little memory free a panel's bits went to a file). `bytes`: the file it writes.
    struct FilePlan {
        std::shared_ptr<MemoryMapper> mapper;  // (kept: its file is read under the plan)
        uint64_t bytes;
        std::unique_ptr<pycauset::core::Plan::Around> plan;
    };
    // (A panel computed when it is first read is computed here in a preview too: what it holds counts.)
    const auto panel_held = [](pycauset::core::Plan::Around& plan, const PersistentObject& panel, uint64_t bytes) {
        if (const auto mapper = panel.shared_mapper(); mapper && pycauset::core::Plan::previews()) mapper->ensure();
        return plan.holds(bytes);
    };
    py::class_<FilePlan>(m, "_FilePlan")
        .def("__enter__", [](FilePlan& p) -> FilePlan& {
            // (A lazy operand is computed here, first: a step of its own.)
            const pycauset::core::Operand read{p.mapper.get(), p.mapper ? p.mapper->get_data_size() : 0};
            p.plan = std::make_unique<pycauset::core::Plan::Around>([&] { return file_plan({&read, read.bytes ? size_t{1} : 0}, p.bytes, 0); });
            return p;
        }, py::return_value_policy::reference)
        .def("holds", [panel_held](FilePlan& p, const pycauset::MatrixBase& panel, uint64_t bytes) { return panel_held(*p.plan, panel, bytes); },
             py::arg("panel"), py::arg("bytes"))
        .def("holds", [panel_held](FilePlan& p, const pycauset::VectorBase& panel, uint64_t bytes) { return panel_held(*p.plan, panel, bytes); },
             py::arg("panel"), py::arg("bytes"))
        .def("__exit__", [](FilePlan& p, const py::args&) { p.plan.reset(); });
    m.def("_file_plan", [](const pycauset::MatrixBase& a, uint64_t bytes) {
        return FilePlan{a.shared_mapper(), bytes, nullptr};
    }, py::arg("obj"), py::arg("bytes"));
    m.def("_file_plan", [](const pycauset::VectorBase& a, uint64_t bytes) {
        return FilePlan{a.shared_mapper(), bytes, nullptr};
    }, py::arg("obj"), py::arg("bytes"));
    m.def("_write_payload", [write_payload](const pycauset::MatrixBase& mat, const std::string& path, uint64_t offset) {
        return write_payload(mat.shared_mapper(), path, offset);
    }, py::arg("obj"), py::arg("path"), py::arg("offset"));
    m.def("_write_payload", [write_payload](const pycauset::VectorBase& vec, const std::string& path, uint64_t offset) {
        return write_payload(vec.shared_mapper(), path, offset);
    }, py::arg("obj"), py::arg("path"), py::arg("offset"));
    // A pending (lazy) result saved (530): computed straight into its payload section of the
    // staging file `path` at `offset` (the section is the call's destination, core/Destination.hpp),
    // then its checksum read back: (bytes, checksum). None when the storage is not pending, the
    // save's plan would place it in RAM, or its route did not take the section (another class): save
    // then writes it as it writes any storage (computed first, as a realize computes it).
    // The storage (structure, stored shape, diagonal) of a plan of what a save writes: made in RAM and written once (the
    // faster way: a file mapping's first writes fault page by page), or past the memory straight into the section of
    // `path` at `offset`, which is opened (null: in RAM).
    struct SavePlan {
        pycauset::core::Plan plan;
        std::unique_ptr<pycauset::MatrixBase> section;
    };
    const auto save_plan = [](const pycauset::MatrixBase& mat, const pycauset::core::Shape& shape, const std::string& path, uint64_t offset) {
        const pycauset::MatrixBase* const in[] = {&mat};
        pycauset::EntryCost cost(in);
        cost.result_file = false;
        const pycauset::core::StoreId id = cost.returned("result", shape, pycauset::core::How::Placed);
        using pycauset::core::Plan;
        if (Plan::previews()) {  // (the save goes on past this step only where the result is in RAM: it writes no file)
            const auto made = Plan::outcome([&] { Plan plan = pycauset::entry_plan(cost); return plan.make(id); });
            if (!made->shared_mapper()->is_heap()) throw Plan::Previewed{};
            return SavePlan{};
        }
        SavePlan s{pycauset::entry_plan(cost), nullptr};
        if (s.plan.in_ram(id)) return s;
        const pycauset::SectionStorage writing;
        s.section = pycauset::open_matrix(shape.structure, shape.dtype, shape.rows, shape.cols, path, offset, 0, 1.0, false,
                                          pycauset::MatrixOptions{shape.has_diagonal});
        return s;
    };
    m.def("_save_pending", [payload_checksum, save_plan](const pycauset::MatrixBase& mat, const std::string& path,
                                              uint64_t offset) -> py::object {
        const auto mp = mat.shared_mapper();
        if (!mp || !mp->is_pending() || mat.is_subview()) return py::none();
        const bool t = mat.is_transposed();
        const uint64_t rows = t ? mat.cols() : mat.rows(), cols = t ? mat.rows() : mat.cols();  // the storage's shape
        auto [plan, section] = save_plan(mat, {rows, cols, mat.get_data_type(), mat.get_structure(), pycauset::cls::stored_diagonal(mat)}, path, offset);
        if (!section) return py::none();
        std::shared_ptr<MemoryMapper> produced;
        bool section_taken = false;
        {
            // Fresh: whichever routine makes the result, its new storage is the section (Destination.hpp).
            pycauset::core::Destination into(*section, pycauset::core::Destination::Fresh::Yes);
            produced = mp->produce();
            section_taken = into.taken() != nullptr;
        }
        const bool taken = produced && produced == section->shared_mapper();
        // A step that took the section for a scratch of the result's class (not the result) must
        // have let it go: save writes the result over it next (a holder left would see that).
        if (!taken && section_taken && section->shared_mapper().use_count() > 1)
            throw std::logic_error("save: a step other than the result kept the payload section");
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
    m.def("_write_dense_section", [save_plan](const pycauset::MatrixBase& mat, const std::string& path, uint64_t offset) {
        const pycauset::DataType dt = mat.get_data_type();
        if (dt == pycauset::DataType::BIT) throw std::invalid_argument("_write_dense_section: bool is not stored as NumPy's");
        auto [plan, section] = save_plan(mat, {mat.rows(), mat.cols(), dt}, path, offset);
        if (!section) return false;
        without_gil([](auto& mat, auto section) {
            pycauset::core::compute_fresh(*section, [&] { return pycauset::convert(mat, mat.get_data_type(), pycauset::Keep::Dense); });
        }, mat, own(*section));
        return true;
    }, py::arg("obj"), py::arg("path"), py::arg("offset"));
    // The disk reserve's check for a write PyCauset does not make itself (save_npy, save_npz).
    m.def("_require_disk_room", [](int64_t handle, uint64_t bytes, const std::string& what) {
        pycauset::require_disk_room(handle, bytes, what);
    }, py::arg("handle"), py::arg("bytes"), py::arg("what"));
}
