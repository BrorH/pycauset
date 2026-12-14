#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include <cmath>
#include <limits>
#include "bindings_common.hpp"
#include "element_conversion.hpp"
#include "scalar_args.hpp"
#include "pycauset/math/Reductions.hpp"
#include <vector>

#include "pycauset/core/Errors.hpp"

#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/Determinant.hpp"
#include "pycauset/math/ElementwiseMath.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include "numpy_export_guard.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/ParallelUtils.hpp"


#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "numpy_import.hpp"
#include "size_arg.hpp"
#include "matrix_indexing.hpp"
#include "fast_subscript.hpp"

using namespace pycauset;
using namespace pycauset_bindings::numpy_import;
using pycauset_bindings::SizeArg;

namespace pycauset_bindings::indexing {
bool pending_product_read_allowed(const void* storage) {
    thread_local const void* last = nullptr;
    thread_local int reads = 0;
    if (last != storage) {
        last = storage;
        reads = 0;
    }
    return ++reads <= 64;
}
}  // namespace pycauset_bindings::indexing

namespace {

using namespace pycauset_bindings::indexing;  // matrix_indexing.hpp

// a <op> other for a matrix: NotImplemented for operands that are not matrix-like.
inline py::object matrix_compare(const MatrixBase& a, const py::object& other, pycauset::CompareOp op) {
    pycauset::core::OperationName name("comparison");
    if (auto h = huge_int_compare(a, other, op)) return py::cast(std::shared_ptr<MatrixBase>(h.release()));
    const auto b = compare_operand(weak_scalar(a.get_data_type(), other));
    if (!b) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
    return py::cast(std::shared_ptr<MatrixBase>(pycauset::compare(a, *b, op).release()));
}

// Bitwise ops (math/Bitwise.cpp): a float/complex operand is a TypeError (pycauset::dtype_error,
// translated globally), as in NumPy.

inline py::object matrix_bitwise(const MatrixBase& a, const py::object& other, pycauset::BitwiseOp op) {
    pycauset::core::OperationName name("bitwise operation");
    const auto b = pycauset_bindings::indexing::bitwise_operand(a, other);
    if (!b) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
    return py::cast(std::shared_ptr<MatrixBase>(pycauset::bitwise(a, *b, op).release()));
}

// Construct a structure of a dtype given by name, through the one factory.
template <typename StructureBase>
std::shared_ptr<StructureBase> make_structure(uint64_t rows, uint64_t cols, pycauset::Structure s, const py::object& dtype) {
    auto obj = pycauset::ObjectFactory::create_matrix(rows, cols, dtype_arg(dtype), s, "");
    auto* typed = dynamic_cast<StructureBase*>(obj.get());
    if (typed == nullptr) throw std::logic_error("factory returned the wrong structure");
    obj.release();
    return std::shared_ptr<StructureBase>(typed);
}

inline py::object symmetric_from_triangular(const MatrixBase& source, pycauset::Structure kind) {
    if (source.get_structure() != pycauset::Structure::TRIANGULAR) {
        throw py::type_error("from_triangular expects a TriangularMatrix");
    }
    if (source.is_transposed()) {
        throw py::value_error("from_triangular expects an upper triangle; this one is lower (use its .T)");
    }
    return pycauset::visit_matrix(source, [&](const auto& tri) -> py::object {
        using M = std::decay_t<decltype(tri)>;
        using E = element_of_t<M>;
        if constexpr (std::is_same_v<M, TriangularMatrix<E>> && !std::is_same_v<E, bool>) {
            return py::cast(std::shared_ptr<MatrixBase>(SymmetricMatrix<E>::from_triangular(tri, kind, "").release()));
        } else {
            throw py::type_error("from_triangular is not supported for " + describe(source));
        }
    });
}

// Re-open stored data: the constructors take the *storage* shape and the view flags. Which
// (structure, dtype) pairs exist is the catalogue's decision (DTypeDispatch.hpp).
inline py::object open_storage(pycauset::Structure s, DataType dt, uint64_t rows, uint64_t cols,
                               const std::string& path, size_t offset, uint64_t seed,
                               std::complex<double> scalar, bool is_transposed, bool has_diagonal) {
    using S = pycauset::Structure;
    if (s == S::VECTOR) {
        return pycauset::visit_dtype(dt, [&](auto tag) -> py::object {
            using V = typename pycauset::DenseVectorOf<typename decltype(tag)::type>::type;
            return py::cast(std::shared_ptr<VectorBase>(std::make_shared<V>(rows, path, offset, seed, scalar, is_transposed)));
        });
    }
    if (s == S::UNIT_VECTOR) {
        return py::cast(std::shared_ptr<VectorBase>(std::make_shared<UnitVector>(rows, seed, path, offset, seed, scalar, is_transposed, dt)));
    }
    pycauset::MatrixOptions opts;
    opts.has_diagonal = has_diagonal;
    auto m = pycauset::open_matrix(s, dt, rows, cols, path, offset, seed, scalar, is_transposed, opts);
    return py::cast(std::shared_ptr<MatrixBase>(m.release()));
}


// ---------------------------------------------------------------------------
// NumPy export (to_numpy, np.asarray, __array__), one path for every class, dtype and view:
// the logical values as plain dense storage of the matrix's dtype (the shared typed reader:
// convert / write_out; no copy for plain dense storage), then one copy into the array.
// bool: packed bits unpacked to bytes; float16: the uint16 bits viewed as float16;
// complex_float16: complex64 (NumPy has no complex32). Replaces three exporters (dense-only
// typed, generic per-element, and __array__ with a float64 default for unknown classes).
// ---------------------------------------------------------------------------
// The export's copy into the new array: without the GIL from kGilFreeElements elements on (other
// Python threads run meanwhile), on several threads from 4 MiB (ParallelCopy: NumPy's own copy is
// one thread; 128 MiB took 16.7 ms against NumPy's 26 ms on the Windows run).
void export_copy(void* dst, const void* src, size_t bytes, uint64_t elements) {
    if (elements < kGilFreeElements) {
        std::memcpy(dst, src, bytes);
        return;
    }
    released_and_watched(static_cast<double>(elements), [&] { pycauset::ParallelCopy(dst, src, bytes); });
}

py::object export_numpy(const MatrixBase& mat) {
    pycauset::core::OperationName name("export to NumPy");
    const uint64_t rows = mat.rows(), cols = mat.cols();
    const double n_elements = static_cast<double>(mat.rows()) * static_cast<double>(mat.cols());
    const DataType dt = mat.get_data_type();
    const bool plain = mat.get_structure() == pycauset::Structure::DENSE && pycauset::is_plain(mat) &&
                       rows == mat.base_rows() && cols == mat.base_cols() &&
                       dynamic_cast<const pycauset::BitClosureMatrix*>(&mat) == nullptr;
    std::unique_ptr<MatrixBase> h;
    // Pin the storage across the GIL release: another thread's close() frees it otherwise.
    // The reads go through the pinned mapper's memory.
    (void)mat.require_mapper();  // closed: ValueError
    const std::shared_ptr<MemoryMapper> keep = mat.shared_mapper();
    // A causal matrix: its rows unpacked straight from the triangle (zeros before each row's
    // first column), without the dense bit copy.
    if (const auto* t = dynamic_cast<const pycauset::TriangularMatrix<bool>*>(&mat);
        t && pycauset::is_plain(mat) && dynamic_cast<const pycauset::BitClosureMatrix*>(&mat) == nullptr) {
        py::array_t<bool> out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)});
        bool* dst = out.mutable_data();
        const auto* base = reinterpret_cast<const char*>(t->data());
        released_and_watched(n_elements, [&] {
            pycauset::ParallelFor(0, rows, [&](size_t i) {
                bool* o = dst + i * cols;
                const uint64_t fc = std::min<uint64_t>(t->first_col(i), cols), len = t->row_bits(i);
                std::memset(o, 0, fc);
                pycauset::unpack_bits(reinterpret_cast<const uint64_t*>(base + t->get_row_offset(i)), 0, len, o + fc);
            });
        });
        return out;
    }
    // A complex_float16 packed class without a factor: exported as complex64, which holds its
    // half values exactly, so straight from the complex64 conversion (through complex_float16
    // first it took 70-140 ms at n = 3000; NumPy's complex64 eye 3.4).
    if (!plain && dt == DataType::COMPLEX_FLOAT16 && mat.get_structure() != pycauset::Structure::DENSE &&
        mat.get_structure() != pycauset::Structure::IDENTITY && mat.get_structure() != pycauset::Structure::DIAGONAL &&
        mat.get_scalar() == std::complex<double>(1.0, 0.0) && !mat.is_conjugated() &&
        dynamic_cast<const pycauset::BitView*>(&mat) == nullptr) {
        std::unique_ptr<MatrixBase> w;
        released_and_watched(n_elements, [&] {
            // The packed cast (class kept), then the packed class written out in its own dtype.
            w = pycauset::convert(mat, DataType::COMPLEX_FLOAT32, pycauset::Keep::Structure);
            if (w && !(w->get_structure() == pycauset::Structure::DENSE && pycauset::is_plain(*w)))
                w = pycauset::convert(*w, DataType::COMPLEX_FLOAT32);
        });
        if (w && w->get_structure() == pycauset::Structure::DENSE && pycauset::is_plain(*w) &&
            w->get_data_type() == DataType::COMPLEX_FLOAT32) {
            py::array_t<std::complex<float>> out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)});
            export_copy(out.mutable_data(), w->require_mapper()->get_data(), static_cast<size_t>(rows * cols) * sizeof(std::complex<float>),
                        rows * cols);
            return out;
        }
    }
    if (!plain)
        h = released_and_watched(n_elements, [&] { return dt == DataType::BIT ? pycauset::write_out(mat) : pycauset::convert(mat, dt); });
    const MatrixBase& src = h ? *h : mat;
    const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)};
    if (dt == DataType::BIT) {
        py::array_t<bool> out(shape);
        bool* dst = out.mutable_data();
        const auto& b = static_cast<const DenseMatrix<bool>&>(src);
        const uint64_t* words = b.data();
        const uint64_t stride = b.stride_bytes() / 8;
        released_and_watched(n_elements, [&] {
            pycauset::ParallelFor(0, rows, [&](size_t i) { pycauset::unpack_bits(words + i * stride, 0, cols, dst + i * cols); });
        });
        return out;
    }
    if (dt == DataType::COMPLEX_FLOAT16) {
        py::array_t<std::complex<float>> out(shape);
        std::complex<float>* dst = out.mutable_data();
        // NumPy has no complex32: complex64, exactly.
        const pycauset::complex_half* p = static_cast<const pycauset::DenseMatrix<pycauset::complex_half>&>(src).data();
        maybe_without_gil(rows * cols, {}, [&] {
            pycauset::ParallelForRange(0, rows * cols, [&](size_t k0, size_t k1) {
                for (size_t k = k0; k < k1; ++k) dst[k] = static_cast<std::complex<float>>(p[k]);
            });
        });
        return out;
    }
    const auto* np_dt = pycauset_bindings::numpy_dtype_of(dt);
    if (!np_dt) throw py::type_error(std::string("no NumPy dtype for ") + pycauset::dtype_name(dt));
    py::array out(py::dtype(np_dt->name), shape);
    const void* data = src.require_mapper()->get_data();
    export_copy(out.mutable_data(), data, static_cast<size_t>(rows * cols) * static_cast<size_t>(out.itemsize()), rows * cols);
    return out;
}

// One matmul binding path: `@`, `.matmul`, `pycauset._native.matmul` and NumPy
// operands all come here. The warnings are advisory and never change the result.
inline std::shared_ptr<MatrixBase> matmul_mm(const MatrixBase& a, const MatrixBase& b) {
    pycauset::core::OperationName name("matrix product");
    maybe_warn_float_underpromotion("matmul", promotion::BinaryOp::Matmul, a, b);
    return std::shared_ptr<MatrixBase>(without_gil({&a, &b}, [&] { return pycauset::dispatch_matmul(a, b, ""); }).release());
}

inline std::shared_ptr<VectorBase> matvec(const MatrixBase& a, const VectorBase& v) {
    pycauset::core::OperationName name("matrix-vector product");
    maybe_warn_float_underpromotion("matmul", promotion::BinaryOp::MatrixVectorMultiply, a.get_data_type(),
                                    v.get_data_type());
    return std::shared_ptr<VectorBase>(without_gil({&a, &v}, [&] { return pycauset::matrix_vector_multiply(a, v); }).release());
}

// Matrix arithmetic, the single operator path: `a op other` (`other op a` when
// reflected) for another matrix, any Python/NumPy scalar, or a NumPy array. Scalars go to
// scalar_op (NumPy result dtypes, exact integers, O(1) float views); matrices to the
// element-wise ops. Anything else returns NotImplemented (e.g. BlockMatrix handles it).
inline py::object matrix_arith(const MatrixBase& a, const py::object& other_in, Arith op, bool reflected) {
    pycauset::core::OperationName name("element-wise arithmetic");
    std::shared_ptr<MatrixBase> b;
    // A 0-d array is a scalar of its dtype, as in NumPy (M + np.array(3.0) raised).
    const py::object other = (py::isinstance<py::array>(other_in) && other_in.cast<py::array>().ndim() == 0)
                                 ? other_in[py::tuple()]
                                 : other_in;
    if (py::isinstance<MatrixBase>(other)) {
        b = other.cast<std::shared_ptr<MatrixBase>>();
    } else if (pycauset::ScalarArg s; to_scalar_arg(other, s)) {
        // A NumPy scalar of another float width (float64 M * np.float32(0.5) is float32): the same
        // notice as for two matrices (DType System §9). It fired only for a scalar wider than the
        // matrix.
        if (s.strong) maybe_warn_float_underpromotion(arith_name(op), arith_binary_op(op), a.get_data_type(), s.strong_dtype);
        auto out = maybe_without_gil(a.rows() * a.cols(), {&a}, [&] { return pycauset::scalar_op(a, scalar_kind(op, reflected), s); });
        if (op == Arith::Div) maybe_warn_narrow_division(a.get_data_type(), s.kind == pycauset::ScalarArg::Kind::Int, out->get_data_type());
        return py::cast(std::shared_ptr<MatrixBase>(out.release()));
    } else if (py::isinstance<py::array>(other)) {
        b = elementwise_operand_matrix_from_numpy(other.cast<py::array>());
    } else if (py::isinstance<VectorBase>(other)) {
        // A 1-D operand broadcasts as a row, as in NumPy: the vector's 1 x n view.
        const auto& v = other.cast<const VectorBase&>();
        if (const uint64_t n = v.size(), c = a.cols(); n != c && n != 1 && c != 1) {
            // NumPy's message with the vector's own shape, (n,), not the 1 x n row.
            const std::string vs = v.is_transposed() ? "(1," + std::to_string(n) + ")" : "(" + std::to_string(n) + ",)";
            const std::string ms = "(" + std::to_string(a.rows()) + "," + std::to_string(c) + ")";
            throw py::value_error("operands could not be broadcast together with shapes " + (reflected ? vs + " " + ms : ms + " " + vs));
        }
        b = std::shared_ptr<MatrixBase>(pycauset::as_row_matrix(v).release());
    } else {
        return py::reinterpret_borrow<py::object>(Py_NotImplemented);
    }
    const MatrixBase& x = reflected ? *b : a;
    const MatrixBase& y = reflected ? a : *b;
    maybe_warn_float_underpromotion(arith_name(op), arith_binary_op(op), x, y);
    const uint64_t elements = std::max(x.rows() * x.cols(), y.rows() * y.cols());
    std::unique_ptr<MatrixBase> out = maybe_without_gil(elements, {&x, &y}, [&]() -> std::unique_ptr<MatrixBase> {
        switch (op) {
            case Arith::Add: return pycauset::add(x, y, "");
            case Arith::Sub: return pycauset::subtract(x, y, "");
            case Arith::Mul: return pycauset::elementwise_multiply(x, y, "");
            case Arith::Div: return pycauset::elementwise_divide(x, y, "");
        }
        throw std::logic_error("unknown element-wise operation");
    });
    if (op == Arith::Div) maybe_warn_narrow_division(x.get_data_type(), pycauset::is_integer_or_bit(y.get_data_type()), out->get_data_type());
    return py::cast(std::shared_ptr<MatrixBase>(out.release()));
}

// M ** s and s ** M (element-wise, NumPy's power) for a Python / NumPy scalar or a 0-d array.
// Two matrices are not offered yet: NotImplemented, so Python raises its TypeError.
inline py::object matrix_pow(const MatrixBase& a, const py::object& other_in, bool reflected) {
    pycauset::core::OperationName name("power");
    const py::object other = (py::isinstance<py::array>(other_in) && other_in.cast<py::array>().ndim() == 0)
                                 ? other_in[py::tuple()]
                                 : other_in;
    pycauset::ScalarArg s;
    if (!to_scalar_arg(other, s)) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
    // A NumPy scalar of another float width: the notice `*` gives (the same dtype rule).
    if (s.strong) maybe_warn_float_underpromotion("power", promotion::BinaryOp::ElementwiseMultiply, a.get_data_type(), s.strong_dtype);
    auto out = maybe_without_gil(a.rows() * a.cols(), {&a}, [&] { return pycauset::scalar_power(a, s, reflected); });
    return py::cast(std::shared_ptr<MatrixBase>(out.release()));
}

// M[i, j] and M[i, j] = x through CPython's mapping slots (fast_subscript.hpp): a tuple of two
// integers in range is the key matrixbase_getitem_dispatch / matrixbase_setitem_dispatch hand to
// element_get / element_set; any other call goes to the bound __getitem__ / __setitem__. B is the
// C++ class the Python class is bound to (the pointer pybind11 stores for its instances). Rows
// (`M[i]`, `for row in M`) take the bound method.
namespace fast = pycauset_bindings::fast_subscript;


template <class B>
fast::GenericSlots g_matrix_slots;

template <class B>
PyObject* matrix_subscript(PyObject* self, PyObject* key) noexcept {
    const fast::GenericSlots& slots = g_matrix_slots<B>;
    try {
        if (const B* typed = fast::held_value<B>(self, slots)) {
            const MatrixBase& mat = *typed;
            uint64_t i = 0, j = 0;
            switch (fast::element_key(key, mat.rows(), mat.cols(), slots, i, j)) {
                case fast::Key::Index:
                    if (auto v = ::pycauset_bindings::indexing::pending_product_element(mat, i, j)) return v->release().ptr();
                    return element_get(mat, i, j).release().ptr();
                case fast::Key::Error: return nullptr;
                case fast::Key::Other: break;
            }
        }
    } catch (...) {
        fast::set_python_error();
        return nullptr;
    }
    return slots.get(self, key);
}

template <class B>
int matrix_ass_subscript(PyObject* self, PyObject* key, PyObject* value) noexcept {
    const fast::GenericSlots& slots = g_matrix_slots<B>;
    try {
        // A null value is `del M[key]`: the bound methods' (there is no __delitem__).
        if (B* typed = value != nullptr ? fast::held_value<B>(self, slots) : nullptr) {
            MatrixBase& mat = *typed;
            uint64_t i = 0, j = 0;
            switch (fast::element_key(key, mat.rows(), mat.cols(), slots, i, j)) {
                case fast::Key::Index:
                    ::pycauset_bindings::indexing::element_set_checked(mat, i, j, py::reinterpret_borrow<py::object>(value));
                    return 0;
                case fast::Key::Error: return -1;
                case fast::Key::Other: break;
            }
        }
    } catch (...) {
        fast::set_python_error();
        return -1;
    }
    return slots.set(self, key, value);
}

template <class B>
void install_matrix_slots(const py::object& getitem, const py::object& setitem) {
    fast::install(g_matrix_slots<B>, py::type::of<B>(), getitem, setitem, &matrix_subscript<B>, &matrix_ass_subscript<B>,
                  nullptr);
}

} // namespace

namespace pycauset_bindings {
py::object export_matrix_numpy(const pycauset::MatrixBase& m) { return export_numpy(m); }
}  // namespace pycauset_bindings

void bind_matrix_classes(py::module_& m) {
    auto matrix_base_class = py::reinterpret_borrow<py::class_<MatrixBase, std::shared_ptr<MatrixBase>>>(m.attr("MatrixBase"));
    matrix_base_class
        .def_property_readonly("backing_file", &MatrixBase::get_backing_file)
        .def_property_readonly("is_temporary", &MatrixBase::is_temporary)
        .def("close", &MatrixBase::close)
        // Read-ahead / drop for the whole storage. The accelerator is looked up per call:
        // a handle kept in Python would dangle after the next storage swap.
        .def("_io_prefetch", [](const MatrixBase& m) {
            if (auto* acc = m.get_accelerator()) acc->prefetch(0, SIZE_MAX);
        })
        .def("_io_discard", [](const MatrixBase& m) {
            if (auto* acc = m.get_accelerator()) acc->discard(0, SIZE_MAX);
        })
        .def_property_readonly("seed", &MatrixBase::get_seed)
        // The view flags are read-only; persistence restores conjugation through `_restore_conjugated`
        // (the factor and transpose come with the storage, `_open_storage`).
        .def_property_readonly("scalar", &MatrixBase::get_scalar)
        .def("is_transposed", &MatrixBase::is_transposed)
        .def("is_conjugated", &MatrixBase::is_conjugated)
        // Internal (persistence): the saved conjugation flag (`conj()` sets it on every dtype).
        .def("_restore_conjugated", [](MatrixBase& o) { o.set_conjugated(true); })
        .def_property_readonly(
            "T",
            [](const MatrixBase& mat) {
                auto out = mat.transpose("");
                return std::shared_ptr<MatrixBase>(out.release());
            })
        .def_property_readonly(
            "H",
            [](const MatrixBase& mat) {
                // A^H = conj(A^T): toggle the transposed result's flag (the transpose may
                // already carry one), not `mat`'s.
                auto out = mat.transpose("");
                // (Conjugating real values changes nothing: no flag, so kernels read them plain.)
                out->set_conjugated(is_complex_dtype(mat.get_data_type()) && !out->is_conjugated());
                return std::shared_ptr<MatrixBase>(out.release());
            })
        .def(
            "transpose",
            // NumPy's axes: none, None, (1, 0) or 1, 0 reverse them; (0, 1) keeps them (a view).
            // Other axes raise the errors NumPy raises.
            [](const MatrixBase& mat, const py::args& args) {
                py::sequence axes = args;
                if (args.size() == 1 && args[0].is_none()) axes = py::tuple();
                else if (args.size() == 1 && py::isinstance<py::sequence>(args[0]) && !py::isinstance<py::str>(args[0]))
                    axes = args[0].cast<py::sequence>();
                bool keep = false;
                if (axes.size() != 0) {
                    if (axes.size() != 2) throw py::value_error("axes don't match array");
                    int64_t ax[2];
                    for (int q = 0; q < 2; ++q) {
                        const py::object a = axes[q];
                        if (py::isinstance<py::bool_>(a) || !PyIndex_Check(a.ptr()))
                            throw py::type_error("an integer is required for the axes");
                        ax[q] = py::module_::import("operator").attr("index")(a).cast<int64_t>();
                        if (ax[q] < -2 || ax[q] > 1) {
                            const py::object err = py::module_::import("numpy").attr("exceptions").attr("AxisError");
                            PyErr_SetObject(err.ptr(), py::make_tuple(ax[q], 2).ptr());
                            throw py::error_already_set();
                        }
                        if (ax[q] < 0) ax[q] += 2;
                    }
                    if (ax[0] == ax[1]) throw py::value_error("repeated axis in transpose");
                    keep = ax[0] == 0;
                }
                if (keep) {
                    auto out = mat.clone();
                    auto* m = dynamic_cast<MatrixBase*>(out.get());
                    if (!m) throw std::runtime_error("Internal error: clone() did not return a MatrixBase");
                    out.release();
                    return std::shared_ptr<MatrixBase>(m);
                }
                auto out = mat.transpose("");
                return std::shared_ptr<MatrixBase>(out.release());
            })
        .def(
            "conj",
            [](const MatrixBase& mat) {
                auto out = mat.clone();
                auto* m = dynamic_cast<MatrixBase*>(out.get());
                if (!m) {
                    throw std::runtime_error("Internal error: clone() did not return a MatrixBase");
                }
                // Conjugating real values changes nothing: no flag (it sent every kernel down its
                // view path: a bool vector's conj / itself 13.5 ms, plain 4.8).
                m->set_conjugated(is_complex_dtype(mat.get_data_type()) && !mat.is_conjugated());
                return std::shared_ptr<MatrixBase>(static_cast<MatrixBase*>(out.release()));
            })
        .def_property_readonly("shape", [](const MatrixBase& mat) {
            return py::make_tuple(mat.rows(), mat.cols());
        })
        .def_property_readonly("size", &MatrixBase::size, "Number of elements (rows * cols), as NumPy's ndarray.size.")
        .def_property_readonly("ndim", [](const MatrixBase&) { return 2; }, "Number of dimensions (2), as NumPy's ndarray.ndim.")
        .def("__len__", [](const MatrixBase& m) { return m.rows(); })  // NumPy: len is shape[0]
        .def("rows", &MatrixBase::rows)
        .def("cols", &MatrixBase::cols)
        .def("_to_numpy_fast", [](const MatrixBase& mat, bool allow_huge) -> py::object {
            if (!allow_huge) {
                pycauset_bindings::ensure_numpy_export_allowed(mat);
            }
            return export_numpy(mat);
        }, py::arg("allow_huge") = false)
        .def("trace", [](const MatrixBase& mat) { return pycauset_bindings::reduction_to_py(pycauset::trace(mat)); })
        .def("_determinant", [](const MatrixBase& mat) -> py::object {  // pc.det
            // NumPy kinds: complex for complex matrices, float otherwise.
            const std::complex<double> d = without_gil({&mat}, [&] { return pycauset::determinant(mat); });
            const DataType dt = mat.get_data_type();
            const bool cplx = is_complex_dtype(dt) || mat.get_scalar().imag() != 0.0;
            return cplx ? py::cast(d) : py::cast(d.real());
        })
        .def("_slogdet", [](const MatrixBase& mat) -> py::tuple {  // pc.slogdet
            const auto [sign, logabs] = without_gil({&mat}, [&] { return pycauset::slogdet(mat); });
            const DataType dt = mat.get_data_type();
            const bool cplx = is_complex_dtype(dt) || mat.get_scalar().imag() != 0.0;
            return py::make_tuple(cplx ? py::cast(sign) : py::cast(sign.real()), logabs);
        })
        .def(
            "__matmul__",
            [](const MatrixBase& a, const std::shared_ptr<MatrixBase>& b) { return matmul_mm(a, *b); },
            py::arg("other").none(false), py::is_operator())
        .def(
            "__matmul__",
            [](const MatrixBase& a, const std::shared_ptr<VectorBase>& v) -> py::object {
                // A transposed vector is a row, shape (1, n) (VectorBase): the product with a (k, 1)
                // matrix is the (k, n) outer product and any other inner size raises, as NumPy's
                // matmul. Its orientation was ignored (M @ v.T was M @ v).
                if (v->is_transposed()) return py::cast(matmul_mm(a, *pycauset::as_row_matrix(*v)));
                return py::cast(matvec(a, *v));
            },
            py::arg("other").none(false), py::is_operator())
        .def(
            "__matmul__",
            [](const MatrixBase& a, const py::array& b) -> py::object {
                if (b.ndim() == 1) return py::cast(matvec(a, *vector_from_numpy(b)));
                if (b.ndim() == 2) return py::cast(matmul_mm(a, *matrix_from_numpy(b)));
                throw py::value_error("Unsupported array rank for matmul");
            },
            py::arg("other"), py::is_operator())
        .def(
            "__rmatmul__",
            // ndarray @ matrix: NumPy defers (`__array_ufunc__ = None`). A 1-D array is a row
            // vector (NumPy's vector @ matrix), returned as a vector.
            [](const MatrixBase& a, const py::array& b) -> py::object {
                if (b.ndim() == 1) return py::cast(vecmat(*vector_from_numpy(b), a));  // 1-D, as NumPy
                if (b.ndim() == 2) return py::cast(matmul_mm(*matrix_from_numpy(b), a));
                throw py::value_error("Unsupported array rank for matmul");
            },
            py::arg("other"), py::is_operator())
        .def(
            "__matmul__",
            [](const MatrixBase&, const py::object&) -> py::object {
                // Allow other operand types (e.g., internal BlockMatrix) to
                // handle the operation via their __rmatmul__.
                return py::reinterpret_borrow<py::object>(Py_NotImplemented);
            },
            py::arg("other"), py::is_operator())
        .def("__add__", [](const MatrixBase& a, const py::object& b) { return matrix_arith(a, b, Arith::Add, false); }, py::arg("other"), py::is_operator())
        .def("__radd__", [](const MatrixBase& a, const py::object& b) { return matrix_arith(a, b, Arith::Add, true); }, py::arg("other"), py::is_operator())
        .def("__sub__", [](const MatrixBase& a, const py::object& b) { return matrix_arith(a, b, Arith::Sub, false); }, py::arg("other"), py::is_operator())
        .def("__rsub__", [](const MatrixBase& a, const py::object& b) { return matrix_arith(a, b, Arith::Sub, true); }, py::arg("other"), py::is_operator())
        .def("__mul__", [](const MatrixBase& a, const py::object& b) { return matrix_arith(a, b, Arith::Mul, false); }, py::arg("other"), py::is_operator())
        .def("__rmul__", [](const MatrixBase& a, const py::object& b) { return matrix_arith(a, b, Arith::Mul, true); }, py::arg("other"), py::is_operator())
        .def("__truediv__", [](const MatrixBase& a, const py::object& b) { return matrix_arith(a, b, Arith::Div, false); }, py::arg("other"), py::is_operator())
        .def("__pow__", [](const MatrixBase& a, const py::object& b) { return matrix_pow(a, b, false); }, py::arg("other"), py::is_operator(),
             "M ** s: s-th power of every element (np.power): NumPy's result dtype; an integer result is exact (value bounds).")
        .def("__rpow__", [](const MatrixBase& a, const py::object& b) { return matrix_pow(a, b, true); }, py::arg("other"), py::is_operator(),
             "s ** M: s to the power of every element (np.power).")
        .def("__rtruediv__", [](const MatrixBase& a, const py::object& b) { return matrix_arith(a, b, Arith::Div, true); }, py::arg("other"), py::is_operator())
        .def(
            "__neg__",
            [](const MatrixBase& a) {
                // unary minus (wraps for unsigned ints like NumPy; bit/bool raises).
                return std::shared_ptr<MatrixBase>(pycauset::negate(a).release());
            },
            py::is_operator())
        .def(
            "__pos__",
            [](const MatrixBase& a) {
                // NumPy 2 has no `positive` for bool (TypeError); it returned the bool matrix.
                if (a.get_data_type() == DataType::BIT) throw pycauset::dtype_error("unary + is not supported for bool matrices");
                return std::shared_ptr<MatrixBase>(a.multiply_scalar(static_cast<int64_t>(1)).release());
            },
            py::is_operator());



    // Native-side export ceiling so NumPy coercion paths (buffer protocol / native __array__)
    // honor the same policy as pycauset.to_numpy(...).
    m.def(
        "_set_numpy_export_max_bytes",
        [](py::object limit) {
            if (limit.is_none()) {
                pycauset_bindings::g_numpy_export_max_bytes.store(-1);
                return;
            }
            const int64_t v = limit.cast<int64_t>();
            pycauset_bindings::g_numpy_export_max_bytes.store(v);
        },
        py::arg("limit"));

    // ------------------------------------------------------------------------------------
    // One Python class per structure; the dtype is an attribute.
    // Every method is generic over dtype through pycauset::visit_matrix (DTypeDispatch.hpp);
    // the polymorphic type hook in bindings_common.hpp maps each object to its class.
    // ------------------------------------------------------------------------------------
    matrix_base_class
        .def_property_readonly(
            "dtype",
            [](const MatrixBase& mat) { return std::string(pycauset::dtype_name(mat.get_data_type())); },
            "Element type, e.g. 'float64', 'int32', 'bool' (bit), 'complex_float64'.")
        .def("__getitem__", [](const MatrixBase& mat, const py::object& key) -> py::object {
            return matrixbase_getitem_dispatch(mat, key);
        }, py::arg("key"))
        .def("__setitem__", [](MatrixBase& mat, const py::object& key, const py::object& value) {
            matrixbase_setitem_dispatch(mat, key, value);
        }, py::arg("key"), py::arg("value"))
        .def("fill", [](MatrixBase& mat, const py::object& value) {
            pycauset::visit_matrix(mat, [&](auto& typed) {
                using M = std::remove_reference_t<decltype(typed)>;
                if constexpr (requires { typed.fill(element_from_py<M>(value)); }) {
                    typed.fill(element_from_py<M>(value));
                } else {
                    throw py::type_error(std::string("fill() is not supported for ") + describe(mat));
                }
            });
        }, py::arg("value"))
        // Comparisons: element-wise, a bool matrix. Defining __eq__ makes the class unhashable,
        // as NumPy's arrays. NumPy's truth value: one element is its value; more (or none) is
        // ambiguous, so `if A == B:` never passes for unequal matrices.
        .def("__bool__", [](const MatrixBase& a) {
            if (a.rows() * a.cols() == 0) throw py::value_error("The truth value of an empty matrix is ambiguous. Use `A.size > 0` to check that it is not empty.");
            if (a.rows() * a.cols() != 1) {
                throw py::value_error("The truth value of a matrix with more than one element is ambiguous. Use pc.sum(A == B) == A.size, or compare np.asarray(...) with .all() / .any()");
            }
            return element_get(a, 0, 0).cast<bool>();
        })
        .def("__eq__", [](const MatrixBase& a, const py::object& o) { return matrix_compare(a, o, pycauset::CompareOp::Eq); }, py::arg("other"), py::is_operator())
        .def("__ne__", [](const MatrixBase& a, const py::object& o) { return matrix_compare(a, o, pycauset::CompareOp::Ne); }, py::arg("other"), py::is_operator())
        .def("__lt__", [](const MatrixBase& a, const py::object& o) { return matrix_compare(a, o, pycauset::CompareOp::Lt); }, py::arg("other"), py::is_operator())
        .def("__le__", [](const MatrixBase& a, const py::object& o) { return matrix_compare(a, o, pycauset::CompareOp::Le); }, py::arg("other"), py::is_operator())
        .def("__gt__", [](const MatrixBase& a, const py::object& o) { return matrix_compare(a, o, pycauset::CompareOp::Gt); }, py::arg("other"), py::is_operator())
        .def("__ge__", [](const MatrixBase& a, const py::object& o) { return matrix_compare(a, o, pycauset::CompareOp::Ge); }, py::arg("other"), py::is_operator())
        .def("__invert__", [](const MatrixBase& a) { return std::shared_ptr<MatrixBase>(pycauset::bitwise_not(a).release()); },
             py::is_operator())
        // & | ^ are commutative, so the reflected forms are the same call.
        .def("__and__", [](const MatrixBase& a, const py::object& o) { return matrix_bitwise(a, o, pycauset::BitwiseOp::And); }, py::arg("other"), py::is_operator())
        .def("__rand__", [](const MatrixBase& a, const py::object& o) { return matrix_bitwise(a, o, pycauset::BitwiseOp::And); }, py::arg("other"), py::is_operator())
        .def("__or__", [](const MatrixBase& a, const py::object& o) { return matrix_bitwise(a, o, pycauset::BitwiseOp::Or); }, py::arg("other"), py::is_operator())
        .def("__ror__", [](const MatrixBase& a, const py::object& o) { return matrix_bitwise(a, o, pycauset::BitwiseOp::Or); }, py::arg("other"), py::is_operator())
        .def("__xor__", [](const MatrixBase& a, const py::object& o) { return matrix_bitwise(a, o, pycauset::BitwiseOp::Xor); }, py::arg("other"), py::is_operator())
        .def("__rxor__", [](const MatrixBase& a, const py::object& o) { return matrix_bitwise(a, o, pycauset::BitwiseOp::Xor); }, py::arg("other"), py::is_operator())
        .def_property_readonly("is_lazy", [](const MatrixBase& mat) {
            if (auto* c = dynamic_cast<const pycauset::BitView*>(&mat)) {
                if (!c->is_materialized()) return true;
            }
            if (const auto mp = mat.shared_mapper(); mp && mp->is_pending()) return true;  // a lazy product
            return mat.get_scalar() != std::complex<double>(1.0, 0.0) || mat.is_transposed() || mat.is_conjugated();
        }, "True when the elements are computed on read (a view or closure) rather than stored.")
        .def_property_readonly("writeable", [](const MatrixBase& mat) { return !mat.is_read_only(); },
            "False for a read-only matrix (the causal matrix of a set made from a sprinkle or a generator): "
            "writing raises. Its copies are writable.")
        .def("_read_only_view", [](const MatrixBase& mat) {
            auto c = mat.clone();  // shares the storage (copy on write)
            std::shared_ptr<MatrixBase> out(static_cast<MatrixBase*>(c.release()));
            out->set_write_policy(::PersistentObject::WritePolicy::ReadOnly);
            return out;
        }, "Internal: the same matrix as a read-only object (a sprinkled set's), storage shared.")
        .def("_order_view", [](const MatrixBase& mat) {
            auto c = mat.clone();
            std::shared_ptr<MatrixBase> out(static_cast<MatrixBase*>(c.release()));
            out->set_write_policy(::PersistentObject::WritePolicy::Order);
            out->set_order_checked(true);
            return out;
        }, "Internal: the same matrix as the source of a causal set made from it (a valid order): element "
           "writes are checked to keep it an order, other writes mark it for validation. Storage shared.")
        .def_property_readonly("_order_checked", [](const MatrixBase& mat) { return mat.order_checked(); },
            "Internal: every write since the set last validated its order kept it an order.")
        .def("_set_order_checked", [](MatrixBase& mat, bool checked) { mat.set_order_checked(checked); },
            py::arg("checked") = true, "Internal: the set validated its order (or a copy carries that it has not).")
        .def_property_readonly("_pending", [](const MatrixBase& mat) {
            const auto mp = mat.shared_mapper();
            return mp && mp->is_pending();
        }, "Internal: the storage is a lazy product not computed yet (asking for its file computes it).");

    // --- DenseMatrix ---------------------------------------------------------------------
    py::class_<pycauset::DenseMatrixBase, MatrixBase, std::shared_ptr<pycauset::DenseMatrixBase>>(
        m, "DenseMatrix", "Dense matrix of any dtype. Prefer pycauset.matrix / zeros / empty to construct.")
        .def(py::init([](SizeArg rows, std::optional<SizeArg> cols, const py::object& dtype) {
                 return make_structure<pycauset::DenseMatrixBase>(
                     dim_arg(rows), dim_arg(cols.value_or(rows)), pycauset::Structure::DENSE, dtype);
             }),
             py::arg("rows"), py::arg("cols") = std::nullopt, py::arg("dtype") = "float64")
        .def("set_identity", [](pycauset::DenseMatrixBase& mat) {
            pycauset::visit_matrix(mat, [&](auto& typed) {
                if constexpr (requires { typed.set_identity(); }) {
                    typed.set_identity();
                } else {
                    throw py::type_error(std::string("set_identity() is not supported for ") + describe(mat));
                }
            });
        })
        .def_static(
            "random",
            [](SizeArg rows, std::optional<SizeArg> cols, double p, std::optional<uint64_t> seed) {
                auto out = DenseBitMatrix::random(dim_arg(rows), dim_arg(cols.value_or(rows)), p, "", seed);
                return std::shared_ptr<MatrixBase>(out.release());
            },
            py::arg("rows"), py::arg("cols") = std::nullopt, py::arg("p") = 0.5, py::arg("seed") = std::nullopt,
            "Random bit (dtype 'bool') matrix; each entry is 1 with probability p.");

    // --- TriangularMatrix (strictly upper; a causal matrix is TriangularMatrix of dtype 'bool') ---
    py::class_<TriangularMatrixBase, MatrixBase, std::shared_ptr<TriangularMatrixBase>>(
        m, "TriangularMatrix", "Upper-triangular matrix (strict unless has_diagonal). Causal matrices have dtype 'bool'.")
        .def(py::init([](SizeArg n, const py::object& dtype, const py::object& has_diagonal) {
                 // A bool (NumPy's too): nan, 2.5 and 1+1j were taken as True.
                 const bool exact = PyBool_Check(has_diagonal.ptr()) ||
                                    (std::string(Py_TYPE(has_diagonal.ptr())->tp_name) == "numpy.bool" ||
                                     std::string(Py_TYPE(has_diagonal.ptr())->tp_name) == "numpy.bool_");
                 if (!exact)
                     throw py::type_error(std::string("TriangularMatrix: has_diagonal must be a bool, not ") +
                                          Py_TYPE(has_diagonal.ptr())->tp_name);
                 pycauset::MatrixOptions opts;
                 opts.has_diagonal = has_diagonal.cast<bool>();
                 auto m = pycauset::make_matrix(pycauset::Structure::TRIANGULAR, dtype_arg(dtype), dim_arg(n), dim_arg(n), "", opts);
                 return std::shared_ptr<TriangularMatrixBase>(static_cast<TriangularMatrixBase*>(m.release()));
             }),
             py::arg("n"), py::arg("dtype") = "float64", py::arg("has_diagonal") = py::bool_(false))
        .def_property_readonly("has_diagonal", &TriangularMatrixBase::has_diagonal)
        .def_static(
            "random",
            [](SizeArg n, double p, std::optional<uint64_t> seed) {
                auto out = TriangularBitMatrix::random(dim_arg(n), p, "", seed);
                return std::shared_ptr<MatrixBase>(out.release());
            },
            py::arg("n"), py::arg("p") = 0.5, py::arg("seed") = std::nullopt,
            "Random strictly upper-triangular bit (dtype 'bool') matrix; each entry is 1 with probability p.");

    // --- DiagonalMatrix / IdentityMatrix ---------------------------------------------------
    py::class_<pycauset::DiagonalMatrixBase, MatrixBase, std::shared_ptr<pycauset::DiagonalMatrixBase>>(
        m, "DiagonalMatrix", "Diagonal matrix (stores n elements).")
        .def(py::init([](SizeArg n, const py::object& dtype) {
                 return make_structure<pycauset::DiagonalMatrixBase>(dim_arg(n), dim_arg(n), pycauset::Structure::DIAGONAL, dtype);
             }),
             py::arg("n"), py::arg("dtype") = "float64");

    py::class_<pycauset::IdentityMatrixBase, MatrixBase, std::shared_ptr<pycauset::IdentityMatrixBase>>(
        m, "IdentityMatrix", "Identity matrix (no element storage; read-only).")
        .def(py::init([](SizeArg rows, std::optional<SizeArg> cols, const py::object& dtype) {
                 return make_structure<pycauset::IdentityMatrixBase>(
                     dim_arg(rows), dim_arg(cols.value_or(rows)), pycauset::Structure::IDENTITY, dtype);
             }),
             py::arg("rows"), py::arg("cols") = std::nullopt, py::arg("dtype") = "float64");

    // --- The packed symmetric family (one C++ class with a kind, four Python classes) -------
    // Every SymmetricMatrix<T> derives all four C++ markers; Python keeps the classes unrelated
    // (an antisymmetric matrix is not symmetric; a complex symmetric matrix is not Hermitian),
    // hence MatrixBase as the base. The structure picks the class (bindings_common.hpp).
    // `default_dtype`: float64, and complex_float64 for the Hermitian kinds (there is no real
    // Hermitian class, so `HermitianMatrix(n)` with a float64 default raised).
    auto bind_symmetric_kind = [&](auto marker, const char* name, pycauset::Structure kind, const char* doc,
                                   const char* from_doc, const char* default_dtype = "float64") {
        using B = typename decltype(marker)::type;
        py::class_<B, MatrixBase, std::shared_ptr<B>>(m, name, doc)
            .def(py::init([kind](SizeArg n, const py::object& dtype) {
                     return make_structure<B>(dim_arg(n), dim_arg(n), kind, dtype);
                 }),
                 py::arg("n"), py::arg("dtype") = default_dtype)
            .def_static("from_triangular", [kind](const MatrixBase& source) { return symmetric_from_triangular(source, kind); },
                        py::arg("source"), from_doc);
    };
    bind_symmetric_kind(pycauset::type_tag<pycauset::SymmetricMatrixBase>{}, "SymmetricMatrix",
                        pycauset::Structure::SYMMETRIC, "Symmetric matrix, A == A.T (packed upper triangle).",
                        "Symmetric matrix whose upper triangle is `source`'s.");
    bind_symmetric_kind(pycauset::type_tag<pycauset::AntiSymmetricMatrixBase>{}, "AntiSymmetricMatrix",
                        pycauset::Structure::ANTISYMMETRIC,
                        "Antisymmetric matrix, A == -A.T (packed upper triangle, the diagonal stored as zeros; signed dtypes).",
                        "Antisymmetric matrix whose strict upper triangle is `source`'s (its diagonal must be zero).");
    bind_symmetric_kind(pycauset::type_tag<pycauset::HermitianMatrixBase>{}, "HermitianMatrix",
                        pycauset::Structure::HERMITIAN,
                        "Hermitian matrix, A == A.conj().T (packed upper triangle, real diagonal; complex dtypes). "
                        "Not the same as a complex SymmetricMatrix (A == A.T).",
                        "Hermitian matrix whose upper triangle is `source`'s (its diagonal must be real).", "complex_float64");
    bind_symmetric_kind(pycauset::type_tag<pycauset::SkewHermitianMatrixBase>{}, "SkewHermitianMatrix",
                        pycauset::Structure::SKEW_HERMITIAN,
                        "Skew-Hermitian matrix, A == -A.conj().T (packed upper triangle, imaginary diagonal; "
                        "complex dtypes).",
                        "Skew-Hermitian matrix whose upper triangle is `source`'s (its diagonal must be imaginary).", "complex_float64");

    // --- M[i, j] and M[i, j] = x without pybind11's dispatch (fast_subscript.hpp), on every
    // matrix class (all bound above) --------------------------------------------------------
    {
        const py::object getitem = py::getattr(matrix_base_class, "__getitem__");
        const py::object setitem = py::getattr(matrix_base_class, "__setitem__");
        install_matrix_slots<MatrixBase>(getitem, setitem);
        install_matrix_slots<pycauset::DenseMatrixBase>(getitem, setitem);
        install_matrix_slots<TriangularMatrixBase>(getitem, setitem);
        install_matrix_slots<pycauset::DiagonalMatrixBase>(getitem, setitem);
        install_matrix_slots<pycauset::IdentityMatrixBase>(getitem, setitem);
        install_matrix_slots<pycauset::SymmetricMatrixBase>(getitem, setitem);
        install_matrix_slots<pycauset::AntiSymmetricMatrixBase>(getitem, setitem);
        install_matrix_slots<pycauset::HermitianMatrixBase>(getitem, setitem);
        install_matrix_slots<pycauset::SkewHermitianMatrixBase>(getitem, setitem);
    }

    // --- Re-open stored data (persistence.load) ---------------------------------------------
    m.def(
        "_open_storage",
        [](const std::string& structure, const std::string& dtype, uint64_t rows, uint64_t cols,
           const std::string& path, size_t offset, uint64_t seed, std::complex<double> scalar,
           bool is_transposed, bool has_diagonal) -> py::object {
            return open_storage(pycauset::parse_structure(structure), pycauset::parse_dtype_name(dtype), rows, cols,
                                path, offset, seed, scalar, is_transposed, has_diagonal);
        },
        py::arg("structure"), py::arg("dtype"), py::arg("rows"), py::arg("cols"), py::arg("path"),
        py::arg("offset"), py::arg("seed"), py::arg("scalar"), py::arg("is_transposed"),
        py::arg("has_diagonal") = false,
        "Internal: map an existing data file as a matrix or vector (storage shape; the view flags are applied).");
    m.def("_materialize_for_save", [](const std::shared_ptr<MatrixBase>& mat) -> std::shared_ptr<MatrixBase> {
        // Bit views read another object's storage layout; files store the packed result.
        if (auto* c = dynamic_cast<const pycauset::BitView*>(mat.get())) {
            return std::shared_ptr<MatrixBase>(c->materialized_copy().release());
        }
        // A window's file must hold the window, not the whole storage it looks into (the view
        // record has no offsets): saving A[1:4, 1:4] stored all of A.
        if (mat->is_subview()) return std::shared_ptr<MatrixBase>(pycauset::write_out(*mat).release());
        return mat;
    }, py::arg("matrix").none(false));
    m.def("materialize", [](const std::shared_ptr<MatrixBase>& mat) -> std::shared_ptr<MatrixBase> {
        if (auto* c = dynamic_cast<const pycauset::BitClosureMatrix*>(mat.get())) {
            return std::shared_ptr<MatrixBase>(c->materialized_copy().release());
        }
        if (auto* c = dynamic_cast<const pycauset::BitView*>(mat.get())) {
            // A cast view k * C: its packed result, then as a materialized triangular matrix.
            std::shared_ptr<MatrixBase> out(c->materialized_copy().release());
            if (out->is_transposed())
                out.reset(pycauset::convert(*out, out->get_data_type(), pycauset::Keep::Structure).release());
            return out;
        }
        if (mat->get_scalar() != std::complex<double>(1.0, 0.0) || mat->is_transposed() || mat->is_conjugated()) {
            return std::shared_ptr<MatrixBase>(pycauset::convert(*mat, mat->get_data_type(), pycauset::Keep::Structure).release());
        }
        // A deferred product: compute its storage now (through the runner, which releases the GIL).
        if (const auto mp = mat->shared_mapper(); mp && mp->is_pending()) mp->ensure();
        return mat;
    }, py::arg("matrix"), "The matrix with its elements stored (views, closures and deferred products evaluated).");
    m.def("_debug_fill", [](MatrixBase& mat, py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> arr) {
        // Test-harness helper (tests/atlas/timing.py): write the stored entries of `mat` from a
        // logical array in one typed C++ loop, instead of n^2 Python `m[i, j] = v` calls.
        const Structure st = mat.get_structure();
        if (st == Structure::IDENTITY) return;
        auto a = arr.unchecked<2>();
        const uint64_t rows = mat.rows(), cols = mat.cols();
        if (static_cast<uint64_t>(a.shape(0)) != rows || static_cast<uint64_t>(a.shape(1)) != cols) {
            throw py::value_error("_debug_fill: shape mismatch");
        }
        const bool diag = st == Structure::TRIANGULAR && static_cast<const TriangularMatrixBase&>(mat).has_diagonal();
        pycauset::visit_matrix(mat, [&](auto& typed) {
            using T = std::decay_t<decltype(typed.get(0, 0))>;
            if constexpr (requires { typed.set(0, 0, T{}); }) {
                for (uint64_t i = 0; i < rows; ++i) {
                    for (uint64_t j = 0; j < cols; ++j) {
                        const bool stored = st == Structure::DENSE ? true
                                          : st == Structure::TRIANGULAR ? (diag ? j >= i : j > i)
                                          : (st == Structure::SYMMETRIC || st == Structure::HERMITIAN ||
                                             st == Structure::SKEW_HERMITIAN) ? j >= i
                                          : st == Structure::ANTISYMMETRIC ? j > i
                                          : st == Structure::DIAGONAL ? i == j : false;
                        const std::complex<double> z = a(static_cast<py::ssize_t>(i), static_cast<py::ssize_t>(j));
                        if (!stored || z == std::complex<double>(0.0, 0.0)) continue;
                        if constexpr (std::is_same_v<T, bool>) typed.set(i, j, z.real() != 0.0);
                        else if constexpr (pycauset::is_complex_element_v<T> || std::is_same_v<T, std::complex<double>>)
                            typed.set(i, j, T(z));
                        else typed.set(i, j, static_cast<T>(z.real()));
                    }
                }
            } else {
                throw py::type_error("_debug_fill: matrix class has no typed set");
            }
        });
    }, py::arg("matrix"), py::arg("values"));
    m.def("_debug_is_closure", [](const MatrixBase& mat) {
        return dynamic_cast<const pycauset::BitView*>(&mat) != nullptr;
    }, py::arg("matrix"), "True for a lazy view over a causal matrix's bits (C +- C.T, k * C).");
    m.def("_pack_as", [](const MatrixBase& mat, const std::string& structure, bool has_diagonal) {
        return std::shared_ptr<MatrixBase>(
            pycauset::pack_as(mat, pycauset::parse_structure(structure), has_diagonal).release());
    }, py::arg("matrix"), py::arg("structure"), py::arg("has_diagonal") = false,
       "Internal: the stored region of `matrix` as a new matrix of `structure` (same dtype).");
    m.def("_has_structure", [](const MatrixBase& mat, const std::string& structure, double rtol, double atol) {
        return pycauset::has_structure(mat, pycauset::parse_structure(structure), rtol, atol);
    }, py::arg("matrix"), py::arg("structure"), py::arg("rtol"), py::arg("atol"),
       "Internal: whether `matrix` is symmetric / antisymmetric / hermitian (exact for integer and "
       "bool, NumPy's isclose for float and complex).");
    m.def("_causal_input_check", [](const MatrixBase& mat) { return pycauset::causal_input_check(mat); },
          py::arg("matrix"), "Internal: (a value other than 0 / 1, a non-zero value on or below the diagonal).");
    m.def("_diagonal_from_vector", [](const pycauset::VectorBase& v) {
        return std::shared_ptr<MatrixBase>(pycauset::diagonal_from_vector(v).release());
    }, py::arg("vector"), "Internal: a DiagonalMatrix with `vector` on its diagonal (same dtype).");
    m.def("_structure_of", [](const py::object& obj) -> std::string {
        if (py::isinstance<MatrixBase>(obj)) return pycauset::structure_name(obj.cast<const MatrixBase&>().get_structure());
        if (py::isinstance<VectorBase>(obj)) return pycauset::structure_name(obj.cast<const VectorBase&>().get_structure());
        throw py::type_error("not a pycauset matrix or vector");
    }, py::arg("obj"), "Internal: the storage structure name ('dense', 'triangular', ...).");

    // The native NumPy importer (internal: pycauset.asarray is the facade, which also takes lists
    // and pycauset objects).
    m.def("_asarray", [](const py::array& array) -> py::object {
        if (array.ndim() == 1) return py::cast(vector_from_numpy(array));
        if (array.ndim() == 2) return py::cast(matrix_from_numpy(array));
        throw py::value_error("asarray only supports 1D or 2D arrays");
    }, py::arg("array"));


    m.def(
        "cholesky",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil({a.get()}, [&] { return pycauset::cholesky(*a); });
            return std::shared_ptr<MatrixBase>(out.release());
        },
        py::arg("a").none(false));

    m.def(
        "eig",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil({a.get()}, [&] { return pycauset::eig(*a); });
            return std::make_pair(
                std::shared_ptr<VectorBase>(out.first.release()),
                std::shared_ptr<MatrixBase>(out.second.release())
            );
        },
        py::arg("a").none(false));

    m.def(
        "eigvals",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil({a.get()}, [&] { return pycauset::eigvals(*a); });
            return std::shared_ptr<VectorBase>(out.release());
        },
        py::arg("a").none(false));

    m.def(
        "eigh",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil({a.get()}, [&] { return pycauset::eigh(*a); });
            return std::make_pair(
                std::shared_ptr<VectorBase>(out.first.release()),
                std::shared_ptr<MatrixBase>(out.second.release())
            );
        },
        py::arg("a").none(false));

    m.def(
        "eigvalsh",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil({a.get()}, [&] { return pycauset::eigvalsh(*a); });
            return std::shared_ptr<VectorBase>(out.release());
        },
        py::arg("a").none(false));

    // Internal (tests, benchmarks): the eigensolver's block product a @ x for an n x w float64
    // array x (math/LinearAlgebra.cpp): exact=True, each column bit for bit a @ x[:, c]; False,
    // a lazy closure's values rounded to one digit first (the Krylov products).
    m.def(
        "_matrix_block_multiply",
        [](std::shared_ptr<MatrixBase> a, py::array_t<double, py::array::c_style | py::array::forcecast> x, bool exact) {
            if (x.ndim() != 2 || static_cast<uint64_t>(x.shape(0)) != a->rows())
                throw std::invalid_argument("_matrix_block_multiply: x must be n x w");
            const uint64_t n = a->rows(), w = static_cast<uint64_t>(x.shape(1));
            py::array_t<double> y(std::vector<py::ssize_t>{static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(w)});
            const double* xp = x.data();
            double* yp = y.mutable_data();
            const auto sums = exact ? pycauset::BlockSums::Exact : pycauset::BlockSums::OneDigit;
            without_gil({a.get()}, [&] { pycauset::matrix_block_multiply(*a, xp, w, yp, sums); return 0; });
            return y;
        },
        py::arg("a").none(false), py::arg("x"), py::arg("exact") = false);
    // Internal (A/B measurements): the eigensolver's block width where a one-pass block product
    // applies; 0 restores the default. Returns the previous setting.
    m.def("_set_eigen_block_width", [](uint64_t w) { return pycauset::set_block_width(w); }, py::arg("w"));
    // Tests only: the eigensolver's fresh residual check multiplies by A + offset I (it must then
    // raise). Returns the previous setting.
    m.def("_set_eigen_check_offset", [](double offset) { return pycauset::set_eigen_check_offset(offset); },
          py::arg("offset"));

    m.def(
        "eigvals_arnoldi",
        [](std::shared_ptr<MatrixBase> a, int k, int m, double tol) {
            auto out = without_gil({a.get()}, [&] { return pycauset::eigvals_arnoldi(*a, k, m, tol); });
            return std::shared_ptr<VectorBase>(out.release());
        },
        py::arg("a").none(false),
        py::arg("k"),
        py::arg("m"),
        py::arg("tol") = 1e-6);

    // eigh / eigvalsh / eig / eigvals with k (the Python layer): (values, vectors or None).
    m.def(
        "_eig_topk",
        [](std::shared_ptr<MatrixBase> a, int k, int m, double tol, bool vectors, bool hermitian) {
            auto wv = without_gil({a.get()}, [&] { return pycauset::eig_topk(*a, k, m, tol, vectors, hermitian); });
            py::object v = py::none();
            if (wv.second) v = py::cast(std::shared_ptr<MatrixBase>(wv.second.release()));
            return py::make_tuple(std::shared_ptr<VectorBase>(wv.first.release()), v);
        },
        py::arg("a").none(false), py::arg("k"), py::arg("m"), py::arg("tol"), py::arg("vectors"), py::arg("hermitian"),
        "Internal: the k eigenpairs of largest magnitude (eigh / eig with k).");

    m.def(
        "eigvals_skew",
        [](std::shared_ptr<MatrixBase> a, int k) {
            auto out = without_gil({a.get()}, [&] { return pycauset::eigvals_skew(*a, k); });
            return std::shared_ptr<VectorBase>(out.release());
        },
        py::arg("a").none(false),
        py::arg("k"));

    m.def(
        "eig_skew",
        [](std::shared_ptr<MatrixBase> a, int k) {
            auto out = without_gil({a.get()}, [&] { return pycauset::eig_skew(*a, k); });
            return std::make_pair(
                std::shared_ptr<VectorBase>(out.first.release()),
                std::shared_ptr<MatrixBase>(out.second.release())
            );
        },
        py::arg("a").none(false),
        py::arg("k"));

    // The matrix inverse (pycauset.inv). NumPy's `invert` is bitwise NOT, so there is no
    // .invert() / .inverse() method.
    m.def("_inv", [](const MatrixBase& mat) { return std::shared_ptr<MatrixBase>(without_gil({&mat}, [&] { return pycauset::inverse(mat); }).release()); },
          py::arg("a").none(false));  // one entry (LinearAlgebra.cpp)

    m.def(
        "_compute_k_matrix",
        [](std::shared_ptr<MatrixBase> C, double a) {
            return std::shared_ptr<MatrixBase>(::compute_k_matrix(*C, a).release());
        },
        py::arg("C").none(false),
        py::arg("a").none(false));

}
