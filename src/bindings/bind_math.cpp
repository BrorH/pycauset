#include <array>
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "bindings_common.hpp"
#include "pycauset/math/CausalMatrix.hpp"
#include "pycauset/math/BinaryFunctions.hpp"
#include "pycauset/math/ElementwiseMath.hpp"
#include "pycauset/math/Gather.hpp"
#include "scalar_args.hpp"

#include <functional>
#include <optional>
#include "pycauset/core/LongRun.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/MatrixFunctions.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "numpy_import.hpp"
#include "operand.hpp"

void bind_math_ops(py::module_& m) {
    // Link matrix of a transitively closed causal matrix (bit kernel, math/CausalMatrix.cpp).
    m.def("_transitive_reduction", watched([](const pycauset::MatrixBase& c) {
        const auto* tri = pycauset::cls::causal(c);
        if (tri == nullptr) {
            throw py::type_error("_transitive_reduction expects a plain causal matrix (TriangularMatrix of dtype 'bool')");
        }
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::transitive_reduction(*tri).release());
    }), py::arg("C").none(false), "Internal: link matrix of a transitively closed causal matrix (bit kernel).");
    m.def("_interval_counts", [](const std::shared_ptr<pycauset::MatrixBase>& c, uint64_t kmax, uint64_t layers) {
        auto r = without_gil([](auto& c, auto kmax, auto layers) {
            const auto* tri = pycauset::cls::causal(c);
            if (tri == nullptr)
                throw py::type_error("_interval_counts expects a plain causal matrix (TriangularMatrix of dtype 'bool')");
            return pycauset::interval_counts(*tri, kmax, layers);
        }, *c, kmax, layers);
        py::array_t<int64_t> counts(static_cast<py::ssize_t>(r.first.size()));
        for (size_t k = 0; k < r.first.size(); ++k) counts.mutable_data()[k] = static_cast<int64_t>(r.first[k]);
        py::list mats;
        for (auto& mat : r.second) mats.append(std::shared_ptr<pycauset::MatrixBase>(mat.release()));
        return py::make_tuple(counts, mats);
    }, py::arg("C").none(false), py::arg("kmax"), py::arg("layers"),
       "Internal: interval abundances up to kmax and the first `layers` layer relations of a causal matrix.");
    m.def("_chain_ranks", [](const std::shared_ptr<pycauset::MatrixBase>& c) {
        const std::vector<uint32_t> r = without_gil([](auto& c) { return pycauset::chain_ranks(c); }, *c);
        py::array_t<int64_t> out(static_cast<py::ssize_t>(r.size()));
        auto* p = out.mutable_data();
        for (size_t k = 0; k < r.size(); ++k) p[k] = r[k];
        return out;
    }, py::arg("C").none(false), "Internal: the length of the longest chain ending at each element (bool causal matrix).");
    m.def("_longest_chain", [](const std::shared_ptr<pycauset::MatrixBase>& c) {
        const std::vector<uint64_t> chain = without_gil([](auto& c) { return pycauset::longest_chain(c); }, *c);
        py::array_t<int64_t> out(static_cast<py::ssize_t>(chain.size()));
        auto* p = out.mutable_data();
        for (size_t k = 0; k < chain.size(); ++k) p[k] = static_cast<int64_t>(chain[k]);
        return out;
    }, py::arg("C").none(false), "Internal: a longest chain of a bool causal matrix, in order.");

    // Element-wise math functions (math/ElementwiseMath.hpp): np.exp(M), pc.exp(M), ...
    m.def("_unary_math", [](const std::shared_ptr<pycauset::MatrixBase>& a, const std::string& name) {
        const auto f = pycauset::math_fn_by_name(name);
        if (!f) throw py::type_error("ufunc '" + name + "' is not supported by PyCauset");
        pycauset_bindings::OperationNamedAsNumpy op(pycauset::math_fn_name(*f));
        auto r = without_gil([](auto& a, auto f) { return pycauset::unary_math(a, f); }, *a, *f);
        return std::shared_ptr<pycauset::MatrixBase>(r.release());
    }, py::arg("a").none(false), py::arg("name"), "Internal: an element-wise math function of a matrix (NumPy's name).");
    m.def("_unary_math", [](const std::shared_ptr<pycauset::VectorBase>& v, const std::string& name) {
        const auto f = pycauset::math_fn_by_name(name);
        if (!f) throw py::type_error("ufunc '" + name + "' is not supported by PyCauset");
        pycauset_bindings::OperationNamedAsNumpy op(pycauset::math_fn_name(*f));
        auto r = without_gil([](auto& v, auto f) {
            return pycauset::as_vector(pycauset::unary_math(*pycauset::as_row_matrix(v), f));
        }, *v, *f);
        return std::shared_ptr<pycauset::VectorBase>(r.release());
    }, py::arg("v").none(false), py::arg("name"), "Internal: an element-wise math function of a vector (NumPy's name).");

    // Element-wise functions of two operands (math/BinaryFunctions.hpp): x // y, np.fmod(x, y), ...
    // An operand is a matrix or a scalar (one of them a matrix): the scalar becomes the 1 x 1
    // operand of NumPy's dtype for it against the matrix. Vectors come as their rows (python side).
    m.def("_binary_function", [](const std::string& name, const py::object& x, const py::object& y) {
        const auto f = pycauset::binary_fn_by_name(name);
        if (!f) throw py::type_error("ufunc '" + name + "' is not supported by PyCauset");
        pycauset_bindings::OperationNamedAsNumpy op(pycauset::binary_fn_name(*f));
        std::shared_ptr<pycauset::MatrixBase> a, b;
        if (py::isinstance<pycauset::MatrixBase>(x)) a = x.cast<std::shared_ptr<pycauset::MatrixBase>>();
        if (py::isinstance<pycauset::MatrixBase>(y)) b = y.cast<std::shared_ptr<pycauset::MatrixBase>>();
        const auto scalar = [&](const py::object& o, const pycauset::MatrixBase& other) {
            const auto s = pycauset_bindings::operand_of(o);  // the one scalar front (operand.hpp)
            if (!s.is_scalar())
                throw py::type_error("unsupported operand of type " + std::string(py::str(o.get_type().attr("__name__"))) +
                                     " for " + name);
            return std::shared_ptr<pycauset::MatrixBase>(pycauset::scalar_operand(other.get_data_type(), s.number(), *f).release());
        };
        if (!a && !b) throw py::type_error(name + ": needs a matrix or vector operand");
        if (!a) a = scalar(x, *b);
        if (!b) b = scalar(y, *a);
        const double work = std::max(static_cast<double>(a->rows()) * static_cast<double>(a->cols()),
                                     static_cast<double>(b->rows()) * static_cast<double>(b->cols()));
        auto r = without_gil(sized(work), [](auto& a, auto& b, auto f) { return pycauset::binary_function(a, b, f); }, *a, *b, *f);
        return std::shared_ptr<pycauset::MatrixBase>(r.release());
    }, py::arg("name"), py::arg("x"), py::arg("y"), "Internal: an element-wise function of two operands (NumPy's name).");
    // Element-wise functions with parameters (math/ElementwiseMath.hpp): np.round(M, d),
    // np.clip(M, lo, hi) with scalar bounds, np.nan_to_num, np.angle. Matrices (vectors as their
    // rows, python side).
    m.def("_elementwise_params", [](const std::string& name, const std::shared_ptr<pycauset::MatrixBase>& a, const py::tuple& p) {
        pycauset_bindings::OperationNamedAsNumpy op(name);
        auto opt_scalar = [&](const py::object& o) -> std::optional<pycauset::ScalarArg> {
            if (o.is_none()) return std::nullopt;
            pycauset::ScalarArg s;
            if (!to_scalar_arg(o, s)) throw py::type_error(name + ": a bound must be a scalar or None");
            return s;
        };
        auto opt_double = [](const py::object& o) -> std::optional<double> {
            if (o.is_none()) return std::nullopt;
            return o.cast<double>();
        };
        std::unique_ptr<pycauset::MatrixBase> r;
        if (name == "round") {
            const int d = p[0].cast<int>();
            r = without_gil([](auto& a, int d) { return pycauset::round_decimals(a, d); }, *a, d);
        } else if (name == "clip") {
            const auto lo = opt_scalar(p[0]), hi = opt_scalar(p[1]);
            r = without_gil([](auto& a, auto& lo, auto& hi) { return pycauset::clip(a, lo, hi); }, *a, lo, hi);
        } else if (name == "nan_to_num") {
            const double nan = p[0].cast<double>();
            const auto posinf = opt_double(p[1]), neginf = opt_double(p[2]);
            r = without_gil([](auto& a, double nan, auto posinf, auto neginf) { return pycauset::nan_to_num(a, nan, posinf, neginf); },
                            *a, nan, posinf, neginf);
        } else if (name == "angle") {
            const bool deg = p[0].cast<bool>();
            r = without_gil([](auto& a, bool deg) { return pycauset::angle(a, deg); }, *a, deg);
        } else {
            throw py::type_error("'" + name + "' is not an element-wise function with parameters");
        }
        return std::shared_ptr<pycauset::MatrixBase>(r.release());
    }, py::arg("name"), py::arg("a").none(false), py::arg("params"), "Internal: round, clip, nan_to_num, angle of a matrix.");
    // Element-wise functions of three operands (math/Select.cpp): np.where(c, x, y) and np.clip
    // with a matrix bound. A scalar operand is the 1 x 1 operand of NumPy's dtype for it against
    // `like` (where's other value operand, or c; clip's a). Vectors come as their rows (python side).
    m.def("_ternary", [](const std::string& name, const py::object& x0, const py::object& x1, const py::object& x2) {
        pycauset_bindings::OperationNamedAsNumpy op(name);
        std::array<py::object, 3> in{x0, x1, x2};
        std::array<std::shared_ptr<pycauset::MatrixBase>, 3> m;
        for (size_t q = 0; q < 3; ++q)
            if (py::isinstance<pycauset::MatrixBase>(in[q])) m[q] = in[q].cast<std::shared_ptr<pycauset::MatrixBase>>();
        const bool where = name == "where";
        if ((!m[0] && !m[1] && !m[2]) || in[0].is_none()) throw py::type_error(name + ": needs a matrix or vector operand");
        std::array<pycauset::ScalarArg, 3> numbers;
        for (size_t q = 0; q < 3; ++q) {
            if (m[q] || (in[q].is_none() && !where)) continue;  // (a bound may be missing)
            const auto s = pycauset_bindings::operand_of(in[q]);
            if (!s.is_scalar())
                throw py::type_error(name + ": unsupported operand of type " + std::string(py::str(in[q].get_type().attr("__name__"))));
            numbers[q] = s.number();
        }
        // The values' dtype together (promotion::common): where's x and y (two plain numbers: c's kind),
        // clip's a and bounds; a plain number is converted once, to it. where's condition is a truth value.
        using pycauset::promotion::Operand;
        const auto value = [&](size_t q) { return m[q] ? Operand(m[q]->get_data_type()) : Operand(numbers[q]); };
        const auto or_a = [&](size_t q) { return value(in[q].is_none() ? 0 : q); };
        const bool plain = where && value(1).number && value(2).number;
        const std::array<Operand, 3> values{value(where && !plain ? 1 : 0), or_a(1), or_a(2)};
        const auto common = pycauset::promotion::common(values, [](size_t) { return true; });  // (the entry asks the values)
        for (size_t q = 0; q < 3; ++q)
            if (!m[q] && !in[q].is_none())
                m[q] = std::shared_ptr<pycauset::MatrixBase>(
                    (where && q == 0 ? pycauset::number_operand(pycauset::promotion::kTruth, numbers[q])
                                     : pycauset::scalar_operand(common, numbers[q])).release());
        double work = 0;
        for (const auto& x : m)
            if (x) work = std::max(work, static_cast<double>(x->rows()) * static_cast<double>(x->cols()));
        std::unique_ptr<pycauset::MatrixBase> r;
        if (name == "where")
            r = without_gil(sized(work), [](auto& c, auto& x, auto& y) { return pycauset::where(c, x, y); }, *m[0], *m[1], *m[2]);
        else if (name == "clip")  // (a bound may be missing)
            r = without_gil(sized(work), [](auto& a, auto* lo, auto* hi) { return pycauset::clip(a, lo, hi); }, *m[0], m[1].get(), m[2].get());
        else throw py::type_error("'" + name + "' is not an element-wise function of three operands");
        return std::shared_ptr<pycauset::MatrixBase>(r.release());
    }, py::arg("name"), py::arg("x0"), py::arg("x1"), py::arg("x2"), "Internal: where(c, x, y) or clip(a, lo, hi) with matrix operands.");
    m.def("_vector_of_row", [](const std::shared_ptr<pycauset::MatrixBase>& m) {
        return std::shared_ptr<pycauset::VectorBase>(pycauset::as_vector(m->view_clone()).release());
    }, py::arg("m"), "Internal: a 1 x n (n x 1) matrix as the vector of its values.");

    // Bind generic math functions exposed as module-level functions
    // (e.g. _native.norm(x))

    m.def("norm", watched([](const pycauset::MatrixBase& m) {
        return pycauset::norm(m);
    }), py::arg("x"), "Compute the Frobenius norm of a matrix");

    m.def("norm", watched([](const pycauset::VectorBase& v) {
        return pycauset::norm(v);
    }), py::arg("x"), "Compute the L2 norm of a vector");

    m.def("qr", [](const pycauset::MatrixBase& a, bool complete) {
        auto [q, r] = without_gil(kCubic, [](auto& a, auto& complete) { return pycauset::qr(a, complete); }, a, complete);
        return py::make_tuple(
            std::shared_ptr<pycauset::MatrixBase>(q.release()),
            std::shared_ptr<pycauset::MatrixBase>(r.release()));
    }, py::arg("a"), py::arg("complete") = false, "QR (NumPy reduced/complete shapes; any dtype, structure, view)");

    m.def("pinv", [](const pycauset::MatrixBase& a) {
        return std::shared_ptr<pycauset::MatrixBase>(without_gil(kCubic, [](auto& a) { return pycauset::pinv(a); }, a).release());
    }, py::arg("a"), "Moore-Penrose pseudoinverse (NumPy's cutoff with rtol=None)");

    // Watched (bindings_common.hpp: Ctrl-C, the progress line; 2-norms and the rank are an SVD).
    // Index results (math/Gather.hpp index_positions): pc.nonzero, pc.argwhere, pc.flatnonzero,
    // pc.where(c). A vector is 1-D (one index vector; argwhere's n x 1), a transposed one its
    // (1, n) row, as its indexing reads it. "count": the number of positions alone.
    const auto index_result = [](const pycauset::MatrixBase& a, bool one_d, const std::string& what) -> py::object {
        using pycauset::IndexForm;
        const IndexForm form = what == "nonzero"       ? IndexForm::Pairs
                               : what == "argwhere"    ? (one_d ? IndexForm::FlatColumn : IndexForm::Argwhere)
                               : what == "flatnonzero" ? IndexForm::Flat
                               : what == "count"       ? IndexForm::Count
                                                       : throw py::value_error("_index_positions: unknown result '" + what + "'");
        auto r = without_gil([](auto& a, auto& form) { return pycauset::index_positions(a, form); }, a, form);
        const auto vec = [](std::unique_ptr<pycauset::VectorBase>& v) { return py::cast(std::shared_ptr<pycauset::VectorBase>(v.release())); };
        switch (form) {
            case IndexForm::Count: return py::int_(r.count);
            case IndexForm::Pairs: return one_d ? py::object(py::make_tuple(vec(r.cols))) : py::object(py::make_tuple(vec(r.rows), vec(r.cols)));
            case IndexForm::Flat: return vec(r.flat);
            default: return py::cast(std::shared_ptr<pycauset::MatrixBase>(r.matrix.release()));
        }
    };
    m.def("_index_positions", [index_result](const pycauset::MatrixBase& a, const std::string& what) {
        return index_result(a, false, what);
    }, py::arg("x"), py::arg("what"),
          "Internal: the non-zero positions of a matrix (pc.nonzero, pc.argwhere, pc.flatnonzero; what='count': their number).");
    m.def("_index_positions", [index_result](const pycauset::VectorBase& v, const std::string& what) {
        const auto row = pycauset::as_row_matrix(v);
        return index_result(*row, true, what);
    }, py::arg("x"), py::arg("what"));
    m.def("_matrix_norm", [](const pycauset::MatrixBase& a, const std::string& ord) {
        return without_gil([](auto& a, auto& ord) { return pycauset::matrix_norm(a, ord); }, a, ord);
    }, py::arg("a"), py::arg("ord"), "NumPy matrix norm of order ord");
    m.def("_vector_norm", [](const pycauset::VectorBase& v, double p) {
        return without_gil([](auto& v, auto& p) { return pycauset::vector_norm(v, p); }, v, p);
    }, py::arg("v"), py::arg("p"), "NumPy vector p-norm");
    m.def("matrix_rank", [](const pycauset::MatrixBase& a, double tol) {
        return without_gil(kCubic, [](auto& a, auto& tol) { return pycauset::matrix_rank(a, tol); }, a, tol);
    }, py::arg("a"), py::arg("tol") = -1.0, "NumPy matrix_rank");
    m.def("_nonnegative_int_power", [](const pycauset::MatrixBase& a, uint64_t e) {
        auto out = without_gil(kCubic, [](auto& a, auto& e) { return pycauset::nonnegative_int_power(a, e); }, a, e);
        return std::shared_ptr<pycauset::MatrixBase>(out.release());
    }, py::arg("a"), py::arg("e"),
       "Internal: matrix_power of a non-negative integer or bool matrix past the 64-bit value bound "
       "(None when the bound fits: matmul squaring is exact then).");

    m.def("_kron", [](const pycauset::MatrixBase& a, const pycauset::MatrixBase& b) {
        // (The work is the n^4 result's elements.)
        const double work = static_cast<double>(a.rows()) * static_cast<double>(a.cols()) *
                            static_cast<double>(b.rows()) * static_cast<double>(b.cols());
        auto out = without_gil(sized(work), [](auto& a, auto& b) { return pycauset::kron(a, b); }, a, b);
        return std::shared_ptr<pycauset::MatrixBase>(out.release());
    }, py::arg("a"), py::arg("b"), "Internal: NumPy's kron of two matrices (pc.kron)");

    m.def("outer", watched([](const pycauset::VectorBase& a, const pycauset::VectorBase& b) {
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::outer_product(a, b).release());
    }), py::arg("a"), py::arg("b"), "Outer product a[i] * b[j] (NumPy's multiply dtype)");

    m.def("cross", watched([](const pycauset::VectorBase& a, const pycauset::VectorBase& b) {
        return std::shared_ptr<pycauset::VectorBase>(pycauset::cross_product(a, b).release());
    }), py::arg("a"), py::arg("b"), "Cross product of two 3-vectors (NumPy's multiply dtype)");

    m.def("lu", [](const pycauset::MatrixBase& a) {
        auto [p, l, u] = without_gil(kCubic, [](auto& a) { return pycauset::lu(a); }, a);
        return py::make_tuple(
            std::shared_ptr<pycauset::VectorBase>(p.release()),
            std::shared_ptr<pycauset::MatrixBase>(l.release()),
            std::shared_ptr<pycauset::MatrixBase>(u.release()));
    }, py::arg("a"), "LU decomposition: (p, L, U) with A = L[p] @ U");

    m.def("svd", [](const pycauset::MatrixBase& a, bool full_matrices, bool compute_uv) {
        auto [u, s, vt] = without_gil(kCubic, [](auto& a, auto& full_matrices, auto& compute_uv) { return pycauset::svd(a, full_matrices, compute_uv); }, a, full_matrices, compute_uv);
        return py::make_tuple(
            std::shared_ptr<pycauset::MatrixBase>(u.release()),
            std::shared_ptr<pycauset::VectorBase>(s.release()),
            std::shared_ptr<pycauset::MatrixBase>(vt.release()));
    }, py::arg("a"), py::arg("full_matrices") = false, py::arg("compute_uv") = true,
       "SVD (NumPy shapes; any dtype, structure, view); compute_uv=False: S only");

    m.def("solve", [](const pycauset::MatrixBase& a, const pycauset::MatrixBase& b) {
        auto out = without_gil(kCubic, [](auto& a, auto& b) { return pycauset::solve(a, b); }, a, b);
        return std::shared_ptr<pycauset::MatrixBase>(out.release());
    }, py::arg("a"), py::arg("b"), "Solve linear system AX=B");
    // b a vector: solved as an n x 1 column over the vector's storage, returned as a vector.
    m.def("solve", [](const pycauset::MatrixBase& a, const pycauset::VectorBase& b) {
        auto col = pycauset::as_row_matrix(b);
        col->set_transposed(true);
        return std::shared_ptr<pycauset::VectorBase>(
            pycauset::as_vector(without_gil(kCubic, [](auto& a, auto& col) { return pycauset::solve(a, col); }, a, *col)).release());
    }, py::arg("a"), py::arg("b"), "Solve linear system Ax=b for a vector b");
    m.def("lu_factor", [](const pycauset::MatrixBase& a) {
        auto [f, piv] = without_gil(kCubic, [](auto& a) { return pycauset::lu_factor(a); }, a);
        return py::make_tuple(std::shared_ptr<pycauset::MatrixBase>(f.release()),
                              std::shared_ptr<pycauset::VectorBase>(piv.release()));
    }, py::arg("a"), "SciPy's lu_factor: (LU, piv), cached with the matrix");
    m.def("lu_solve", [](const pycauset::MatrixBase& lu, const pycauset::VectorBase& piv, const pycauset::MatrixBase& b,
                         int trans) {
        auto out = without_gil([](auto& lu, auto& b, auto& piv, auto& trans) { return pycauset::lu_solve(lu, piv, b, trans); }, lu, b, piv, trans);
        return std::shared_ptr<pycauset::MatrixBase>(out.release());
    }, py::arg("lu"), py::arg("piv"), py::arg("b"), py::arg("trans") = 0, "SciPy's lu_solve");
    m.def("lu_solve", [](const pycauset::MatrixBase& lu, const pycauset::VectorBase& piv, const pycauset::VectorBase& b,
                         int trans) {
        auto col = pycauset::as_row_matrix(b);
        col->set_transposed(true);
        return std::shared_ptr<pycauset::VectorBase>(
            pycauset::as_vector(without_gil([](auto& lu, auto& col, auto& piv, auto& trans) { return pycauset::lu_solve(lu, piv, col, trans); }, lu, *col, piv, trans)).release());
    }, py::arg("lu"), py::arg("piv"), py::arg("b"), py::arg("trans") = 0, "SciPy's lu_solve for a vector b");
    m.def("cho_solve", [](const pycauset::MatrixBase& c, bool lower, const pycauset::MatrixBase& b) {
        auto out = without_gil([](auto& c, auto& b, auto& lower) { return pycauset::cho_solve(c, lower, b); }, c, b, lower);
        return std::shared_ptr<pycauset::MatrixBase>(out.release());
    }, py::arg("c"), py::arg("lower"), py::arg("b"), "SciPy's cho_solve");
    m.def("cho_solve", [](const pycauset::MatrixBase& c, bool lower, const pycauset::VectorBase& b) {
        auto col = pycauset::as_row_matrix(b);
        col->set_transposed(true);
        return std::shared_ptr<pycauset::VectorBase>(
            pycauset::as_vector(without_gil([](auto& c, auto& col, auto& lower) { return pycauset::cho_solve(c, lower, col); }, c, *col, lower)).release());
    }, py::arg("c"), py::arg("lower"), py::arg("b"), "SciPy's cho_solve for a vector b");
    m.def("lstsq", [](const pycauset::MatrixBase& a, const pycauset::MatrixBase& b) {
        return std::shared_ptr<pycauset::MatrixBase>(without_gil(kCubic, [](auto& a, auto& b) { return pycauset::lstsq(a, b); }, a, b).release());
    }, py::arg("a"), py::arg("b"), "Least-squares solution of a x = b (NumPy's lstsq x, ?gelsd)");
    m.def("lstsq", [](const pycauset::MatrixBase& a, const pycauset::VectorBase& b) {
        auto col = pycauset::as_row_matrix(b);
        col->set_transposed(true);
        return std::shared_ptr<pycauset::VectorBase>(
            pycauset::as_vector(without_gil(kCubic, [](auto& a, auto& col) { return pycauset::lstsq(a, col); }, a, *col)).release());
    }, py::arg("a"), py::arg("b"), "Least-squares solution of a x = b for a vector b");

    // Eigen decompositions, the top-k and skew solvers, inv and compute_k.
    using pycauset::MatrixBase;
    using pycauset::VectorBase;
    m.def(
        "cholesky",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil(kCubic, [](auto& a) { return pycauset::cholesky(a); }, *a);
            return std::shared_ptr<MatrixBase>(out.release());
        },
        py::arg("a").none(false));

    m.def(
        "eig",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil(kCubic, [](auto& a) { return pycauset::eig(a); }, *a);
            return std::make_pair(
                std::shared_ptr<VectorBase>(out.first.release()),
                std::shared_ptr<MatrixBase>(out.second.release())
            );
        },
        py::arg("a").none(false));

    m.def(
        "eigvals",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil(kCubic, [](auto& a) { return pycauset::eigvals(a); }, *a);
            return std::shared_ptr<VectorBase>(out.release());
        },
        py::arg("a").none(false));

    m.def(
        "eigh",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil(kCubic, [](auto& a) { return pycauset::eigh(a); }, *a);
            return std::make_pair(
                std::shared_ptr<VectorBase>(out.first.release()),
                std::shared_ptr<MatrixBase>(out.second.release())
            );
        },
        py::arg("a").none(false));

    m.def(
        "eigvalsh",
        [](std::shared_ptr<MatrixBase> a) {
            auto out = without_gil(kCubic, [](auto& a) { return pycauset::eigvalsh(a); }, *a);
            return std::shared_ptr<VectorBase>(out.release());
        },
        py::arg("a").none(false));

    // Internal (tests, benchmarks): the eigensolver's block product a @ x for an n x w float64
    // array x (math/MatVec.cpp): exact=True, each column bit for bit a @ x[:, c]; False,
    // a lazy closure's values rounded to one digit first (the Krylov products).
    m.def(
        "_matrix_block_multiply",
        [](std::shared_ptr<MatrixBase> a, py::array_t<double, py::array::c_style | py::array::forcecast> x, bool exact) {
            if (x.ndim() != 2 || static_cast<uint64_t>(x.shape(0)) != a->rows())
                throw std::invalid_argument("_matrix_block_multiply: x must be n x w");
            const uint64_t n = a->rows(), w = static_cast<uint64_t>(x.shape(1));
            py::array_t<double> y(std::vector<py::ssize_t>{static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(w)});
            const pycauset::core::Plan held = pycauset::scratch_plan<double>(2 * n * w);
            const pycauset::core::PoolScratch<double> xp(n * w), yp(n * w);
            std::copy_n(x.data(), n * w, xp.get());
            const auto sums = exact ? pycauset::BlockSums::Exact : pycauset::BlockSums::OneDigit;
            without_gil([](auto& a, auto& xp, auto& w, auto& yp, auto& sums) { pycauset::matrix_block_multiply(a, xp, w, yp, sums); return 0; }, *a, xp, w, yp, sums);
            std::copy_n(yp.get(), n * w, y.mutable_data());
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
    // Tests and A/B measurements: the route of general top-k input, 0 the plan's, 1 Arnoldi, 2 block.
    m.def("_set_eigen_general_route", [](int r) { return pycauset::set_eigen_general_route(r); }, py::arg("route"));

    m.def(
        "eigvals_arnoldi",
        [](std::shared_ptr<MatrixBase> a, int k, int m, double tol) {
            auto out = without_gil([](auto& a, auto& k, auto& m, auto& tol) { return pycauset::eigvals_arnoldi(a, k, m, tol); }, *a, k, m, tol);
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
            auto wv = without_gil([](auto& a, auto& k, auto& m, auto& tol, auto& vectors, auto& hermitian) { return pycauset::eig_topk(a, k, m, tol, vectors, hermitian); }, *a, k, m, tol, vectors, hermitian);
            py::object v = py::none();
            if (wv.second) v = py::cast(std::shared_ptr<MatrixBase>(wv.second.release()));
            return py::make_tuple(std::shared_ptr<VectorBase>(wv.first.release()), v);
        },
        py::arg("a").none(false), py::arg("k"), py::arg("m"), py::arg("tol"), py::arg("vectors"), py::arg("hermitian"),
        "Internal: the k eigenpairs of largest magnitude (eigh / eig with k).");

    m.def(
        "eigvals_skew",
        [](std::shared_ptr<MatrixBase> a, int k) {
            auto out = without_gil([](auto& a, auto& k) { return pycauset::eigvals_skew(a, k); }, *a, k);
            return std::shared_ptr<VectorBase>(out.release());
        },
        py::arg("a").none(false),
        py::arg("k"));

    m.def(
        "eig_skew",
        [](std::shared_ptr<MatrixBase> a, int k) {
            auto out = without_gil([](auto& a, auto& k) { return pycauset::eig_skew(a, k); }, *a, k);
            return std::make_pair(
                std::shared_ptr<VectorBase>(out.first.release()),
                std::shared_ptr<MatrixBase>(out.second.release())
            );
        },
        py::arg("a").none(false),
        py::arg("k"));

    // The matrix inverse (pycauset.inv). NumPy's `invert` is bitwise NOT, so there is no
    // .invert() / .inverse() method.
    m.def("_inv", [](const MatrixBase& mat) { return std::shared_ptr<MatrixBase>(without_gil(kCubic, [](auto& mat) { return pycauset::inverse(mat); }, mat).release()); },
          py::arg("a").none(false));  // one entry (LinearAlgebra.cpp)

    // Matrix functions (math/MatrixFunctions.cpp): pycauset.expm / sqrtm / logm. _sqrtm returns
    // (value, singular, ill_conditioned); the Python layer warns as scipy does.
    m.def("_expm", [](const MatrixBase& a) { return std::shared_ptr<MatrixBase>(without_gil(kCubic, [](auto& a) { return pycauset::expm(a); }, a).release()); },
          py::arg("a").none(false));
    m.def("_logm", [](const MatrixBase& a) { return std::shared_ptr<MatrixBase>(without_gil(kCubic, [](auto& a) { return pycauset::logm(a); }, a).release()); },
          py::arg("a").none(false));
    m.def(
        "_sqrtm",
        [](const MatrixBase& a) {
            auto r = without_gil(kCubic, [](auto& a) { return pycauset::sqrtm(a); }, a);
            return py::make_tuple(std::shared_ptr<MatrixBase>(r.value.release()), r.singular, r.ill_conditioned);
        },
        py::arg("a").none(false));

    m.def(
        "_compute_k_matrix",
        [](std::shared_ptr<MatrixBase> C, double a) {
            return std::shared_ptr<MatrixBase>(::compute_k_matrix(*C, a).release());
        },
        py::arg("C").none(false),
        py::arg("a").none(false));
}
