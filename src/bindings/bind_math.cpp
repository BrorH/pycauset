#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "bindings_common.hpp"
#include "pycauset/math/CausalMatrix.hpp"
#include "pycauset/math/ElementwiseMath.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "numpy_import.hpp"

void bind_math_ops(py::module_& m) {
    // Link matrix of a transitively closed causal matrix (bit kernel, math/CausalMatrix.cpp).
    m.def("_transitive_reduction", [](const std::shared_ptr<pycauset::MatrixBase>& c) {
        const auto* tri = pycauset::cls::as<pycauset::TriangularMatrix<bool>>(*c);
        if (tri == nullptr || tri->has_diagonal() || c->is_transposed() || c->is_subview() ||
            c->get_scalar() != std::complex<double>(1.0, 0.0)) {
            throw py::type_error("_transitive_reduction expects a plain causal matrix (TriangularMatrix of dtype 'bool')");
        }
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::transitive_reduction(*tri).release());
    }, py::arg("C").none(false), "Internal: link matrix of a transitively closed causal matrix (bit kernel).");
    m.def("_interval_counts", [](const std::shared_ptr<pycauset::MatrixBase>& c, uint64_t kmax, uint64_t layers) {
        const auto* tri = pycauset::cls::as<pycauset::TriangularMatrix<bool>>(*c);
        if (tri == nullptr || tri->has_diagonal() || c->is_transposed() || c->is_subview() ||
            c->get_scalar() != std::complex<double>(1.0, 0.0)) {
            throw py::type_error("_interval_counts expects a plain causal matrix (TriangularMatrix of dtype 'bool')");
        }
        auto r = released_and_watched(static_cast<double>(c->rows()) * static_cast<double>(c->cols()),
                                      [&] { return pycauset::interval_counts(*tri, kmax, layers); });
        py::array_t<int64_t> counts(static_cast<py::ssize_t>(r.first.size()));
        for (size_t k = 0; k < r.first.size(); ++k) counts.mutable_data()[k] = static_cast<int64_t>(r.first[k]);
        py::list mats;
        for (auto& mat : r.second) mats.append(std::shared_ptr<pycauset::MatrixBase>(mat.release()));
        return py::make_tuple(counts, mats);
    }, py::arg("C").none(false), py::arg("kmax"), py::arg("layers"),
       "Internal: interval abundances up to kmax and the first `layers` layer relations of a causal matrix.");
    m.def("_chain_ranks", [](const std::shared_ptr<pycauset::MatrixBase>& c) {
        std::vector<uint32_t> r;
        r = released_and_watched(static_cast<double>(c->rows()) * static_cast<double>(c->cols()),
                                 [&] { return pycauset::chain_ranks(*c); });
        py::array_t<int64_t> out(static_cast<py::ssize_t>(r.size()));
        auto* p = out.mutable_data();
        for (size_t k = 0; k < r.size(); ++k) p[k] = r[k];
        return out;
    }, py::arg("C").none(false), "Internal: the length of the longest chain ending at each element (bool causal matrix).");
    m.def("_longest_chain", [](const std::shared_ptr<pycauset::MatrixBase>& c) {
        std::vector<uint64_t> chain;
        chain = released_and_watched(static_cast<double>(c->rows()) * static_cast<double>(c->cols()),
                                     [&] { return pycauset::longest_chain(*c); });
        py::array_t<int64_t> out(static_cast<py::ssize_t>(chain.size()));
        auto* p = out.mutable_data();
        for (size_t k = 0; k < chain.size(); ++k) p[k] = static_cast<int64_t>(chain[k]);
        return out;
    }, py::arg("C").none(false), "Internal: a longest chain of a bool causal matrix, in order.");

    // Element-wise math functions (math/ElementwiseMath.hpp): np.exp(M), pc.exp(M), ...
    m.def("_unary_math", [](const std::shared_ptr<pycauset::MatrixBase>& a, const std::string& name) {
        const auto f = pycauset::math_fn_by_name(name);
        if (!f) throw py::type_error("ufunc '" + name + "' is not supported by PyCauset");
        pycauset::core::OperationName op(pycauset::math_fn_name(*f));
        auto r = released_and_watched(static_cast<double>(a->rows()) * static_cast<double>(a->cols()),
                                      [&] { return pycauset::unary_math(*a, *f); });
        return std::shared_ptr<pycauset::MatrixBase>(r.release());
    }, py::arg("a").none(false), py::arg("name"), "Internal: an element-wise math function of a matrix (NumPy's name).");
    m.def("_unary_math", [](const std::shared_ptr<pycauset::VectorBase>& v, const std::string& name) {
        const auto f = pycauset::math_fn_by_name(name);
        if (!f) throw py::type_error("ufunc '" + name + "' is not supported by PyCauset");
        pycauset::core::OperationName op(pycauset::math_fn_name(*f));
        auto r = released_and_watched(static_cast<double>(v->size()), [&] {
            return pycauset::as_vector(pycauset::unary_math(*pycauset::as_row_matrix(*v), *f), v->is_transposed());
        });
        return std::shared_ptr<pycauset::VectorBase>(r.release());
    }, py::arg("v").none(false), py::arg("name"), "Internal: an element-wise math function of a vector (NumPy's name).");

    // Bind generic math functions exposed as module-level functions
    // (e.g. _native.norm(x))

    m.def("norm", [](const pycauset::MatrixBase& m) {
        return pycauset::norm(m);
    }, py::arg("x"), "Compute the Frobenius norm of a matrix");

    m.def("norm", [](const pycauset::VectorBase& v) {
        return pycauset::norm(v);
    }, py::arg("x"), "Compute the L2 norm of a vector");

    m.def("qr", [](const pycauset::MatrixBase& a, bool complete) {
        auto [q, r] = without_gil({&a}, [&] { return pycauset::qr(a, complete); });
        return py::make_tuple(
            std::shared_ptr<pycauset::MatrixBase>(q.release()),
            std::shared_ptr<pycauset::MatrixBase>(r.release()));
    }, py::arg("a"), py::arg("complete") = false, "QR (NumPy reduced/complete shapes; any dtype, structure, view)");

    m.def("pinv", [](const pycauset::MatrixBase& a) {
        return std::shared_ptr<pycauset::MatrixBase>(without_gil({&a}, [&] { return pycauset::pinv(a); }).release());
    }, py::arg("a"), "Moore-Penrose pseudoinverse (NumPy's cutoff with rtol=None)");

    // Watched (bindings_common.hpp: Ctrl-C, the progress line; 2-norms and the rank are an SVD).
    m.def("_matrix_norm", [](const pycauset::MatrixBase& a, const std::string& ord) {
        return without_gil({&a}, [&] { return pycauset::matrix_norm(a, ord); });
    }, py::arg("a"), py::arg("ord"), "NumPy matrix norm of order ord");
    m.def("_vector_norm", [](const pycauset::VectorBase& v, double p) {
        return without_gil({&v}, [&] { return pycauset::vector_norm(v, p); });
    }, py::arg("v"), py::arg("p"), "NumPy vector p-norm");
    m.def("matrix_rank", [](const pycauset::MatrixBase& a, double tol) {
        return without_gil({&a}, [&] { return pycauset::matrix_rank(a, tol); });
    }, py::arg("a"), py::arg("tol") = -1.0, "NumPy matrix_rank");
    m.def("_nonnegative_int_power", [](const pycauset::MatrixBase& a, uint64_t e) {
        auto out = without_gil({&a}, [&] { return pycauset::nonnegative_int_power(a, e); });
        return std::shared_ptr<pycauset::MatrixBase>(out.release());
    }, py::arg("a"), py::arg("e"),
       "Internal: matrix_power of a non-negative integer or bool matrix past the 64-bit value bound "
       "(None when the bound fits: matmul squaring is exact then).");

    m.def("outer", [](const pycauset::VectorBase& a, const pycauset::VectorBase& b) {
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::outer_product(a, b).release());
    }, py::arg("a"), py::arg("b"), "Outer product a[i] * b[j] (NumPy's multiply dtype)");

    m.def("cross", [](const pycauset::VectorBase& a, const pycauset::VectorBase& b) {
        return std::shared_ptr<pycauset::VectorBase>(pycauset::cross_product(a, b).release());
    }, py::arg("a"), py::arg("b"), "Cross product of two 3-vectors (NumPy's multiply dtype)");

    m.def("lu", [](const pycauset::MatrixBase& a) {
        auto [p, l, u] = without_gil({&a}, [&] { return pycauset::lu(a); });
        return py::make_tuple(
            std::shared_ptr<pycauset::MatrixBase>(p.release()),
            std::shared_ptr<pycauset::MatrixBase>(l.release()),
            std::shared_ptr<pycauset::MatrixBase>(u.release()));
    }, py::arg("a"), "Compute LU decomposition");

    m.def("svd", [](const pycauset::MatrixBase& a, bool full_matrices, bool compute_uv) {
        auto [u, s, vt] = without_gil({&a}, [&] { return pycauset::svd(a, full_matrices, compute_uv); });
        return py::make_tuple(
            std::shared_ptr<pycauset::MatrixBase>(u.release()),
            std::shared_ptr<pycauset::VectorBase>(s.release()),
            std::shared_ptr<pycauset::MatrixBase>(vt.release()));
    }, py::arg("a"), py::arg("full_matrices") = false, py::arg("compute_uv") = true,
       "SVD (NumPy shapes; any dtype, structure, view); compute_uv=False: S only");

    m.def("solve", [](const pycauset::MatrixBase& a, const pycauset::MatrixBase& b) {
        auto out = without_gil({&a, &b}, [&] { return pycauset::solve(a, b); });
        return std::shared_ptr<pycauset::MatrixBase>(out.release());
    }, py::arg("a"), py::arg("b"), "Solve linear system AX=B");
    // b a vector: solved as an n x 1 column over the vector's storage, returned as a vector.
    m.def("solve", [](const pycauset::MatrixBase& a, const pycauset::VectorBase& b) {
        auto col = pycauset::as_row_matrix(b);
        col->set_transposed(true);
        return std::shared_ptr<pycauset::VectorBase>(
            pycauset::as_vector(without_gil({&a, &b}, [&] { return pycauset::solve(a, *col); }), /*transposed=*/false).release());
    }, py::arg("a"), py::arg("b"), "Solve linear system Ax=b for a vector b");
    m.def("lstsq", [](const pycauset::MatrixBase& a, const pycauset::MatrixBase& b) {
        return std::shared_ptr<pycauset::MatrixBase>(without_gil({&a, &b}, [&] { return pycauset::lstsq(a, b); }).release());
    }, py::arg("a"), py::arg("b"), "Least-squares solution of a x = b (NumPy's lstsq x, ?gelsd)");
    m.def("lstsq", [](const pycauset::MatrixBase& a, const pycauset::VectorBase& b) {
        auto col = pycauset::as_row_matrix(b);
        col->set_transposed(true);
        return std::shared_ptr<pycauset::VectorBase>(
            pycauset::as_vector(without_gil({&a, &b}, [&] { return pycauset::lstsq(a, *col); }), /*transposed=*/false).release());
    }, py::arg("a"), py::arg("b"), "Least-squares solution of a x = b for a vector b");
}
