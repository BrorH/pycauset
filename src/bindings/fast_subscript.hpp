#pragma once
// Single-element reads and writes, and iteration, without pybind11's call machinery: M[i, j],
// M[i, j] = x, v[i], v[i] = x, `for x in v`.
//
// Through the bound __getitem__ / __setitem__ these took 0.22-0.43 us on Linux and 0.6-1.3 us on
// Windows (NumPy: 0.02-0.07 us); a pybind11 call costs ~0.3-0.45 us on its own (the argument
// tuple, the function_call record, the self caster's type_info lookups). Through the slots:
// 0.025-0.045 us on Linux, at NumPy's speed. Each bound matrix and vector class gets CPython slots
// (bind_matrix.cpp, bind_vector.cpp: `install`) that read the common key in place (a tuple of
// two integers for a matrix, one integer for a vector, an index from CPython's sequence
// iterator), and call the element reader / writer the bound methods call for that key
// (element_get / element_set, vector_element_get / vector_element_set: the one view rule,
// ViewValue.hpp). Everything else goes to the slot CPython made for the bound methods, unchanged:
// every other key, an index out of range or not an integer (the parser raises its error),
// deletion, an instance of another class (a Python subclass) or one pybind11 does not hold in its
// simple layout with its holder made (an instance whose __init__ never ran).
//
// The slots catch every C++ exception and set the Python error as pybind11's dispatcher does: no
// exception leaves a C slot. They run with no pybind11 call frame of their own, so no
// loader_life_support: element_set / vector_element_set convert the value with C-API calls and
// casts that make no temporary objects (py_to_element, element_conversion.hpp). A conversion
// that does (py::cast of a str to std::wstring, an implicit conversion of a registered type)
// would raise "cannot do Python -> C++ conversions which require the creation of temporary
// values" here and not through the bound method: construct a py::detail::loader_life_support in
// the write slot then. (Not constructed today: on MSVC its std::unordered_set allocates, two
// allocations per write.)
//
// Included by bind_matrix.cpp and bind_vector.cpp: everything here is in an anonymous namespace,
// and the per-class state (GenericSlots) is defined in those .cpp files.
#include "bindings_common.hpp"

#include <cstdint>
#include <stdexcept>

namespace pycauset_bindings::fast_subscript {
namespace {

// A class's slots as CPython made them for its bound __getitem__ / __setitem__, and NumPy's
// integer scalar type (numpy.integer), whose instances index as ints.
struct GenericSlots {
    PyTypeObject* type = nullptr;
    binaryfunc get = nullptr;
    objobjargproc set = nullptr;
    ssizeargfunc item = nullptr;  // sq_item: iteration (PySeqIter), where installed
    PyTypeObject* numpy_integer = nullptr;
};

// The C++ object behind `self`, when `self` is an instance of exactly `slots.type` (bound to the
// C++ class B, the pointer pybind11 stores for it: the polymorphic hook in bindings_common.hpp
// stores the pointer of the class it picks) held in pybind11's simple layout with its holder
// made; nullptr otherwise.
template <class B>
B* held_value(PyObject* self, const GenericSlots& slots) noexcept {
    if (Py_TYPE(self) != slots.type) return nullptr;
    auto* inst = reinterpret_cast<py::detail::instance*>(self);
    if (!inst->simple_layout || !inst->simple_holder_constructed) return nullptr;
    return static_cast<B*>(inst->simple_value_holder[0]);
}

enum class Key { Index, Other, Error };

// One index into an axis of length `dim`, for the keys slice_from_object reads as an integer
// without running Python code: an exact int, or one of NumPy's own integer scalars (a static
// type deriving numpy.integer; np.bool_ is not one). Negative counts from the end. Key::Index
// with `out` set; Key::Other for any other key (bools, int subclasses such as IntEnum, Python
// subclasses of NumPy's scalars, 0-d arrays, ...) and for an index out of range or beyond 64 bits:
// the bound method takes the key then, and raises the parser's error; Key::Error with a Python
// error set (NumPy's own __index__ failed: out of memory).
inline Key axis_index(PyObject* o, uint64_t dim, const GenericSlots& slots, uint64_t& out) noexcept {
    int overflow = 0;
    long long idx = 0;
    if (PyLong_CheckExact(o)) {
        idx = PyLong_AsLongLongAndOverflow(o, &overflow);  // an exact int: no error, the flag at most
    } else if (slots.numpy_integer != nullptr && !(Py_TYPE(o)->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
               PyObject_TypeCheck(o, slots.numpy_integer)) {
        PyObject* i = PyNumber_Index(o);  // NumPy's C nb_index
        if (i == nullptr) return Key::Error;
        idx = PyLong_AsLongLongAndOverflow(i, &overflow);
        Py_DECREF(i);
    } else {
        return Key::Other;
    }
    if (overflow != 0) return Key::Other;
    if (idx == -1 && PyErr_Occurred()) return Key::Error;
    if (idx < 0) idx += static_cast<long long>(dim);
    if (idx < 0 || static_cast<unsigned long long>(idx) >= dim) return Key::Other;
    out = static_cast<uint64_t>(idx);
    return Key::Index;
}

// A matrix key of one element: an exact tuple of two indices (axis_index). Key::Other for any
// other key, Key::Error with a Python error set.
inline Key element_key(PyObject* key, uint64_t rows, uint64_t cols, const GenericSlots& slots, uint64_t& i,
                       uint64_t& j) noexcept {
    if (!PyTuple_CheckExact(key) || PyTuple_GET_SIZE(key) != 2) return Key::Other;
    const Key first = axis_index(PyTuple_GET_ITEM(key, 0), rows, slots, i);
    if (first != Key::Index) return first;
    return axis_index(PyTuple_GET_ITEM(key, 1), cols, slots, j);
}

// Sets the Python error for the C++ exception being handled, as pybind11's dispatcher does: an
// error_already_set is restored; anything else goes through the registered translators, the
// module's own first (bindings.cpp), then pybind11's. Call it only inside a catch block.
inline void set_python_error() noexcept {
    try {
        throw;
    } catch (py::error_already_set& e) {
        e.restore();
    } catch (...) {
        if (py::detail::apply_exception_translators(py::detail::get_local_internals().registered_exception_translators)) return;
        if (py::detail::apply_exception_translators(py::detail::get_internals().registered_exception_translators)) return;
        PyErr_SetString(PyExc_SystemError, "Exception escaped from default exception translator!");
    }
}

// Puts `get` / `set` (and `item`, when given) in the slots of `cls`, keeping CPython's in
// `saved`, when the class's __getitem__ / __setitem__ are `getitem` / `setitem` (its base's bound
// methods). A class with methods of its own keeps its slots.
inline void install(GenericSlots& saved, const py::handle& cls, const py::handle& getitem, const py::handle& setitem,
                    binaryfunc get, objobjargproc set, ssizeargfunc item) {
    if (!py::getattr(cls, "__getitem__").is(getitem) || !py::getattr(cls, "__setitem__").is(setitem)) return;
    auto* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    PyMappingMethods* mapping = type->tp_as_mapping;
    PySequenceMethods* sequence = type->tp_as_sequence;
    if (mapping == nullptr || mapping->mp_subscript == nullptr || mapping->mp_ass_subscript == nullptr ||
        (item != nullptr && (sequence == nullptr || sequence->sq_item == nullptr))) {
        throw std::logic_error("a class with __getitem__ and __setitem__ has no mapping or sequence slots");
    }
    const py::object integer = py::module_::import("numpy").attr("integer");
    saved = GenericSlots{type, mapping->mp_subscript, mapping->mp_ass_subscript, item != nullptr ? sequence->sq_item : nullptr,
                         reinterpret_cast<PyTypeObject*>(integer.ptr())};  // a module's type: never freed
    mapping->mp_subscript = get;
    mapping->mp_ass_subscript = set;
    if (item != nullptr) sequence->sq_item = item;
}

}  // namespace
}  // namespace pycauset_bindings::fast_subscript
