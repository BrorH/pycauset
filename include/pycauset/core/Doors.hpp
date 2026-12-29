// Doors: the functions and classes that lead around a shared layer, each marked where it is declared.
//
//     PYCAUSET_DOOR(element) T get(uint64_t i, uint64_t j) const;
//
// The mark is nothing in every normal build. tools/check_doors.py compiles the engine's sources with
// PYCAUSET_LIST_DOORS defined (syntax only), and the compiler then reports every use of every marked name,
// however it is written: through a template, a macro, an alias or a dependent type. Each use outside the
// layer's own files is on the committed list (tools/doors.json) with its reason, or the check fails
// (documentation/dev/design/LAYER_ENFORCEMENT.md §2.6). A new door is marked in the PR that adds it.
//
// An `extern template` of a marked name stands inside #ifndef PYCAUSET_LIST_DOORS: MSVC takes the mark of the
// explicit instantiation, which has none, and reports no use.
#pragma once

#ifdef PYCAUSET_LIST_DOORS
#define PYCAUSET_DOOR(kind) [[deprecated("DOOR " #kind)]]
#else
#define PYCAUSET_DOOR(kind)
#endif
