"""Fails when code goes around a shared layer in a new place (documentation/dev/design/LAYER_ENFORCEMENT.md §5).

    python tools/check_bypasses.py            # check (CI: run by tools/check_layers.py)
    python tools/check_bypasses.py --update   # lower the counts after moving code onto a layer
    python tools/check_bypasses.py --list COUNT [FILE]   # the places a count finds

One table (RULES) of what going around each layer looks like in the source, one checker, one file of
counts (tools/bypass_ratchet.json, per file). As with check_dispatch.py and check_memory.py: a file
above its count (a new file: above 0) fails, a file below it fails until the count is lowered in the
same PR, so a count only goes down. Raising one in the json is a declared exception and waits for
Bror's sign-off (check_pr_rules.py; SIGNOFF.md). tools/layers.json names the counts of each layer.

A rule says what the bypass is made of (the ingredient a routine needs to do the layer's work itself),
which files are the layer's own (`owners`: not counted), what to call instead, and carries its own
proof: `bypass`, code the rule must count, and `control`, the same thing done through the layer, which
it must not. Both are tried on every run, so a pattern that stops biting fails the check.

What a count is not: a proof that today's uses are wrong (it holds the places that exist, sorted or
not), and a parser (comments and strings are left out; a macro, or a new helper that hides the
ingredient behind another name, is not seen). The stronger lock each layer still wants is its `next`
in tools/layers.json."""

from __future__ import annotations

import ast
import json
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from check_memory import _COMMENT  # (string and character literals, then comments)

ROOT = Path(__file__).resolve().parent.parent
RATCHET = ROOT / "tools" / "bypass_ratchet.json"
Finder = Callable[[str], Iterator[int]]  # code -> the position of each use


@dataclass(frozen=True)
class Rule:
    name: str
    instead: str
    find: Finder
    owners: tuple[str, ...]  # path prefixes, after src/, include/pycauset/ or python/pycauset/
    bypass: tuple[str, ...]
    control: tuple[str, ...]
    python: bool = False


# --- finding, in C++ ---------------------------------------------------------------------------------


def rx(pattern: str) -> Finder:
    compiled = re.compile(pattern, re.M)
    return lambda code: (m.start() for m in compiled.finditer(code))


def closing(code: str, at: int) -> int:
    """The position after the bracket that closes the one at `at`."""
    depth = 0
    for j in range(at, len(code)):
        depth += (code[j] in "([{") - (code[j] in ")]}")
        if depth == 0:
            return j + 1
    return len(code)


# A parameter list's first entry: `const X& a`, `uint64_t n,`: the parenthesis declares a function.
_PARAMETER = re.compile(r"\s*(?:\)|const\s|[\w:]+(?:<[^()]*>)?(?:\s*[&*]+\s*|\s+)\w+\s*[,)=])")


def made(kind: str) -> Finder:
    """An object of class `kind` (a pattern) made with contents: `X x(..)`, `X x{..}`, `X{..}`, `X(..)`,
    `X x;` filled later when the class is a plain struct. A function declaration is not one."""
    start = re.compile(
        rf"\b(?:{kind})(?:\s+\w+)?\s*(?P<open>[({{])|\bmake_(?:unique|shared)<\s*(?:\w+::)*(?:{kind})\s*>\s*"
        rf"(?P<held>\()"
    )

    def find(code: str) -> Iterator[int]:
        for m in start.finditer(code):
            body = code[m.end() : closing(code, m.end() - 1) - 1]
            declares = m.group("open") == "(" and _PARAMETER.match(code, m.end())
            if (
                body.strip()
                and not declares
                and not re.search(
                    r"\b(?:struct|class|explicit)\s+(?:\w+::)*$", code[max(0, m.start() - 40) : m.start()]
                )
            ):
                yield m.start()

    return find


def both(*finders: Finder) -> Finder:
    return lambda code: (p for f in finders for p in f(code))


_DTYPES = "BIT|INT8|INT16|INT32|INT64|UINT8|UINT16|UINT32|UINT64|FLOAT16|FLOAT32|FLOAT64|COMPLEX64|COMPLEX128"


_COMPARED = re.compile(r"(?:==|!=|\bcase)\s*$")
_ELEMENT = r"(?:std::)?(?:bool|float|double|float16_t|u?int\d+_t|complex<\s*(?:float|double)\s*>)"
_DTYPE_SPELT = re.compile(
    rf"\bMatrixTraits<\s*{_ELEMENT}\s*>::data_type\b|\bint_dtype\(\s*(?:true|false)\s*,\s*\d+\s*\)"
    r"|\bfloat_dtype\(\s*\d+\s*,\s*(?:true|false)\s*\)"
)


def dtype_named(code: str) -> Iterator[int]:
    """A dtype written out as a value (a comparison is check_dispatch.py's dtype_tests, a case its switches),
    under its name or as a constant answer of the rulebook (MatrixTraits<double>::data_type, float_dtype(64, false))."""
    spelt = (m.start() for m in _DTYPE_SPELT.finditer(code))
    yield from (p for p in spelt if not _COMPARED.search(code, max(0, p - 80), p))
    for m in re.finditer(rf"\b(?:\w+::)+(?:{_DTYPES})\b|\busing\s+enum\b[^;]*\bDataType\b", code):
        after = code[m.end() : m.end() + 80].lstrip()  # (a comparison may be broken over two lines)
        if not (_COMPARED.search(code, max(0, m.start() - 80), m.start()) or after.startswith(("==", "!="))):
            yield m.start()


_TYPED = r"(?:Dense|Triangular|Symmetric|Diagonal|Identity)(?:Matrix|Vector)<(?:[^<>;(){}]|<[^<>;(){}]*>)*>"


def typed_storage(code: str) -> Iterator[int]:
    """A matrix or vector class made on the stack or by new (make_unique is own_storage's)."""
    return (p for p in made(_TYPED)(code) if not code.startswith("make_", p))


def structure_named(code: str) -> Iterator[int]:
    """A structure class compared or switched on through a variable (beside get_structure() itself it is
    check_dispatch.py's structure_tests)."""
    for m in re.finditer(r"[!=]=\s*(?:\w+::)*Structure::\w+|\bcase\s+(?:\w+::)*Structure::\w+", code):
        if not re.search(r"get_structure\(\)\s*$", code[max(0, m.start() - 40) : m.start()]):
            yield m.start()


def large_sizes(code: str) -> Iterator[int]:
    """A size of 1 MiB to 1 TiB written as one number of whole MiB: 0x10000000 or 268435456."""
    for m in re.finditer(r"(?<![\w.])(0[xX][0-9a-fA-F']+|\d[\d']*)[uUlL]*(?![\w.])", code):
        text = m.group(1).replace("'", "")
        size = int(text, 16 if text[:2] in ("0x", "0X") else 10)
        if 1 << 20 <= size <= 1 << 40 and size % (1 << 20) == 0:
            yield m.start()


# A block whose size grows with the matrix: the size is a product, or a name for one.
_BIG = re.compile(r"[\w)\]]\s*\*\s*[\w(]|\b(?:total|cells|elements|area|nn|bytes)\b")
_BLOCK = re.compile(
    r"\bstd::vector<[^;(){}]*>\s+\w+\s*(?P<v>\()|\bstd::vector<[^;(){}]*>\s*(?P<t>\()|\bnew\s+[\w:<>]+\s*(?P<n>\[)"
    r"|\bmake_(?:unique|shared)(?:_for_overwrite)?<[^;>]*\[\]>\s*(?P<u>\()|\b(?:m|c|re|aligned_)alloc\s*(?P<m>\()"
    r"|\.(?:resize|reserve|assign)\s*(?P<r>\()"
)


# (`n * k)` is a product here, where _PARAMETER would read a pointer.)
_DECLARES = re.compile(
    r"\s*(?:const\s|[\w:]+(?:<[^()]*>)?\s*&+\s*\w+\s*[,)]|(?:std::)?(?:u?int\d+_t|size_t|int|bool|double)\s)"
)


def heap_blocks(code: str) -> Iterator[int]:
    for m in _BLOCK.finditer(code):
        at = m.end() - 1
        if _BIG.search(code[at + 1 : closing(code, at) - 1]) and not _DECLARES.match(code, at + 1):
            yield m.start()


# Cubic work: level-3 BLAS and the LAPACK drivers and factorizations, by their typed routines (Blas.hpp).
_CUBIC = re.compile(
    r"\bblas::(?:gemmt?|symm|hemm|syrk|herk|syr2k|her2k|trmm|trsm|getr[fsi]|gesvx?|gesdd|gesvd|geqrf|orgqr|ungqr"
    r"|ormqr|geevx?|geesx?|gehrd|hseqr|trevc3?|trsyl|trtri|trtrs|potr[fsi]|syevd?|heevd?|syevr|heevr|sytr[fis]"
    r"|hetr[fis]|gels[dsy]?|gebrd|stedc|steqr)\s*[(<]"
)
_WATCHED = re.compile(r"\b(?:blocking|run_watched|run_step_watched)\s*\($")


def unwatched_blas(code: str) -> Iterator[int]:
    """A cubic call that is neither inside a blocking(...) call nor after a BlasTurn of an enclosing block."""
    calls = {m.start() for m in _CUBIC.finditer(code)}
    turns = {m.start() for m in re.finditer(r"\bBlasTurn\s+\w+", code)}
    stack: list[bool] = [False]
    for j, c in enumerate(code):
        if j in turns:
            stack[-1] = True
        if j in calls and not any(stack):
            yield j
        if c in "([{":
            stack.append(c == "(" and bool(_WATCHED.search(code, max(0, j - 24), j + 1)))
        elif c in ")]}" and len(stack) > 1:
            stack.pop()


# --- finding, in Python ------------------------------------------------------------------------------


def _numpy_calls(tree: ast.AST) -> Iterator[tuple[str, ast.Call]]:
    """(function, call) for each call of a NumPy function, under any alias; its submodules as `linalg.inv`."""
    modules, names = {"numpy"}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.asname or a.name for a in node.names if a.name.split(".")[0] == "numpy"}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "numpy":
            sub = (node.module or "").partition(".")[2]
            names |= {a.asname or a.name: f"{sub}.{a.name}".lstrip(".") for a in node.names}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            parts, f = [], node.func
            while isinstance(f, ast.Attribute):
                parts.append(f.attr)
                f = f.value
            if isinstance(f, ast.Name):
                if f.id in modules and parts:
                    yield ".".join(reversed(parts)), node
                elif f.id in names:
                    yield ".".join([names[f.id], *reversed(parts)]), node


def _at(node: ast.AST) -> int:
    return node.lineno  # (a Python finder yields lines)


CONVERSIONS = {
    "asarray",
    "array",
    "asanyarray",
    "ascontiguousarray",
    "asfortranarray",
    "atleast_1d",
    "atleast_2d",
    "fromiter",
    "frombuffer",
    "require",
    "copy",
}
# Asking about an array or a dtype, making a scalar: not computing values.
QUESTIONS = {
    "dtype",
    "ndim",
    "shape",
    "size",
    "iinfo",
    "finfo",
    "errstate",
    "issubdtype",
    "isscalar",
    "bool_",
    "generic",
    "isfortran",
    "may_share_memory",
    "shares_memory",
    "printoptions",
    "get_printoptions",
    "broadcast_shapes",
    "memmap",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
    "intp",
    "longdouble",
    "linalg.LinAlgError",
}


def numpy_conversions(code: str) -> Iterator[int]:
    return (_at(c) for f, c in _numpy_calls(ast.parse(code)) if f in CONVERSIONS)


def numpy_values(code: str) -> Iterator[int]:
    tree = ast.parse(code)
    yield from (_at(c) for f, c in _numpy_calls(tree) if f not in CONVERSIONS | QUESTIONS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
            yield _at(node)


# Ways to NumPy's values without its name: an exported operand, SciPy, a module by its name.
_EXPORTS = {"export_to_numpy", "to_numpy", "__array__", "import_module", "__import__"}


def numpy_by_another_name(code: str) -> Iterator[int]:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "scipy" for a in node.names):
            yield _at(node)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "scipy":
            yield _at(node)
        elif isinstance(node, ast.Call):
            f = node.func
            if (f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else "") in _EXPORTS:
                yield _at(node)


def python_element_loops(code: str) -> Iterator[int]:
    """a[i, j] of two loop variables: an operation written element by element."""
    for loop in ast.walk(ast.parse(code)):
        if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name):
            for inner in ast.walk(loop):
                if inner is not loop and isinstance(inner, ast.For) and isinstance(inner.target, ast.Name):
                    both_names = {loop.target.id, inner.target.id}
                    for x in ast.walk(inner):
                        if isinstance(x, ast.Subscript) and isinstance(x.slice, ast.Tuple):
                            if {e.id for e in x.slice.elts if isinstance(e, ast.Name)} == both_names:
                                yield _at(x)


def python_state(code: str) -> Iterator[int]:
    """A value kept between calls: a cache decorator, a weak dictionary, a module's global rebound."""
    for node in ast.walk(ast.parse(code)):
        name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""
        if name in ("lru_cache", "cache", "cached_property", "WeakKeyDictionary", "WeakValueDictionary") or isinstance(
            node, ast.Global
        ):
            yield _at(node)


def python_containers(code: str) -> Iterator[int]:
    """An empty dict, list or set of a module: something the calls fill."""
    for node in ast.parse(code).body:
        value = getattr(node, "value", None) if isinstance(node, ast.Assign | ast.AnnAssign) else None
        empty = isinstance(value, ast.Dict) and not value.keys or isinstance(value, ast.List) and not value.elts
        call = isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
        made = call and not value.args and not value.keywords
        if empty or made and value.func.id in ("dict", "list", "set"):
            yield _at(node)


def python_destinations(code: str) -> Iterator[int]:
    """A function that writes into its `out` itself (out[...] = x, out.f(x)) and does not hand it on, an
    in-place operator, the engine's destination opened."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef):
            a = node.args
            takes = any(x.arg == "out" for x in (*a.posonlyargs, *a.args, *a.kwonlyargs))
            uses = any(
                isinstance(u, ast.Subscript | ast.Attribute) and isinstance(u.value, ast.Name) and u.value.id == "out"
                for u in ast.walk(node)
            )
            if (takes and uses) or re.fullmatch(
                r"__i(?:add|sub|mul|matmul|truediv|floordiv|mod|pow|and|or|xor|lshift|rshift)__", node.name
            ):
                yield _at(node)
        elif isinstance(node, ast.Attribute) and node.attr in ("_Destination", "_assign"):
            yield _at(node)


# --- the table ---------------------------------------------------------------------------------------

FAMILIES = (
    "math/MapFamily.hpp",
    "math/ZipFamily.hpp",
    "math/ZipEntry.hpp",
    "math/ReduceFamily.hpp",
    "math/ReduceAccumulators.hpp",
    "math/ScanFamily.hpp",
)
READER = ("math/Values.hpp", "math/ViewRead", "math/RawRows.hpp", "math/Access.hpp")
DISPLAY = ("vis.py", "_internal/formatting.py", "_internal/export_guard.py", "_internal/api/plots.py")
_CLASS = r"(?:\w+::)*(?:Dense|Triangular|Symmetric|Diagonal|Identity|Bit\w*|Block)(?:Bit)?(?:Matrix|Vector|Closure)\b"

# src/core and include/pycauset/core hold the memory, I/O and thread layers. Their files are named one by one: a
# routine put into core/ with a cache, a size or a heap block of its own is counted.
CORE_SIZES = (
    "core/BufferPool.cpp",
    "core/Float16.hpp",
    "core/IoLedger.cpp",
    "core/LongRun.cpp",
    "core/MemoryBudget.cpp",
    "core/MemoryBudget.hpp",
    "core/MemoryGovernor.cpp",
    "core/MemoryMapper.cpp",
    "core/MemoryPlan.cpp",
    "core/MemoryPlan.hpp",
    "core/ParallelUtils.cpp",
    "core/ParallelUtils.hpp",
    "core/RangeWriter.cpp",
    "core/RangeWriter.hpp",
    "core/ReadRoute.cpp",
    "core/Stored.hpp",
    "core/StoredRows.cpp",
    "core/StoredRows.hpp",
    "core/WriteBehind.cpp",
)
CORE_STATE = (
    "core/BufferPool.cpp",
    "core/DebugTrace.cpp",
    "core/Destination.cpp",
    "core/IOAccelerator.cpp",
    "core/IoLedger.cpp",
    "core/LongRun.cpp",
    "core/MemoryBudget.cpp",
    "core/MemoryGovernor.cpp",
    "core/MemoryGovernor.hpp",
    "core/MemoryMapper.cpp",
    "core/MemoryMapper.hpp",
    "core/MemoryPlan.cpp",
    "core/ParallelUtils.cpp",
    "core/ParallelUtils.hpp",
    "core/PersistentObject.cpp",
    "core/PersistentObject.hpp",
    "core/ProcessState.cpp",
    "core/RangeWriter.cpp",
    "core/ReadGate.cpp",
    "core/ReadRoute.cpp",
    "core/StorageUtils.cpp",
    "core/WriteBehind.cpp",
)
CORE_BLOCKS = (
    "core/BufferPool.cpp",
    "core/ReadGate.cpp",
)

RULES = (
    # Plans (LAYER_ENFORCEMENT.md §2.4, §4.9)
    Rule(
        "own_plans",
        "make the call's plan with entry_plan (math/EntryPlan.hpp; order::family_plan for the order "
        "layer), not a core::Plan of this file's own",
        made(r"Plan"),
        ("core/MemoryPlan", "math/EntryPlan"),
        (
            "const core::Plan plan(matmul_cost(a, b, c, r));",
            "plan = core::Plan(cost);",
            "auto p = std::make_unique<core::Plan>(cost);",
        ),
        (
            'const core::Plan plan = entry_plan("map", in, bytes);',
            "core::Plan gather_plan(const char* name, int n);",
            "core::Plan plan;",
        ),
    ),
    Rule(
        "own_steps",
        "a band's or a loop's working memory is claimed by the shared walk (access::bands, the families' loops), not "
        "by a step or loop claim of this file's own",
        rx(r"\bPlan::(?:step|loop)\s*\("),
        ("core/", "math/Access.hpp", *FAMILIES),
        ('band.claim = core::Plan::step("mine", 0, kHeld, bytes);',),
        ("access::Bands b = access::bands(L, r0, r1);",),
    ),
    Rule(
        "own_costs",
        "the cost of a call is declared where the plan reads it: extend entry_plan's cost, not a "
        "core::Cost or core::Route written here",
        both(made(r"Cost|Route"), rx(r"\b(?:core::)?(?:Cost|Route)\s+\w+\s*;")),
        ("core/MemoryPlan", "math/EntryPlan"),
        ("core::Cost cost; cost.result_bytes = n;", 'cost.routes[0] = core::Route{"mine", 0, n};'),
        ("core::Cost slab_lu_cost(uint64_t m, uint64_t n);", "const core::Route& r = plan.route();"),
    ),
    Rule(
        "own_storage",
        "a result is made by its family (or pending_result), under the call's plan and with the class "
        "StructureResolver gives, not by this routine",
        rx(rf"\bObjectFactory::create_\w+|\bmake_(?:unique|shared)<\s*(?:const\s+)?{_CLASS}"),
        ("core/ObjectFactory", "matrix/", *FAMILIES),  # (matrix/: a storage class copying itself)
        (
            "auto r = ObjectFactory::create_matrix(n, n, dt, st);",
            "auto r = std::make_unique<TriangularBitMatrix>(n);",
        ),
        ("auto r = map::run(a, f, dt);", "auto p = std::make_shared<ProductRecipe>();"),
    ),
    Rule(
        "typed_storage",
        "a result is made by its family (or pending_result), not as a DenseMatrix<double> on the stack or by new here: "
        "its element type would be its dtype, decided by nobody's rule",
        typed_storage,
        ("core/ObjectFactory", "matrix/", "vector/", *FAMILIES),
        (
            "std::unique_ptr<DenseMatrix<double>> r(new DenseMatrix<double>(a.rows(), a.cols()));",
            "DenseMatrix<double> r(a.rows(), a.cols());",
        ),
        ("auto r = map::run(a, f, dt);", "DenseMatrix<double> coordinates(const Points& p);"),
    ),
    Rule(
        "fixed_sizes",
        "how much memory a pass, panel or band takes is the plan's grant (Plan::working, Plan::step), "
        "not a constant of 1 MiB or more here",
        both(
            large_sizes,
            rx(
                r"\b(?:u?int64_t|size_t)\s*[{(]\s*\d+\s*[})]\s*<<\s*(?:2\d|30)\b|\b\d+[uUlL]*\s*<<\s*(?:2\d|30)\b"
                r"|\b10(?:24|00)\s*\*\s*10(?:24|00)\b"
            ),
        ),
        CORE_SIZES,
        (
            "constexpr uint64_t kPanel = uint64_t{64} << 20;",
            "const size_t band = 16 * 1024 * 1024;",
            "constexpr uint64_t kBand = 0x10000000;",
            "constexpr uint64_t kPanel = 268435456;",
        ),
        ("const uint64_t band = plan.working();", "constexpr uint64_t kTile = 512;", "const double tol = 1.0e-9;"),
    ),
    Rule(
        "os_memory",
        "what memory is free is asked of core/MemoryBudget.hpp, which reads one figure of the OS",
        rx(
            r"\b(?:GlobalMemoryStatusEx|GetPerformanceInfo|GetProcessMemoryInfo|K32GetProcessMemoryInfo|getrusage"
            r"|_SC_(?:AV)?PHYS_PAGES|host_statistics64|QueryWorkingSetEx?)\b|\bsysinfo\s*\("
        ),
        (),
        ("GlobalMemoryStatusEx(&s);",),
        ("const uint64_t room = budget::room();",),
    ),
    # Dtypes and bits
    Rule(
        "dtype_named",
        "a result or compute dtype comes from promotion:: (core/PromotionResolver.hpp) and "
        "bounded_int_dtype (math/ValueBounds.hpp): add the rule there, not a DataType written out here",
        dtype_named,
        (
            "core/PromotionResolver",
            "math/ValueBounds",
            "math/DtypeRules.hpp",
            "core/ScalarUtils.hpp",
            "core/DTypeDispatch.hpp",
            "core/Types.hpp",
            "math/Values.hpp",
            "math/ViewValue.hpp",
            "core/ClassQuestions.hpp",
            # Tables that state which dtype a type has (NumPy's, C++'s), and the storage classes of one dtype.
            "core/MatrixTraits.hpp",
            "bindings/numpy_dtypes.hpp",
            "matrix/BlockMatrix",
            "matrix/DenseBitMatrix",
            "matrix/TriangularBitMatrix",
            "vector/DenseVector",
        ),
        (
            "const DataType r = wide ? DataType::INT64 : a.get_data_type();",
            "using D = DataType; return D::BIT;",
            "const DataType r = MatrixTraits<double>::data_type;",
            "const DataType r = rules::int_dtype(true, 64);",
            "const DataType r = rules::float_dtype(64, false);",
        ),
        (
            "const DataType r = promotion::resolve_float(d);",
            "if (d == DataType::BIT) return;",
            "case DataType::INT8:",
            "return resolve(op, a, b).result_dtype ==\n                       DataType::FLOAT64;",
            "const DataType r = MatrixTraits<T>::data_type;",
            "const DataType r = rules::int_dtype(to_signed, 64);",
        ),
    ),
    Rule(
        "bit_words",
        "bits are packed, unpacked, counted and masked as 64-bit words by the shared bit pieces "
        "(core/BitWords.hpp, math/RawRows.hpp, compute/cpu/Popcount.hpp, the value reader's bit words), not here",
        rx(
            r"\b(?:__builtin_)?popcount(?:ll?|64)?\s*\(|\bcount[lr]_zero\s*\(|\b__builtin_c[tl]z(?:ll?)?\s*\("
            r"|(?:>>\s*6|/\s*64|%\s*64|&\s*63)(?:[uU][lL]{0,2})?(?![\w.])"
            r"|\bstd::(?:vector<bool>|bitset)\b"
        ),
        (
            *READER,
            "core/BitWords",
            "compute/cpu/Popcount",
            *FAMILIES,
            "matrix/TriangularBitMatrix",
            "matrix/DenseBitMatrix",
            "order/Relation.hpp",
            "order/StoredBits",
        ),
        (
            "out[j / 64] |= uint64_t{1} << (j & 63);",
            "n += std::popcount(w[k]);",
            "n += __builtin_popcountll(w[k]);",
            "for (uint64_t k = 0; k < bits / 64u; ++k) f(k);",
        ),
        ("n += popcount_words(w, words);", "values::bit_words(a, r0, r1, out);"),
    ),
    # The operation families
    Rule(
        "own_loops",
        "an operation's loop over the matrix is its family's (map::run, zip::run, reduce::run, scan::run: "
        "Adding Operations.md): write the functor or accumulator, not a parallel loop here",
        rx(
            r"\b(?:ParallelFor|ParallelForRange|ParallelForFew|ParallelBlocks|ParallelBlockMap|ParallelCopy"
            r"|parallel_for_chunks)\s*[(<]|\bThreadPool::instance\b"
        ),
        (*FAMILIES, "core/ParallelUtils", "math/ViewRead", "core/Stored", "core/RangeWriter", "core/PersistentObject"),
        ("ParallelFor(0, n, [&](size_t i) { out[i] = f(x[i]); });",),
        ("return map::run(a, Square{}, dt);",),
    ),
    Rule(
        "element_loops",
        "an operation's values are read and written by its family, a row or a tile at a time, not element by "
        "element (get_element_as_double(i, j) in a loop)",
        rx(r"\b(?:[gs]et_)?element_as_(?:double|complex)\s*\("),
        ("matrix/", "vector/", *FAMILIES, *READER),
        (
            "for (i = 0; i < m; ++i) for (j = 0; j < n; ++j) s += a.get_element_as_double(i, j);",
            "result.set_element_as_double(i, j, v);",
        ),
        ("return reduce::run(a, Sum{});",),
    ),
    Rule(
        "structure_named",
        "the class of a result and the route by class are StructureResolver's, Pattern's and the class questions' "
        "to answer, not a Structure compared here",
        structure_named,
        (
            "core/StructureResolver",
            "math/Pattern",
            "core/DTypeDispatch",
            "core/ClassQuestions",
            "core/Types.hpp",
            "matrix/",
            *FAMILIES,
            *READER,
        ),
        (
            "const auto s = a.get_structure(); if (s == Structure::TRIANGULAR) f(a);",
            "switch (s) { case Structure::DIAGONAL: return 2; default: return 0; }",
        ),
        (
            "const auto rs = structure::resolve_result_structure(f, a, b, dt);",
            "if (a.get_structure() == Structure::DENSE) f(a);",
        ),
    ),
    Rule(
        "view_by_hand",
        "a view's factor and conjugation are applied by the value reader (math/ViewValue.hpp's one definition), "
        "not by get_scalar() and is_conjugated() here",
        rx(r"(?:\.|->)(?:get_scalar|is_conjugated)\s*\("),
        ("math/ViewValue.hpp", "matrix/", "vector/", *FAMILIES, *READER),
        ("z = raw * a.get_scalar();", "return a.is_conjugated() ? std::conj(z) : z;"),
        ("const auto v = view_value(x, k, c);", "values::Reader<double> r(a);"),
    ),
    Rule(
        "own_readers",
        "an operation reads its operand's values through its family, not with a value reader of its own",
        rx(r"\bvalues::Reader\b|\bread_rows\s*[<(]|\bread_diagonal\s*[<(]"),
        (*FAMILIES, *READER),
        ("values::Reader<double> r(a);", "read_rows<float>(a, 0, n, buf);"),
        ("return reduce::run(a, Sum{});",),
    ),
    Rule(
        "own_grids",
        "a block matrix is lowered onto its leaves by block::tilewise / block::matmul (math/BlockOps.hpp)",
        rx(r"\bblock::(?:grid_of|cut|mirrored_tiles)\b|\bBlockMatrix\b|\bget_block\s*\("),
        ("math/BlockOps", "matrix/BlockMatrix", "bindings/bind_block", "core/ClassQuestions.hpp", *READER),
        ("if (const auto* g = block::grid_of(a)) for (auto& t : g->leaves()) f(t);",),
        ("if (auto g = block::tilewise(a, f)) return g;",),
    ),
    # Reading and writing
    Rule(
        "layout_bytes",
        "values are read through values::Reader or io::StoredRows, not from an access::Layout's bytes",
        rx(r"(?:\.|->)stored_row\s*\(|\baccess::layout_of\s*\(|\b(?:L\w?|\w*[lL]ayout_?)\.(?:base|at)\b"),
        (*READER, "core/StoredRows", "core/Stored.", "core/ReadRoute"),
        ("const char* p = L.stored_row(i).ptr;", "const auto L = access::layout_of(m);"),
        ("const auto piece = reader.rows(r0, r1);",),
    ),
    Rule(
        "own_destinations",
        "out= and in-place results are taken by the family (Destination::take in map, zip and scan) "
        "and opened by inplace.into",
        rx(
            r"\bDestination::(?:take|open|Aside)\b|\bDestination\s+\w+\s*[({]"
            r"|<\s*(?:\w+::)*Destination\s*>"
        ),
        ("core/Destination", *FAMILIES),
        ("core::Destination d(*into);", "auto out = core::Destination::take(m, n, dt, st, false, true, in);"),
        ("return map::run(a, f, dt);",),
    ),
    Rule(
        "py_destinations",
        "a function's out= goes to inplace.maybe_into, an in-place operator to inplace.METHODS",
        python_destinations,
        ("_internal/api/inplace.py",),
        ("def f(a, out=None):\n    out[...] = a\n", "class M:\n    def __iadd__(self, x):\n        return self\n"),
        (
            "def f(a, out=None):\n    return maybe_into(out, lambda: g(a), 'f')\n",
            "def f(a, out=None):\n    _unsupported('f', out=out)\n",
        ),
        python=True,
    ),
    # Lazy and derived values
    Rule(
        "lazy_questions",
        "whether an operand is pending is the recipe's and the shared layer's to answer "
        "(pending_result, the recipe views of LinearAlgebra.hpp), not a route picked here",
        rx(r"\bis_pending\s*\(\s*\)|(?:\.|->)recipe\s*\(\s*\)|\bpending_recipe\s*<|\bmaterialized_copy\s*\("),
        ("core/", "math/LinearAlgebraShared.hpp"),
        ("if (mp->is_pending()) return slow(a);", "auto r = mp->recipe();"),
        ('return pending_result(std::move(recipe), st, dt, m, n, false, "lazy", f);',),
    ),
    Rule(
        "dropped_forms",
        "a recipe that is a cheaper form of its values keeps itself when it is computed "
        "(LazyRecipe::realized; order::RelationRecipe is the model), it does not drop it by an empty body",
        rx(r"\brealized\s*\([^)]*\)\s*const[\w\s]*\{\s*\}"),
        (),
        ("void realized(MemoryMapper&) const override {}",),
        (
            "void realized(MemoryMapper& s) const override { keep(s); }",
            "virtual void realized(MemoryMapper&) const = 0;",
        ),
    ),
    Rule(
        "kept_state",
        "a value kept between calls lives in the derived-value cache (math/DerivedCache.hpp), dropped with "
        "every write, not in a static, thread_local, mutable or global variable",
        rx(
            r"^[ \t]*(?:static\s+)?(?:thread_local|mutable)\b(?!\s*\{)"
            r"|^[ \t]*static\s+(?!const\b|constexpr\b|inline\b)[\w:<>, *&]+?\s\w+\s*(?:;|=|\{(?!\n))"
            r"|^(?:inline\s+)?(?!return\b|using\b)[\w:]+(?:<[^;(){}]*>)?[ \t]+g_\w+\s*(?:;|=|\{)"
            r"|^(?:namespace\s*\{\s*)?std::(?:unordered_)?(?:map|set|vector|list|deque)<[^;(){}]*>\s+(?!g_)\w+\s*;"
        ),
        (*CORE_STATE, "math/DerivedCache.hpp"),
        (
            "static std::map<Key, double> cache;",
            "    mutable std::optional<double> norm_;",
            "std::unordered_map<int, int> g_seen;",
            "namespace { std::unordered_map<const void*, double> trace_cache; }",
        ),
        ("static constexpr int kN = 4;", 'return derived_cache::cached_when(true, m, "trace", f);'),
    ),
    Rule(
        "py_kept_state",
        "a value kept between calls lives in the engine's derived-value cache, not in a Python cache or "
        "a rebound global",
        python_state,
        (),
        (
            "@functools.lru_cache\ndef f(a): return a\n",
            "def f():\n    global _seen\n    _seen = 1\n",
        ),
        ("def f(a): return _native.trace(a)\n",),
        python=True,
    ),
    Rule(
        "py_containers",
        "a value kept between calls lives in the engine's derived-value cache, not in a module's own dict, list or set",
        python_containers,
        (),
        ("_seen = {}\ndef f(a):\n    _seen[id(a)] = 1\n", "_seen: set[int] = set()\n"),
        ("NAMES = {'a': 1}\n", "def f():\n    out = []\n    return out\n"),
        python=True,
    ),
    Rule(
        "own_checks",
        "a check of an operand's values (finite, symmetric, nan) goes through the derived-value cache or "
        "the class, so an unchanged operand is not read again",
        rx(
            r"\b(?:has_nan|has_nonfinite|all_finite|check_finite|has_structure|has_exact_structure|causal_input_check)\s*[(<]"
        ),
        ("math/StructureChecks", "math/ScalarOps.hpp", "math/DerivedCache.hpp"),
        ("if (!all_finite(a)) throw std::invalid_argument(e);",),
        ("if (cls::stored_diagonal(a)) return;",),
    ),
    # Running
    Rule(
        "heap_blocks",
        "working memory that grows with the matrix is a core::PoolScratch, charged to the call's plan, "
        "not a heap block",
        heap_blocks,
        CORE_BLOCKS,
        (
            "std::vector<double> w(n * k);",
            "auto p = std::make_unique<double[]>(rows * cols);",
            "auto* p = new T[n * w];",
        ),
        ("std::vector<int> piv(n);", "core::PoolScratch<double> w(n * k);", "std::vector<int> f(const T* a, int n);"),
    ),
    Rule(
        "unwatched_blas",
        "a level-3 BLAS or LAPACK call runs inside cpu::blocking (Ctrl-C, progress, one BLAS caller "
        "at a time) or after a BlasTurn of its block",
        unwatched_blas,
        ("compute/cpu/Blas",),
        ("void f() { blas::gemm(a, b, c); }", "void f() { { BlasTurn t(w); } blas::trsm(a); }"),
        (
            "void f() { cpu::blocking(k, w, [&] { return blas::geev(a); }); }",
            "void f() { BlasTurn t(w); blas::gemm(a); }",
        ),
    ),
    Rule(
        "own_threads",
        "threads come from the one pool (core/ParallelUtils.hpp), not from this routine",
        rx(
            r"\bstd::(?:thread|jthread|async|execution)\b|^\s*#\s*pragma\s+omp\s+(?!simd\b)|\bhardware_concurrency\b"
            r"|\b(?:omp|openblas|mkl)_set_num_threads\b|\bpthread_create\b|\b_beginthreadex?\b|\bCreateThread\b"
        ),
        ("core/ParallelUtils",),
        ("std::thread t(work);", "#pragma omp parallel for", "openblas_set_num_threads(1);"),
        ("#pragma omp simd reduction(+ : s)", "std::this_thread::yield();"),
    ),
    # The order layer
    Rule(
        "order_routes",
        "a family of the order layer reads the relation's rows; a shortcut by representation (lists, a "
        "chart, stored bits) is a capability with a route in the planner (Order Layer.md, Extending it)",
        rx(
            r"(?:\.|->)(?:resident|dominance|sparse|sparse_transposed)\s*\(\s*\)"
            r"|\b(?:cast|as|expect)<\s*(?:const\s+)?(?:order::)?(?:Edges|EmbeddedPoints|StoredBits)\b"
        ),
        ("order/Edges", "order/EmbeddedPoints", "order/StoredBits", "order/Relation.hpp"),
        ("if (const SparseRows* s = m.sparse()) return s->edges();",),
        ("auto rows = m.pass()->rows(0, n, 1);",),
    ),
    # The Python package
    Rule(
        "numpy_conversions",
        "an array-like operand is converted by ops._import_operand",
        numpy_conversions,
        DISPLAY,
        ("import numpy as np\nx = np.asarray(a)\n", "from numpy import array as arr\nx = arr(a)\n"),
        ("x = _import_operand(a)\n",),
        python=True,
    ),
    Rule(
        "numpy_unnamed",
        "values are computed by the engine, not by SciPy, by the methods of an exported array or element by element "
        "in a Python loop",
        both(numpy_by_another_name, python_element_loops),
        DISPLAY,
        (
            "import scipy.linalg as sl\ndef f(a):\n    return sl.expm(a)\n",
            "def f(a):\n    return a.__array__().sum()\n",
            "def f(a):\n    x = export_guard.export_to_numpy(a)\n    return x @ x\n",
            "def f(a):\n    return import_module('numpy').linalg.inv(a)\n",
            "def f(a):\n    for i in range(3):\n        for j in range(3):\n            s += a[i, j]\n",
        ),
        ("def f(a):\n    return _native.trace(a)\n",),
        python=True,
    ),
    Rule(
        "numpy_values",
        "values and dtypes are computed by the engine, not with NumPy behind a PyCauset call",
        numpy_values,
        DISPLAY,
        ("import numpy as _np\nx = _np.linalg.inv(a)\n", "y = x.astype(int)\n"),
        ("import numpy as np\nd = np.dtype('f8')\n", "x = _native.inverse(a)\n"),
        python=True,
    ),
)


# --- counting ----------------------------------------------------------------------------------------


def strip(text: str) -> str:
    """C++ without its comments, its string literals emptied, its lines kept."""
    return _COMMENT.sub(lambda m: '""' if m.group(0)[0] in "\"'" else "\n" * m.group(0).count("\n"), text)


def sources() -> Iterator[tuple[str, str, bool]]:
    """(path, code, python) for each source file of the engine and the package."""
    for top, suffixes in (
        ("src", (".cpp", ".hpp", ".h", ".inc")),
        ("include", (".cpp", ".hpp", ".h", ".inc")),
        ("python/pycauset", (".py",)),
    ):
        for path in sorted((ROOT / top).rglob("*")):
            if path.suffix in suffixes and path.is_file():
                text = path.read_text(encoding="utf-8-sig", errors="replace")
                python = path.suffix == ".py"
                yield path.relative_to(ROOT).as_posix(), text if python else strip(text), python


# Hooks for the tests and the diagnostics: no operation runs through them (as check_memory.py's list).
NO_OPERATION = "src/bindings/bind_diagnostics.cpp"


def owned(rule: Rule, rel: str) -> bool:
    """Whether `rel` is the layer's own file for this rule, or holds no operation."""
    return rel == NO_OPERATION or re.sub(r"^(?:src|include/pycauset|python/pycauset)/", "", rel).startswith(
        rule.owners or ("\0",)
    )


def counts() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {rule.name: {} for rule in RULES}
    for rel, code, python in sources():
        for rule in RULES:
            if rule.python == python and not owned(rule, rel) and (n := sum(1 for _ in rule.find(code))):
                out[rule.name][rel] = n
    return out


def rule_errors() -> list[str]:
    """Each rule counts its planted bypasses and not its controls."""
    out = []
    for rule in RULES:
        code = (lambda s: s) if rule.python else strip
        out += [
            f"{rule.name}: does not count its planted bypass: {s!r}"
            for s in rule.bypass
            if not any(True for _ in rule.find(code(s)))
        ]
        out += [
            f"{rule.name}: counts its control, code that goes through the layer: {s!r}"
            for s in rule.control
            if any(True for _ in rule.find(code(s)))
        ]
        out += [f"{rule.name}: a rule needs a planted bypass and a control"] * (not (rule.bypass and rule.control))
    return out


def errors() -> list[str]:
    out = rule_errors()
    base, now = json.loads(RATCHET.read_text()), counts()
    out += [f"{RATCHET.name}: {key} is not a rule of tools/check_bypasses.py" for key in sorted(set(base) - set(now))]
    for rule in RULES:
        was, files = base.get(rule.name, {}), now[rule.name]
        for f in sorted(set(was) | set(files)):
            n, b = files.get(f, 0), was.get(f, 0)
            if n > b:
                out.append(
                    f"{rule.name}: {f}: {n}, was {b}: {rule.instead}. The places: "
                    f"python tools/check_bypasses.py --list {rule.name} {f}"
                )
            elif n < b:
                out.append(
                    f"{rule.name}: {f}: {n}, was {b}: lower the count in this PR "
                    f"(python tools/check_bypasses.py --update)"
                )
    return out


def main() -> int:
    if "--list" in sys.argv:
        name, *only = sys.argv[sys.argv.index("--list") + 1 :]
        rule = next(r for r in RULES if r.name == name)
        for rel, code, python in sources():
            if rule.python == python and not owned(rule, rel) and (not only or rel in only):
                lines = code.splitlines()
                for at in rule.find(code):
                    no = at if python else code.count("\n", 0, at + len(code[at:]) - len(code[at:].lstrip())) + 1
                    print(f"{rel}:{no}: {lines[no - 1].strip()[:150]}")
        return 0
    if "--update" in sys.argv:
        now = counts()
        RATCHET.write_text(json.dumps(now, indent=2, sort_keys=True) + "\n")
        print("counts:", {k: sum(v.values()) for k, v in now.items()})
        return 0
    found = errors()
    print("\n".join(found) if found else f"bypasses: {len(RULES)} counts, none above its ratchet")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
