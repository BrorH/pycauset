# DType System (Scalar Kinds, Promotion, Overflow)

Box in the engine map: the dtype layer ([[internals/Architecture|Architecture]], section 2; [[internals/engine-map/Element-wise, reductions and shapes|Element-wise, reductions and shapes]]).

This document defines the dtype behavior of PyCauset for both matrices and vectors.

The rules here are **authoritative**: if code behaves differently, the code is wrong and should be changed (or this document must be updated as part of an approved change).

## 1) Scalar model

Every stored element type is described by:

- **kind**: `bit` | `int` | `float`
- **width**:
  - `bit`: width is 1
  - `int`: 8/16/32/64 (signed and unsigned)
  - `float`: 16/32/64
- **flags**:
  - `complex`: supported for float base dtypes only
  - `unsigned`: valid only for `int`

Examples:

- `bit` (aka `bool` in the public Python API)
- `int16`, `int32`, `int64`
- `uint16`, `uint32`, `uint64`
- `float16`, `float32`, `float64`
- `complex64` (a.k.a. `complex64`)
- `complex128` (a.k.a. `complex128`)

### Supported scalar set (current)

- `bit` / `bool`
- `int8`, `int16`, `int32`, `int64`
- `uint8`, `uint16`, `uint32`, `uint64`
- `float16`, `float32`, `float64`
- `complex64`, `complex128`

Complex permutations of non-float dtypes (`complex int*`, `complex bit`) are intentionally unsupported.

### Two tiers: fast and storage

Every dtype above is stored, read, converted, exported and saved, and every operation accepts
it. They differ in how operations compute:

- **Fast tier** (`bit`, `int8`-`int64`, `float32`, `float64`, `complex64`,
  `complex128`): kernels of their own, held to NumPy's speed. `uint8`, `uint16` and
  `uint32` are compute types too, for a result stored in them: an integer operation whose
  exact result fits computes in the result's type (wrapping `+ - *` and casts are exact modulo
  2^bits; `promotion::compute_dtype_for`), so `uint8 A + B` is one pass of byte arithmetic.
- **Storage tier** (`uint8`-`uint64`, `float16`): otherwise an operation converts the
  operand to its compute dtype (`uint8` -> `int16`, `uint16` -> `int32`, `uint32` / `uint64` ->
  `int64`, `float16` -> `float32`; structure kept),
  computes in the fast tier and converts the result back to the dtype the rules below give.
  Results are the same (values, dtypes, classes); only speed differs, by the extra passes.
  `uint64` values or results from 2^63 (which `int64` cannot hold) take exact 64-bit loops
  instead; a result that no 64-bit type holds raises `OverflowError`.

Why: a kernel is compiled per dtype, so the six storage-tier dtypes cost build time and binary
size for combinations causal-set work rarely uses (`Types.hpp`: `is_storage_tier`; `DtypeRules.hpp`:
`compute_dtype`; design in `documentation/dev/design/TIERS.md`). Every family entry computes in it
(`compute_dtype_for`, `rules::compute_dtype`): element-wise and scalar operations, comparisons,
bitwise and binary functions, element-wise math, `where` / `clip`, scans, axis reductions,
`kron`, vector products and the structure checks.

## 2) Fundamental kinds and the “no promote down” rule

PyCauset treats `bit`, `int`, and `float` as **fundamental kinds**.

Rules:

1) PyCauset never **promotes down** across fundamental kinds.
2) If a float participates, the result kind is float.
3) Underpromotion applies **within** a kind, not across kinds, and only between float32 and
   float64: half precision (float16) with a wider float gives the wider one,
   as NumPy does (three digits and a maximum of 65,504 are too little to keep silently).

4) When an integer (or bit) meets a float, the result float must be able to represent
   the integer operand's dtype: bit/int8/uint8 → at least float16, int16/uint16 → at
   least float32, 32/64-bit integers → float64. Otherwise values silently overflow or
   lose precision (e.g. int32 100000 + float16 would be inf).
5) Integer ÷ integer gives at least float32, and float64 when an operand is a 32/64-bit
   integer (`int16 / uint16` is float32, which holds both exactly; `int8 / uint64` is float64,
   as in NumPy: a quotient is a float anyway). A Python `int` divisor or dividend gives float64,
   as in NumPy (`int8 M / 3`, `C / 3`, `(C - C.T) / 2`): the float32 rule is for two
   integer arrays, or a NumPy integer scalar, of 8 / 16 bits.
6) `bool + bool` and `bool - bool` count in int8 (every value is in [-1, 2]), `bool @ bool` in int32 (a causal `C @ C` in the smallest type its count bound
   n - 2 allows, §5.1); `bool * bool` stays bool (a product of 0/1 values), as in NumPy. A
   Python `int` with a bool matrix takes part as int8 and the value bounds widen the result as
   far as it needs (`2 * C` is int8, `300 * C` int16).

Examples:

- `matmul(bit, float64) -> float64`
- `matmul(float32, float64) -> float32` (default underpromotion within float)
- `add(float16, float32) -> float32`, `add(float16, float64) -> float64` (half precision widens, as NumPy)
- `add(int32, float16) -> float64`, `add(int8, float16) -> float16`
- `divide(int32, int32) -> float64`, `divide(int16, int16) -> float32`

This prevents nonsensical outcomes like “compute a float matmul but store the result as bit”.

## 3) Underpromotion (within floats)

When PyCauset underpromotes, it means:

- **compute** happens in the selected smallest dtype, and
- **storage** uses that same dtype.

There is no silent widening of intermediates “for accuracy” in the default path.

Linear algebra is the exception: `solve`, `inv`, `det`, `lstsq`, `svd` and the other LAPACK
operations compute in NumPy's result dtype for them (`promotion::resolve_linalg` in `core/PromotionResolver.hpp`):
integers and bit in float64, float16 / float32 in float32, a float32 with a float64 operand in
float64 (`solve(float32, float64)` is float64, as in NumPy).

That is NumPy's result dtype, not its working precision: NumPy computes all of its linear
algebra in double and rounds single-precision results to single; PyCauset computes
single-precision input in single precision, `eig` / `eigvals` included (twice as fast,
half the memory). Its float32 results are therefore 20 to 1,000 times
further from the exact answer than NumPy's float32 results (n = 300, relative: `eigvalsh` about
8e-7 against 4e-8, `eigvals` 4e-6 against 5e-8, `solve` and `inv` 1e-5 to 3e-5 against 4e-8). Convert to float64 first (`a.astype("float64")`) for
NumPy's digits.

### 3.0) Several operands at once

`where`, `clip`, the joins, a grid and a chain of products (`multi_dot`) take their dtype from all
operands together: `promotion::common(list)`, NumPy's `result_type` under the rule above. The
floats' common dtype comes first, then it is widened to hold each integer on its own, so the order
never matters: int32 with two float32 is float64 (a fold of pairs forgot the integer and gave
float32), and float32 with int16 and uint16 is float32.

A plain Python number has no dtype of its own. It keeps its full value until the dtype of the
computation is known and is converted once, to that: the others' common dtype within its kind;
its truth value for the logical functions and the condition of `where` (`1e-9` is true beside
float16); float64 for `float_power`; for a float function (`hypot`, `copysign`) the float of the
array alone (`copysign(uint16, -1)` is float32).

## 3.1) Underpromotion within integers

PyCauset applies the same ethos to integer widths as to floats: if an operation can be executed and stored in a smaller integer width, PyCauset will not silently widen “for safety”.

This is independent from overflow policy (see below): widening is a dtype/semantics decision; it is not an overflow workaround.

### 3.2) Default integer dtype: int32 (a deliberate difference from NumPy)

Data without a dtype of its own gets **int32** where NumPy picks int64: Python integer
literals (`pycauset.vector([1, 2])`, `pycauset.matrix([ [1, 2] ])`) and the type tokens `int` /
`"int"` (`"uint"` is uint32). Half the memory of int64, values up to 2^31 - 1.

Data that already has a dtype keeps it: a NumPy int64 array imports as int64. PyCauset never
narrows typed input. For smaller storage pass `dtype="int16"` (or `int8`) explicitly. A
*result* is widened when its values could leave NumPy's result dtype: integer arithmetic does
not wrap (§5.1, value bounds).

## 4) Complex numbers

### 4.1 Complex floats

For float32/float64, complex dtypes are first-class numeric types:

- `complex64` (complex float32)
- `complex128` (complex float64)

Where applicable, BLAS-backed complex kernels are used.

There is no half-precision complex dtype, as in NumPy (complex32 was deleted on 2026-12-22).

### 4.2 Complex non-floats (including complex-bit)

Complex permutations of non-float dtypes are a non-goal by design.

- `complex int*` and `complex bit` are not supported.
- Complex support is limited to complex floats.

### 4.3 Promotion with complex operands

The real rules of §2 and §3 apply to the precision, and a complex operand makes the result
complex:

- float / complex with float / complex: the narrower precision of 32 and 64 bits
  (`complex64 + float64 -> complex64`, `complex128 + float32 -> complex64`); NumPy widens
  (`complex128`). Warned (`PyCausetDTypeWarning`). Half precision widens as NumPy does:
  `complex64 + float16 -> complex64`.
- an integer or bool operand raises the floor to the float that holds it (§2.4):
  `complex64 + int16 -> complex64`, `complex64 + int32 -> complex128`,
  `complex128 + int8 -> complex128`.
- a Python complex scalar takes the matrix's precision (NEP 50), except that a float16 matrix
  gives `complex64`, as NumPy has no complex32: `float16 M * 1.5j -> complex64`.

`tests/engine/test_dtype_rules.py` checks these for every pair.

## 5) Overflow

### 5.1 Integer overflow

Overflow behavior depends on the operation class:

- **Elementwise** (`+`, `-`, `*`, `//`, `<<` and `**` between two matrices or vectors, with a scalar, and `-A`): **no wrapping** (value bounds,
  a deliberate divergence from NumPy). The result's possible range, from the
  operands' exact smallest and largest elements (`A.value_bounds`), chooses the dtype: NumPy's
  when the range fits it (the usual case: same dtype as NumPy), otherwise the smallest wider
  integer dtype that holds it. A result that needs a sign gets a signed dtype that also holds
  NumPy's type's range (`uint8 - uint8` with a negative possible is `int16`). Past 64 bits the
  result is computed exactly per element in int64 when its range needs a sign, otherwise in
  uint64 (two int64 matrices whose sum reaches 2^63 give uint64, a 1 x 1 matrix of 2^62 plus itself is
  uint64 2^63), and raises `OverflowError` if an element does not fit. The result keeps the
  class the structure rules give (a `DiagonalMatrix` times a uint64 matrix is a diagonal).
  Unsigned operands whose range needs a sign compute in int64; in an element-wise or scalar
  operation whose range also passes int64, the elements decide: int64 if they fit it, uint64 if all are non-negative
  (`uint64 [2**63 + 1, 0] - [1, 0]` is uint64; it raised). A matrix product keeps the range
  rule. So int8 values up to 100 add into int16 where NumPy wraps; the dtype depends on the
  values, not only the input dtypes. bool + bool counts into int8 (§2, rule 6).
  With a scalar the same rule reads the scalar's value: `int8 A * 3` stays int8 when A's values
  allow (an O(1) factor view), `int8 A + 300` is int16 (NumPy raises for a Python int outside
  the dtype), `-A` of an unsigned matrix with a non-zero element is signed (NumPy wraps).
- **Products** (`matmul`, `@`, `dot`, matrix-vector): the same rule with the product's bound,
  k times the operands' corner products (k the inner dimension): `int8 @ int8` whose entries
  could pass 127 is computed in the bounds-chosen wider dtype (a loose bound may widen more than
  the values need; it never wraps). The kernels accumulate exactly; past 64 bits an element that
  does not fit raises `OverflowError`. `dot` is the 1-D case of matmul. A causal
  matrix product `C @ C` (strict triangles) counts paths, at most n - 2: int8 for n <= 129, int16
  up to 32,769, int32 beyond; other bool @ bool products count in int32 (§2, rule 6).
- **Integer powers** (`matrix_power`): squaring through matmul, each product by the rule above.
  When an intermediate square passes 64 bits, a non-negative integer or bool matrix (a causal
  matrix) is powered again with every intermediate power capped at 2^64 - 1 (only then: it is
  2-3x slower than squaring through the causal kernels)
  (`nonnegative_int_power`, `math/LinearAlgebra.cpp`): exact wherever the result fits, although
  an intermediate power may not (`C^32` of a 70-element chain passes 2^64, `C^68` is at most 68),
  in the smallest dtype holding the result's exact range (no narrower than NumPy's matmul dtype:
  int32 for bool); `OverflowError` where an entry passes int64 (uint64 for unsigned dtypes; an
  entry of exactly 2^64 - 1 counts as past). A matrix with negative entries keeps the squaring,
  which raises when an intermediate power passes 64 bits.

(The sampled int32 matmul overflow estimate, an advisory `PyCausetOverflowRiskWarning`, is gone:
the value bounds decide exactly.)

### 5.2 Float overflow

Float overflow is possible (e.g., float32 can overflow to `inf`). PyCauset follows IEEE-754 semantics (`inf`/`nan`) by default.

Optional “strict” validation (e.g., finiteness checks) can exist, but it is not the default because scanning 100GB+ outputs is expensive.

Single-precision accumulation (a deliberate difference from NumPy): `norm` of a float32 /
complex64 operand and float32 triangular products below n = 128 (the row loop; larger ones and
the other packed classes go through `sgemm`) accumulate in double, then round once. So they are at least as accurate as NumPy's float32 sums, which differ in the
last ulps, and `norm` stays finite where NumPy's float32 square sum overflows
(`norm([3e19, 4e19])` is 5e19, NumPy `inf`). `norm` returns a Python float. Dense float32
products use `sgemm` as NumPy does, and match it; a float32 `dot` is the 1 x n by n x 1 product
(`sgemv`, where NumPy calls `sdot`) and can differ from NumPy's in the last digits.

## 6) Bit is special (scale-first rules)

Bit matrices/vectors are used to store very large binary structures where widening is often infeasible.

A key fact:

- `bit` is **1 bit / element**
- `int32` is **32 bits / element** (32× larger)
- `float64` is **64 bits / element** (64× larger)
- complex variants are **2×** the storage of their base dtype (a real and an imaginary part)

So widening a 100GB bit dataset can easily become multi-terabyte storage.

Because of that, an operation on `bit` operands does one of three things, and the atlas's bool
rows (`tests/atlas`, every operation x structure x view) pin which: **bitwise** (preserves
`bit` and stays bit-packed: `&`, `|`, `^`, `~`, comparisons), **numeric** (non-binary results,
widened to an integer dtype by value bounds: `+`, `-`, `@`, sums), or **refused** (`-C`, as
NumPy's bool negation).

## 7) Signed/unsigned mixing

Unsigned integers are supported (`uint8/16/32/64`). Mixing signed and unsigned operands follows
NumPy: the result is the narrowest signed integer that holds both ranges (`uint32 + int32 ->
int64`, `int8 & uint8 -> int16`). No integer dtype holds a signed range and uint64's: NumPy
then gives `float64`, which silently rounds above 2^53. PyCauset computes `+ - *` and products
exactly instead (value bounds, §5.1): the result is int64 when its possible values fit int64,
otherwise uint64 when they are non-negative, and an element that does not fit the chosen type
raises `OverflowError` (`int8 [-2] - uint64 [2**63 + 5]`). A product (`@`) is computed in
int64 when both operands' values and the result's fit it, otherwise in uint64 when the signed
operand has no negative value (`uint64 [2**63] @ int64 zeros` is uint64 zeros); otherwise no
type holds both and it raises `OverflowError` (convert one first); a product with an
identity has the dtype the same rule gives a dense eye, and where no type holds both it is
still exact, as `*` is, its elements being each one term (`identity(2, int8) @ uint64 [1, 2]`
is int64, `identity(2, int8) @ uint64 [2**63, 1]` uint64). Bitwise operations
raise `TypeError` there, as NumPy does.

## 8) Coverage and enforcement

Which (structure, dtype) pairs exist is decided by one catalogue
(`include/pycauset/core/DTypeDispatch.hpp`, see the Adding Types protocol).
`tests/engine/test_dtype_rules.py` checks the result dtype of every pair of real dtypes for
`+ - * / @` against these rules (NumPy, with the differences above written out), independently
of the promotion resolver. What every operation does on every pair, view and storage mode is
enumerated against NumPy by the operation atlas (`tests/atlas/`, report in
`documentation/dev/atlas/ATLAS.md`); its test fails on any wrong result or regression (a gate before every
commit; CI runs it on Linux). (The hand-maintained support matrix it replaced is removed.)

## 9) Matrix with scalar

A scalar takes part in an operation as an operand of one dtype, and the matrix rules above
decide the result (`promotion::resolve_scalar` in `core/PromotionResolver.cpp`, next to `promotion::resolve`):

- A **NumPy scalar** (`np.float32(1)`, `np.int64(3)`) is an operand of its own dtype (NumPy's
  "strong" scalars). Within-float under-promotion applies to it too: a scalar never widens a
  float matrix except a half-precision one (`float64 M * np.float32(2)` is float32; `float16 M +
  np.float32(1)` is float32, as in NumPy);
  NumPy would widen. Whenever a result is narrower than NumPy's, one `PyCausetDTypeWarning`
  says so. This holds for every operand kind (matrices, vectors, NumPy arrays and scalars,
  matrix-vector products) in either order.
- A **bool** (`True`, `np.True_`) is a bool operand: `B * True` is bool (as `B * B`), `B + True`
  counts in int8 (as `B + B`), `int8 M * True` is int8, as in NumPy.
- A **Python scalar** is weak: an `int` takes the matrix's dtype (int8 with a bool matrix, except
  under a float function, `np.hypot(B, 2)`, where it is NumPy's int64 and the result float64,
  widened by the value bounds as the value needs; one beyond 64 bits is a float, so `float64 M + 2**64` computes and an
  integer matrix raises `OverflowError` for `+ - *`, as NumPy 2; `/` converts the integers to
  float64 first, so `int8 M / 2**64` is float64, as NumPy), a `float` the matrix's float dtype (float64 with an integer matrix), a
  `complex` the complex of the matrix's precision (complex128 with an integer matrix). With a
  float16 matrix it is rounded to half precision first, as NumPy's, under every
  operation but `*` (a factor: Lazy Evaluation's last digit): float16 `[0.1] - 0.1` is 0. A
  factor below the dtype's normal range is rounded under `*` too (float16 `[1] * 1e-7` is
  1.192e-07, NumPy's).
- Division by a Python `int` is float64 (§2.5, as NumPy; `int8 M / np.int8(1)` is float32), and an integer matrix with a NumPy
  scalar whose type no integer holds together with it (`int8 M + np.uint64(1)`) follows §7: the
  exact result in int64 when it fits (here), uint64 when non-negative, else `OverflowError`.
- A Python int that does not fit the matrix's integer dtype widens the result (value bounds,
  §5.1: `int8 M + 300` is int16); NumPy raises `OverflowError` (a float
  function's result has no integer to widen: `np.copysign(uint16 M, -1)` is float32, as NumPy's).

`tests/engine/test_scalar_ops.py` checks every dtype against these rules, and the values
against NumPy.
