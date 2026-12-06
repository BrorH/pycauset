# VERIFY: findings from checks the project's own tests did not make

R1.md queue item 9. One list. Every entry is **fixed** (with its regression test), **open**,
or **accepted** by the maintainer (with the date). Nothing is explained away: a surprise is a
defect in the code or in the docs until one of those three words stands next to it.

Sources: **L** the large-size passes (`tests/atlas/large.py`, `tests/scale/`), **U** the
docs-only user trial (an agent that read only the user-facing docs; scripts in the session's
scratchpad, not kept), **F** the random comparison against NumPy, **M** the maintainer's own
use, **C** the second-round causal-set trial, **T** deliberately broken kernels (does the suite notice).

## What the existing tests did and did not cover (found 2026-12-05)
- The atlas (every operation x dtype x structure x view, "about 70,000 combinations, none
  wrong") compares values on **16 x 16** operands with integers 1..4 and floats in eighths.
- The timing pass runs the same cells at n = 1024 / 384 and **never compares the values**.
- `benchmarks/causal.py` (the 42 workload rows) times results and **never compares them**.
- Out-of-core tests run on 64 x 64 and 97 x 53 matrices.
- The speed gate times same-dtype operands at two sizes only.
So nothing compared values at the sizes the project makes its claims for. `tests/atlas/large.py`
and `tests/scale/` now do; they are not in the default gate (minutes) and run before a release.

## Wrong results
| # | Source | What | State |
|---|---|---|---|
| 1 | L, U | **The last element of a large matrix became 0** on import (`pc.matrix(ndarray)`, `pc.vector`), `.copy()`, export and everything built on an internal copy (`A @ A` at n = 1547: ~3,000 wrong values). `ParallelCopy` cut the bytes into one slice a worker and lost `bytes % workers` bytes when `bytes / workers` was a multiple of 64. First sizes: 1547 x 1547 float64 on 9+ threads, 3001 x 3001 complex128 on 20. Found independently by the large-size test and by the user trial within the same hour; in the engine since the threaded copy was written, so also in every earlier timing and benchmark run at such sizes. | fixed: `test_a_large_copy_on_several_threads_keeps_its_last_bytes` |
| 2 | U | `pc.det` gave **nan** where the determinant is finite or +-inf (`diag(1e200, 1e200, 1e-200, 1e-200, 3)`: nan, NumPy 3.0; any random matrix from n ~ 400: nan, NumPy -inf): the running product of pivots left double range. `slogdet` was right. | fixed: `test_det_beyond_double_range_is_not_nan` |
| 3 | U | `synthetic.poset` **dropped every pair with i >= j or an index out of range, silently**: `poset([(2, 1), (1, 0)])` was three unrelated elements; a cycle was accepted. | fixed (raises ValueError): `test_poset_refuses_pairs_it_cannot_represent` |
| 4 | U | `myrheim_meyer_dimension` **returned a search bound as an estimate**: 8.0 for a set with no relations, 3.0 for a 2D sprinkle with `dmin=3`, 5.0 for `dmin=5, dmax=2`. | fixed (raises ValueError): `test_dimension_estimate_never_returns_a_search_bound` |
| 18 | F | **A bit matrix after NOT, times its own transpose, counts the row padding**: `N = ~pc.matrix(zeros((2, 7), bool)); N @ N.T` is 455 where 7 is right (n + 448 for n <= 64); also after `bitwise_nand / nor / xnor`, and for `~C` of a causal matrix. Needs the same object on both sides. `fuzz/r21` | fixed (the NOT and fill masked only the row's last word; a row is padded to 64 bytes): `test_bit_matrix_padding_stays_zero_after_not_and_fill` |
| 19 | F | `v[:] = [2**64 - 1, 2**63 + 5, 7]` on a uint64 vector stores 2**63 for the first two, silently (scalar writes, ndarray right-hand sides and matrix rows are right). `fuzz/r13` | fixed (the list went through `np.asarray`, float64): `test_slice_assignment_from_a_list_keeps_large_uint64_values` |
| 20 | F | `pc.norm` of a float32 / complex64 operand with 32 or more elements overflows to inf where the norm is representable (3e19, 4e19: inf, not 5e19); the DType System page promises this example stays finite. `fuzz/r23` | fixed; also wrong for small values (1,000 values of 1e-25: a tenth of the norm): OpenBLAS's `dsdot` multiplies in single precision. `test_single_precision_norm_is_computed_in_double` |
| 21 | F | float16 / complex_float16 structured matrix `@` a 32 / 64-bit integer vector: the result is float64 with values computed in single precision (16777216 where 16777217 is right; the dense float16 class and the float32 structured class are right). `fuzz/r09` | fixed (the half-precision matvec declines unless the result is half precision): `test_half_structured_matrix_times_a_wide_vector_is_computed_in_double` |
| 22 | F | `AntiSymmetricMatrix` accepts the dtype's most negative integer (-128 in int8), whose mirror does not exist: export shows -128 on both sides, `A - 1` treats the mirror as +128, `A.max()` is 0. Should raise OverflowError on the write. `fuzz/r12` | fixed for element writes and for `pc.antisymmetric` / packing (OverflowError): `test_antisymmetric_refuses_the_value_without_a_negative`, `test_antisymmetric_constructor_refuses_the_value_without_a_negative`. open (niche): a cast that wraps into it, `pc.antisymmetric(int16 [[0, -128], [128, 0]]).astype(int8)`, still gives an AntiSymmetricMatrix holding -128 (values equal NumPy's) |
| 23 | F | Structural zeros of an inf / nan-scaled structured view read as **nan** through `I[1]`, `I[:, 0]`, slices and iteration, and as 0 through export and `I[1, 0]` (the class pages: 0 "whichever way it is read"). `fuzz/r22` | fixed (rows, columns, slices and iteration read the class's own element value; the scaled causal matrix's empty triangle is a structural zero): `test_rows_columns_and_slices_of_scaled_structured_views_read_structural_zeros_as_zero`, `test_a_scaled_causal_matrix_reads_its_empty_triangle_as_zero_under_an_infinite_factor` |
| 24 | F | A write into a scaled view of a Hermitian / skew-Hermitian matrix with an infinite element raises, **and the view has then lost its factor** (its values changed though the write failed); pickling the view raises too. `fuzz/r08` | fixed (a refused write changes nothing: every value is checked before any is written): `test_a_refused_write_into_a_scaled_view_leaves_the_view_unchanged`. 24b (the inf diagonal's imaginary part): decided by the maintainer 2026-12-05, see below |
| 25 | F | `>`, `<`, `>=`, `<=` on complex elements with a nan imaginary part give True where NumPy gives False. `fuzz/r06` | fixed (an ordering comparison with a nan imaginary part is False, as NumPy): `test_complex_order_with_a_nan_imaginary_part_is_numpys` |
| 26 | L | ~~General eigenvalues of bool and uint32 matrices computed in single precision~~ **Withdrawn (my error).** They are computed in double (`lapack_dtype`). The large pass's test matrices (sparse 0 / 1 plus 3 I) have ill-conditioned eigenvalues: NumPy's own float64 `eigvals(a.T)` differs from `eigvals(a)` by 1e-2 on the uint32 one, and a 1e-15 relative change of the input moves them by 4e-4. The pass needs matrices with well-conditioned eigenvalues there. | not a defect; open (the pass) |

| 40 | C | **BlockMatrix integer arithmetic wraps silently**: a grid's dtype is fixed at construction and results are cast into it (int8 blocks of 100: `B + B` exports -56, `B * B` 16, `B @ B` 32; int32 2**30 * 3 wraps; powers of a block grid of `chain(100).C` wrong from the 8th). Element reads, export and save / load give different answers. `causet/r_block_int8.py`, `r_block_wrap2.py` | fixed (integer leaves keep their wider evaluated dtype; float casts unchanged): `test_block_integer_results_do_not_wrap`. Residual, documented: an integer result's `dtype` is the operands' until the block evaluates (maintainer question 40) |
| 41 | C | **`pc.symmetric` / `pc.hermitian` / `pc.antisymmetric` misread a structured input**: the mirrored half is read as a copy of the stored half. `pc.symmetric(0.5 * (C - C.T))` is accepted and returns a symmetric matrix; `pc.hermitian(0.5j * (C - C.T))` (the Pauli-Jordan matrix) is refused as "not Hermitian". Dense input is right. `causet/r_structured_from_lazy.py` | fixed (the check reads the transpose through the class's own transpose()): `test_structured_constructors_read_the_mirrored_half_of_a_structured_input` |
| 42 | C | **`CausalSet(matrix=M)` accepts any matrix whose non-zero pattern is an order** (`3 * C`, `C + C`, float, dense bool) and computes on the values: `relation_fraction()` 3.0, -1.0; `links()` then raises an internal TypeError. `causet/r_causet_nonbool_matrix.py` | fixed (maintainer 2026-12-05: refuse): `CausalSet(matrix=)` takes a bool PyCauset matrix only, `test_a_causal_set_takes_a_bool_matrix_only` |
| 43 | C | `coordinates(indices)` silently drops out-of-range indices (`[0, 7, 1]` on 5 elements gives 2 rows), truncates floats, takes a bool mask as 0 / 1, refuses negatives with pybind's dump; `coordinates([])` and n = 0 give shape (0,) not (0, d). `causet/r_coordinates_indices.py` | fixed (indices read by the rule past / future use; the result is always (K, d)): `test_coordinates_take_element_indices` |
| 44 | C | `eigvals_arnoldi(C, k)` of the (nilpotent) causal matrix returns "converged" values of modulus 0.09-6.4 where every eigenvalue is 0; on a zero matrix of n >= 3 it raises "TridiagEigen: eigen decomposition failed". `causet/r_arnoldi.py` | fixed (a zero Krylov start restarts or returns exact zeros; triangular, diagonal and identity operands give their diagonal, as eigvals; k / m by operator.index; tol positive and finite): `test_eigvals_arnoldi_zero_triangular_and_argument_checks`. Maintainer questions 44b, 44d below |
| 45 | C | `links()` keeps a pair joined by a 2-chain when the matrix is not transitive (validate=False, or after writes), unlike its documented formula `C & ~(C @ C)`. Low severity: invalid orders only. `causet/r_links_nontransitive.py` | fixed (links() is computed on the bits and raises ValueError for an order that is not transitive; documented): `test_links_of_an_order_that_is_not_transitive_raise` |
| 46 | C | A `.pycauset` file's matrix payload has no checksum: one flipped bit loads without error as a different (usually non-transitive) causal set; `load` does not validate. Metadata flips and truncation are caught. `causet/r_bitflip.py` | fixed (maintainer 2026-12-05: saved files carry a payload checksum, verified on every load by default; `load(path, verify=False)` opts out for files too large to read twice): `test_load_checks_the_payload_against_its_checksum` |
| 47 | C | `pc.save_npy(causet)`, `pc.convert_file("x.pycauset", "x.npy")`, `pc.to_numpy(causet)` and `np.asarray(causet)` write or give a 0-d pickled object array, not the matrix. `causet/t4b.py` | fixed (maintainer 2026-12-05: TypeError pointing to `c.C`): `test_a_causal_set_is_not_exported_as_a_pickled_object` |
## Errors where the call should work
| # | Source | What | State |
|---|---|---|---|
| 5 | U | `pc.hermitian(G @ G.conj().T)` raises "Diagonal of a Hermitian matrix must be real": the off-diagonal check has a tolerance (1e-5), the diagonal's imaginary part must be exactly 0 (here 9e-16, rounding). | fixed (a diagonal real within the tolerance is stored real): `test_hermitian_accepts_a_diagonal_real_within_rounding` |
| 6 | U | Bad arguments accepted silently: `pc.causet(n=2.5)` is n = 2, `n='10'` is 10, `MinkowskiDiamond(2.5)` is 2; `past(50.7)` is 50; `pc.causet(n=10, density=5.0)` ignores density; `is_chain([500])` on 100 elements is True; `transitive_percolation(2, 30)` takes p = 2; `set_num_threads(0)` sets 1; `astype("int32")` of nan / inf gives -2147483648 without a warning. | fixed: the causal set's `n`, `density`, `seed`, `spacetime`, `matrix` and element indices (`test_causal_set_arguments_are_checked_in_words`, and entry 50's tests), `test_minkowski_diamond_takes_an_integer_dimension`, `transitive_percolation` with p = 2 (`test_synthetic_random_orders_take_string_seeds_and_keep_them`), `set_num_threads(0)` (`test_set_num_threads_takes_a_count_of_threads`). open (minor): `astype` of nan / inf to an integer gives NumPy's values (the dtype's minimum) without NumPy's RuntimeWarning |
| 7 | U | Errors that show internals: `pc.causet(n=-5)`, a negative or huge `seed`, `set_num_threads(-2)` print pybind's "incompatible function arguments"; `density=-1`: "lam < 0 or lam is NaN"; `spacetime=4`: an AttributeError; `matrix_power(A, 0.5)`: "unsupported operand type(s) for &"; the transitivity error contains characters a cp1252 Windows console cannot print (UnicodeEncodeError). | fixed: `set_num_threads(-2)` in words (`test_set_num_threads_takes_a_count_of_threads`), `test_matrix_power_takes_an_integer_exponent`, the order errors in ASCII (`test_order_errors_print_on_a_cp1252_console`) |
| 8 | U | `pc.matrix([[2**40, 1]])` raises OverflowError (lists are int32 and do not widen; `pc.asarray` of the same list is int64); `pc.matrix([[None]])` is nan. | open |
| 27 | F | After a write into a lazy integer multiple of a causal matrix (`K = 3 * C; K[0, 1] = 5`), comparisons, `any / all(axis)` and bitwise-with-scalar raise "a bulk-readable operand could not be read". `fuzz/r10` | fixed (one predicate says when a bit view's rows are readable; a written lazy view is read through its written storage): `test_written_lazy_views_of_a_causal_matrix_compare_and_combine` |
| 28 | F | A real dense matrix times inf or nan: `sum(axis)`, `mean(axis)` and `@ vector` raise "dense_gemv: complex factor on real storage". `fuzz/r24` | fixed (a non-finite factor is written out before the matrix-vector kernel): `test_real_matrix_times_inf_sums_along_an_axis_and_multiplies_a_vector`; 28b below |
| 28b | F | `(M * inf) @ B` carried the factor through the product (`s (A @ B)`): inf where NumPy has 0 * inf = nan. | fixed (a non-finite factor is written out at the product's entry, as for matrix-vector): `test_matrix_product_of_a_matrix_times_inf_is_numpys` |
| 29 | F | bool matrix `@` integer vector raises OverflowError when the counts leave the vector's dtype (`ones((2, 3), bool) @ int8 [100, 100, 100]`; a (3, 1) matrix in its place gives int16 [300, 300]). `fuzz/r07` | fixed (the vector is widened to the dtype the sums need; the bit kernel still runs): `test_bit_matrix_times_integer_vector_widens` |
| 30 | F | Assigning an ndarray or a matrix of another dtype into a slice of a float16 / complex_float16 matrix raises "NumPy type info missing for struct pycauset::float16_t". `fuzz/r01` | fixed (half-precision slice writes take other dtypes through NumPy's own rounding): `test_half_precision_slices_take_arrays_and_matrices_of_other_dtypes` |
| 31 | F | bool * bool with broadcasting raises "no element-wise kernel for bool" (equal shapes work). `fuzz/r03` | fixed: `test_bool_times_bool_with_broadcasting` |
| 32 | F | AntiSymmetric * Symmetric of different float dtypes with inf / nan on the symmetric diagonal raises "Diagonal of an antisymmetric matrix must be zero". `fuzz/r11` | fixed (the rows kernel writes +0 on an antisymmetric result's diagonal, as the other kernels do; documented as the structural-zero rule): `test_antisymmetric_times_symmetric_of_two_dtypes_keeps_a_zero_diagonal` |
| 33 | F | `mean(axis)` of int64 values near 2**62 raises OverflowError (NumPy: floats); `mean()` of an empty matrix raises ZeroDivisionError (NumPy: nan). `fuzz/r05` | fixed: `test_mean_of_nothing_and_of_large_integers` |
| 34 | F | An empty integer / bool operand with a Python int outside its dtype raises "zero-size array to reduction operation maximum". `fuzz/r15` | fixed (an empty operand reads no extremes): `test_an_empty_integer_operand_with_an_int_outside_its_dtype` |
| 35 | F | `pc.identity(3, dtype="bool").copy()` is a DiagonalMatrix of int8; pickling a complex_float16 identity gives complex_float32; `copy()` of a view of a structured matrix is sometimes dense although the docs say copy keeps the class. `fuzz/r02`, `r14`, `r17` | fixed (a bool identity copies as bool; the pickled dtype is kept; Keep::Structure packs a structured view's values back into its class in convert, so copy and astype keep it): `test_copy_of_a_bool_identity_and_unit_vector_keeps_bool`, `test_pickled_complex_float16_identity_and_unit_vector_keep_their_dtype`, `test_copy_and_astype_of_a_view_of_a_packed_class_keep_the_class` |
| 36 | F | Small API gaps: no unary `+` on vectors; `pc.materialize(vector)` raises; `M @ v.T` ignores the row orientation; `v.dot(M)` raises; `norm(empty, inf)` raises; `M == None` is False. `fuzz/r17` | fixed: `test_unary_plus_of_a_vector`, `test_materialize_of_a_vector`, `test_matrix_times_a_row_vector_is_numpys_matmul`, `test_vector_dot_a_matrix`, `test_infinity_norm_of_an_empty_vector`. `M == None` stays False (Python's identity answer; maintainer question 36f) |

| 48 | C | `matrix_power` raises OverflowError when an intermediate square passes 2^63 though the result fits (`matrix_power(chain(70).C, 68)`, whose largest entry is 68; k = 70 is the zero matrix); the matmul page says 64 bits, the matrix_power page lists no OverflowError. `causet/r_matrix_power_overflow.py` | fixed (when an intermediate square overflows, a non-negative integer operand is powered again with capped intermediates, exact wherever the result fits; squaring stays first, the capped route is 2-3x slower): `test_matrix_power_exact_when_only_an_intermediate_power_passes_64_bits`. open: operands with negative entries still raise on an intermediate |
| 49 | C | Sprinkling into `MinkowskiDiamond(d)` for d >= 14 takes seconds to forever (rejection sampling from the box; acceptance 4e-9 at d = 20), without a warning or limit; the docs say any d >= 2. `causet/t1_dims2.py` | deferred (maintainer 2026-12-05: high dimensions are not R1); the MinkowskiDiamond page states the practical limit (measured: 1,000 points 0.01 s at d = 8, 1.2 s at 12, 3.6 s at 13) |
| 50 | C | Misleading errors around causal sets (`causet/r_misc_errors.py`): `pc.causet(matrix=ndarray)` says "Must provide either 'n' or 'density'"; `CausalSet(matrix=C3, density=4.0)` compares a Poisson draw with the matrix; a seed given with a matrix is dropped; `pc.causet(..., validate=False)` is refused though causet is "the same as CausalSet"; NumPy integer seeds are refused, `seed=1.0` gives another set than 1; `density=1e12`: "bad allocation", `n=10**7`: "Failed to set end of file"; a CausalSet where a matrix is expected: "expects 2-D input, got 0-D"; `eigvals_arnoldi` takes k = 2.5 and "2", raises for k > n where `eigvals_skew` clamps, reports tol = -1 as "did not converge"; `is_chain([2, 2])` is False, `is_antichain([2, 2])` True; booleans accepted as elements; the export ceiling's advice is wrong for `past` / `future`; plots of an empty set raise IndexError; `set_num_threads(2**40)` accepted. | fixed: `test_a_causal_set_from_an_array_says_what_it_needs`, `test_a_causal_set_from_a_matrix_refuses_a_density`, `test_a_seed_with_a_matrix_is_not_dropped`, `test_causet_takes_validate_as_causal_set_does`, `test_numpy_integer_seeds_are_integers`, `test_a_float_or_bool_seed_is_refused`, `test_a_sprinkle_too_large_for_memory_says_how_large`, `test_a_backing_file_the_disk_cannot_hold_says_so` (Windows), `test_a_causal_set_where_a_matrix_is_expected_says_so`, `test_a_repeated_element_is_one_element`, `test_booleans_are_not_elements`, `test_past_and_future_are_not_held_to_the_export_ceiling`, `test_plots_of_an_empty_set`, `test_set_num_threads_takes_a_count_of_threads` |
| 51 | C | `pycauset.synthetic`: string seeds refused (pc.causet takes them), the seed is not kept, p outside [0, 1] or nan accepted, negative sizes give NumPy's message, `product_order(())` fails, `poset([(True, 2)])` accepted; the generators build dense n x n NumPy arrays (`chain(100_000)` needs 10 GB), undocumented; `transitive_percolation` and `random_dag_order` return identical sets for the same arguments. | fixed (string seeds kept, p a probability, sizes non-negative integers, product_order by coordinates, labels refuse bool, antichain built in the engine): `test_synthetic_random_orders_take_string_seeds_and_keep_them` |
| 52 | C | BlockMatrix gaps: a block grid of NumPy arrays of different sizes gives "cannot reshape"; zero-size blocks refused; `get_block(5, 5)` "list index out of range"; no element assignment; `svd` works but eigh / det / inv / trace / norm / qr / lu / cholesky / pinv / cond / materialize raise; no sum, max, copy, astype, comparisons, len. | fixed although experimental (cheap): `test_a_grid_of_numpy_arrays_is_refused_in_words`, `test_block_indices_out_of_range_name_the_grid`, `test_block_grids_with_empty_blocks`, `test_every_function_refuses_a_block_matrix_alike`; maintainer questions 52a, 52c below |
## Documentation
| # | Source | What | State |
|---|---|---|---|
| 9 | U | README "Debug mode": `pc.zeros(...)` and `A @ A` are shown printing a line; nothing is printed (only `pc.matmul` prints, and its time is of a deferred product). | fixed (the README shows what is printed; checked by running it) |
| 10 | U | The headline examples (`C @ C`, `C + C.T` in README, Quickstart, Examples, User Guide) emit `PyCausetDTypeWarning` and no page says so. | documented in README and Quickstart. open for the maintainer: should the library warn on its own headline operation at all? |
| 11 | U | The Causal Sets guide says a CausalSet holds its seed; there is no `seed` attribute and the repr omits it. | fixed: a `seed` property and the seed in the repr (`test_a_causal_set_tells_its_seed`) |
| 12 | U | User-facing pages point to files a pip user does not have (internals/DType System for the list of differences from NumPy, `review/atlas/TIMING.md`, `tests/...`, `benchmarks/...`, a C++ header). | fixed (docs): the new guide "Differences from NumPy" holds what users need; the pages point to it |
| 13 | U | No guide page for the Pauli-Jordan matrix, the headline workload (goes with the named function, R1.md section 5). | fixed (docs): the new guide "Pauli-Jordan" |
| 14 | U | Not listed anywhere as absent: `abs(M)`, `M**2`, `//`, `%`, `min` / `max` with `axis=`, `std`, `cumsum`, `flatten`, `float(M)` of 1 x 1, `x in M`; no `pc.eye` / `pc.arange` / `pc.array` / random float matrix; `print(vector)` shows no values; what `pc.causet(matrix=...)` accepts; which operations a BlockMatrix lacks. | fixed (docs): "Differences from NumPy", section "What PyCauset does not have (yet)", a workaround per row |
| 15 | U | The Visualization guide's snippets call `.show()` and open browser tabs when run as written (documented; the trial opened six on the maintainer's machine). The doc-snippet test must never display. | fixed: guide snippets run with display and browsers disabled (`test_guide_code_runs`); the Visualization guide writes files |
| 37 | F | `qr`'s doc says "with NumPy's signs": for complex matrices R's diagonal sign differs from NumPy's in ~8% of random cases (Q R = A always holds). `pinv`'s doc names NumPy's default cutoff; NumPy 2.4's default is rcond = 1e-15 and PyCauset uses max(m, n) * eps (the better one): the sentence is wrong. `fuzz/r16`, `r20` | fixed (docs): `qr`'s doc states the sign convention: `test_qr_signs_real_as_numpy_complex_up_to_a_row_sign`, and `pinv`'s cutoff: `test_pinv_cutoff_is_numpys_rtol_none_not_its_default` |

| 53 | C | Docs: the Myrheim-Meyer estimate is called "unbiased"; it has a small positive finite-n bias (d = 4, n = 100: 4.027 +- 0.003 over 6,000 seeds; gone by n = 400), expected from inverting a convex function. `eigvals_skew` / `eig_skew` promise "exact pairs, +i first": pairs agree to 1e-14 and repeated eigenvalues are not paired. A synthetic set reports a spacetime and a density though nothing was sprinkled. `set_num_threads` / `get_num_threads` are missing from `dir(pc)`. | fixed: the estimate's small positive bias stated (53a), the skew eigenvalue pairs (53b, `test_skew_eigenvalues_order_and_pairs`), what a set from a matrix reports (53c), `dir(pycauset)` lists the native names (53d, `test_dir_lists_the_native_names_reached_through_getattr`) |
## Design choices to confirm (documented, surprising to a NumPy user)
| # | Source | What | State |
|---|---|---|---|
| 16 | L, U | float32 with float64 gives **float32** (with a warning), complex64 with float64 complex64, float16 with float32 **float16** (values round to 3 digits and overflow to inf at 65,504). NumPy gives the larger type. | float16 / complex32 with a wider float follow NumPy: done (`test_half_precision_mixed_with_a_wider_float_widens`, DType System §2-4); float32 with float64 stays float32 with its warning: accepted 2026-12-05 |
| 17 | U | `pc.matrix([1, 2, 3])` returns a vector; `pc.causet(100)` is rejected (keyword-only) while `pc.CausalSet(100)` works; `A + [1, 2, 3]` raises though `pc.add` takes lists; `v @ w.T` is an outer product; writing `c.C[i, j] = ...` changes a causal set without checking transitivity; `CausalSet ==` is identity. | done 2026-12-05: `pc.array` (a vector or a matrix by the data's dimension), `pc.matrix` 2-D only, `pc.causet(100)` (`test_matrix_of_existing_objects`, `test_causet_takes_n_positionally`); the rest accepted as documented |

## Speed outside the gate (the user trial's rough timings, 20 threads)
Slower than NumPy: single-element reads and writes 6-13x; fancy indexing `A[idx][:, idx]` 5-20x;
`A.T @ A` at n = 2000 1.6x; `A > B` at n = 200 4.7x; `sum(axis=0)` at n = 200 3.3x; save + load of
a 2 x 2 5.5x; everything at 2 x 2 2-15x (microseconds a call). To be measured properly (item
9(d)) before any is acted on.

## Also to confirm (from the random trial)
| # | Source | What | State |
|---|---|---|---|
| 38 | F | A lazily scaled float16 / float32 view answers differently by route: export rounds factor * element to the dtype, `M[i]`, `max()`, comparisons and wider consumers use the unrounded product (`fuzz/r18`). Python scalars are used exactly where NumPy 2 first rounds them to the array's dtype (`fuzz/r19`; PyCauset's answers are the mathematically right ones). | fixed (maintainer 2026-12-05: consistency first): the view rule rounds a scaled value to the storage's precision (ViewValue.hpp `round_to_storage`), and the paths that applied the factor outside it (a half view's cast, the half row reader, the half scalar kernel) do too: `test_a_scaled_single_precision_view_has_one_value_by_every_route`, `test_a_float16_matrix_times_a_float64_scalar_is_not_rounded_to_float16`. The factor stays the exact Python float (a float32 matrix times a complex scalar computes in complex64, as NumPy) |
| 39 | L | `eigvals` / `eig` of float32 input run in single precision (`sgeev`); NumPy computes every general eigenproblem in double and rounds the result, so its float32 eigenvalues are ~100x closer to the true ones (1e-6 against 1e-4 at n = 256-700). | accepted 2026-12-05: single precision for single-precision input; the eig / eigvals pages and DType System say so: `test_eigvals_of_single_precision_input_is_solved_in_single_precision` |

## The large-size pass (`python -m tests.atlas.large`, 2026-12-05, n = 1030 / 386)
25,386 cells: 16,417 ok, 164 wrong, 1,086 raise as NumPy does, the rest not offered. The 164,
each group examined by hand:
- `det` 120: finding 2 (nan). Re-run on the fixed build: 14 left, all determinants beyond double range where both libraries give inf with an imaginary part whose sign is rounding noise (the sign's 1e-19 imaginary part times inf), or NumPy's float32 det overflows where PyCauset's is finite (4e153). Not defects; open (the pass).
- `eigvals` 6: ill-conditioned test matrices (entry 26, withdrawn). Not a defect; open (the pass).
- `pinv` 23 and `lstsq` 10, all strict triangles: the test matrix has singular values decaying
  smoothly to 1e-13, so its numerical rank depends on the cutoff (PyCauset's Moore-Penrose
  residual 1e-5, NumPy's 5e-4). Not a defect; the pass needs a singular matrix with a clear
  gap there. open (the pass).
- `dot` 5, float16: PyCauset -168.25, NumPy's float16 accumulation -168.2, exact -168.266.
  PyCauset is the closer one. Not a defect; the pass's oracle is too coarse there. open (the pass).

## Unexplained, to reproduce
- The engine suite once showed 70 failures (bulk readers, vector views, copies) while another
  process had exhausted the machine's memory (the random tester, 52 GB committed), and none
  in the next run. The tests may assert RAM placement that changes under memory pressure, or
  the engine may misbehave there. open: run the suite with memory deliberately short.

## Not found
The random trial (about 135,000 programs of 2-6 steps, sizes mostly 0-7 plus block boundaries
up to 1025): no interpreter crash, no hang, no nondeterminism, no operation that modified its
input, no result aliasing its source; 6,000 derived-cache cases and 4,000 structured-write
cases clean. The user trial: every snippet of 17 guides runs; causal-set results (n = 1500)
and Pauli-Jordan spectra (n = 1200) agree with NumPy recomputation.

## Third round: large sizes, every thread count, file-backed (2026-12-05 night, Windows)
~3,000 random programs at n = 200-6000 (ops, structured sweeps over every thread count 1-20,
file-backed, linear algebra, round trips, indexing, lazy, multi-threaded Python): **no wrong
value, no thread-count dependence, no last-element or padding error, file-backed results
identical to RAM.** Reproducers in `verify_repro/large/`.
| # | Source | What | State |
|---|---|---|---|
| 54 | L3 | **A shape whose byte count passes 2^64 is accepted** (`pc.zeros((2**61,))`, `pc.DiagonalMatrix(2**61)`): the size wraps; reads return garbage, `pc.zeros((2**60, 2))[2**20, 0]` segfaults. `large/c01_shape_bytes_wrap.py` | open (crash: core) |
| 55 | L3 | **`close()` then an element read / write / `str()` of a Symmetric, AntiSymmetric or Hermitian matrix crashes the interpreter** (access violation); other classes raise "operation on a closed matrix". `S.T` of a closed one returns an object. `large/c02_closed_symmetric_crash.py` | open (crash: core) |
| 56 | L3 | `eigvals_arnoldi` on a general real matrix sometimes returns eigenvalues that are not the k largest (skips a close pair), no error; the docs promise the k largest. `large/c03_arnoldi_not_largest.py` | open (with 44) |
| 57 | L3 | signed integer with uint64 in a product raises "no integer dtype holds both int8 and uint64" (matvec, dot), though `+`, `*` and matrix @ matrix work; Value Bounds says exact. `large/i03_signed_times_uint64_product.py` | open |
| 58 | L3 | integer results that fit uint64 but not int64 raise OverflowError (`int64 [5, 7] + 2**63`); an int64 dot whose value is between 2^63 and 2^64 raises where `.sum()` gives the exact int. `large/i02_int_uint64_range.py` | open |
| 59 | L3 | **Dense LAPACK 10-27x slower when the thread count is set to 19-20** (20 logical / 10 physical): qr n = 1500 5.6 s (16 threads 0.19 s, NumPy 0.22); eigh, svd, pinv, lstsq, eig too. Default is fine (OpenBLAS on physical cores), but `pc.get_num_threads()` reports 20, so `set_num_threads(get_num_threads())` falls off the cliff. `large/p05_qr_thread_slowdown.py` | open (seconds: in scope) |
| 60 | L3 | exact integer matmul with values from 2^22: a slow path, 7.1 s at n = 1000 (values < 2^21: 0.01 s), no thread gain; int64 n = 1537 52 s. `large/p01_int_matmul_cliff.py` | open (seconds) |
| 61 | L3 | `D @ A`, `A @ D` with a diagonal, n = 4000: 0.47 s vs NumPy's broadcast 0.026 (18x); `A @ identity((n, n+7))` 19x. `large/p04_struct_product_speed.py` | open |
| 62 | L3 | slices with steps or offsets copy slowly: `v[1:]` of 3e7 floats 0.37 s (9x), `A[::-1, ::-1]` 7x, row iteration of a 4000 x 4000 matrix 0.23 s (rows are copies). `large/p02_vector_step_slice_speed.py` | open |
| 63 | L3 | VERIFY 30 also covers a row / column assignment from a same-dtype float16 vector (still raises). | open (with 30) |

## Questions for the maintainer (from the drafted fixes; the conservative choice is applied)
- **22**: `pc.antisymmetric(int8 [[0, -128], [-128, 0]])` passes NumPy's own check (`a == -a.T`
  holds under wrapping), but the class cannot hold -128. Applied: OverflowError, as an element
  write. The alternative is ValueError ("not antisymmetric").
- **36f**: `M == None` is False (Python's identity answer), so `if M == None:` does not build a
  matrix and then raise in `bool()`. NumPy compares elementwise (an all-False array). Applied:
  no change.
- **40**: a block result's integer `dtype` is the one its operands' dtypes give until the block
  evaluates (then the evaluated, possibly wider one); values are always exact. The alternative
  is an exact `dtype` from the start (evaluate when `dtype` is read, or a binding that resolves
  it from the leaves' extremes). Applied: lazy.
- **44b**: `eigvals_arnoldi` on a dense non-normal operand returns backward-stable but possibly
  meaningless values (the docs say so). Add a warning when the operand is not exactly symmetric
  or antisymmetric? Applied: no warning.
- **44d**: `k > n`: `eigvals_arnoldi` raises ValueError, `eigvals_skew` returns `min(k, n)`
  values. Make them agree (which way)? Applied: each keeps its behaviour, documented.
- **52a**: should `pc.matrix` accept a grid of 2-D NumPy arrays as a block grid (a new route)?
  Applied: refused in words ("make each block a PyCauset matrix").
- **52c**: zero-size blocks: applied, allowed in both directions (a grid empty as a whole is
  refused). The alternative refuses empty blocks everywhere.

## Fourth round: random chained operations at new sizes (2026-12-06 night, Linux VM, snapshot 0ec4cde)
22,978 random programs of 3-6 steps (101,662 compared steps) at n = 0-1500 incl. 63/65, 127/129,
255/257, 511/513, 1023/1025, threads 1-4 (changed mid-chain), every core dtype and class, plus
sweeps of lazy products, causal closures, 9,000 stepped slices and large linear algebra: **no
crash, no hang, no input modified, no wrong integer value.** Reproducers and the fuzzer
(`chain.py --seed N`) in `verify_repro/chains/`. New routes to known entries: 34, 35, 36 (`v.T`:
seven more), 38 (about 25 hits), 24b (a principal window), 8 (`pc.diag(list)` of int64 values).
| # | Source | What | State |
|---|---|---|---|
| 64 | F4 | **Complex `X - X.T` with an inf / nan diagonal element gives 0 on the diagonal** (NumPy nan): the packed AntiSymmetricMatrix result writes a zero diagonal where no structural zero exists (real dtypes fall to dense and are right). `f_complex_a_minus_aT_diag.py` | fixed (the structure rule checks a complex diagonal by both parts): `test_complex_x_minus_x_transpose_keeps_a_non_finite_diagonal` |
| 65 | F4 | bool / causal matrix `@` an int64 vector raises OverflowError when a partial sum leaves int64 though the exact result fits (`[0, M, M, -M]`, M = 2^63 - 1; the int8 matrix gives it exactly). `f_accum_overflow.py` | fixed (session 18: a checked int64 pass that overflows is summed again in 128 bits, raising only when a result does not fit; `test_a_bit_matrix_times_int64_is_exact_when_only_a_partial_sum_leaves_int64`) |
| 66 | F4 | `v < M`, `v == M`, `v < ndarray` with a (1, n) right side give shape (n,) (NumPy (1, n)); `M > v` and `v + M` are right. `f_vector_compare_shape.py` | fixed (session 18: a 2-D right side keeps the (1, n) matrix; `test_a_vector_compared_with_a_two_dimensional_operand_is_two_dimensional`) |
| 67 | F4 | **Complex `sum(axis=0)` depends on the thread count** (last bits, from 64 x 64; the page promises the same result for any count; real and full sums are deterministic). `f_complex_sum_axis_threads.py` | fixed by 86 (the axis sum no longer goes through a product) |
| 68 | F4 | `A - A.T` and `pc.antisymmetric(data)` read -0.0 below the diagonal where NumPy has +0.0 (the lower triangle is `-upper`). `f_a_minus_aT_signzero.py` | documented (session 18: tried the mirror 0 - v: +0.0 as NumPy, but it does not commute with a negative factor, so `-(0.5*(C-C.T))` and its materialized copy read different zero signs (test_closures); kept -v, Differences from NumPy says so. All closure readers now share one mirror, `BitClosure::mirrored`) |
| 69 | F4 | `pc.norm(x, 2 / -2 / 'nuc')` of float32 / complex64 runs in single precision; the page says double (rel. errors 5e-8 / 2e-6 / 3e-8). Also: inf in M raises "SVD did not converge", not on the page (NumPy: nan). `f_norm_single.py` | open |
| 70 | F4 | An exactly singular integer matrix: NumPy raises in `inv` / `solve`, PyCauset returns a ~5.6e15 inverse (and the reverse in 17% of 30,000 cases): PyCauset's det matches NumPy's det of `a.T`, so it factors the transpose, not NumPy's LU of `a`. `f_singular_inv.py` | fixed (session 18: solve / inv / det / slogdet factor A itself, column-major, as LAPACK's getrf on NumPy's buffer; `test_an_exactly_singular_matrix_is_factored_as_numpy_factors_it`). Residual, inherent: whether an exactly singular matrix raises depends on rounding; LuFactor's recursive getrf2 rounds differently from OpenBLAS's dgetrf, and on random singular integer matrices NumPy and PyCauset still disagree in ~13% (each raising where the other does not) |
| 71 | F4 | Docs: the divide page says int8 / a scalar gives float32; a Python int divisor gives float64 (`A / np.int8(3)` float32). `f_divide_pyint.py` | open |
| 72 | F4 | A real float (m, 0) `@` (0,) prints OpenBLAS's "On entry to DGEMV parameter number 6 had an illegal value" (result right). `f_gemv_xerbla.py` | fixed (session 18: every gemv's leading dimension and strides at least 1; `test_zero_length_matrix_vector_products_print_nothing`) |
| 73 | F4 | int64 `sum(axis)` past 64 bits raises the documented OverflowError with the message "Integer matmul overflow". `f_sum_axis_msg.py` | open |

## Fifth round: object lifecycle and error paths (2026-12-06 night, Linux VM, snapshot 0ec4cde)
Pickle / copy / deepcopy of 17,772 objects (14 classes, 15 dtypes, 10 views), multiprocessing
fork / spawn / forkserver, save/load of 11,500 cases, 4,410 corrupted files, file-backed
matrices at threshold 1 byte (1,169 random programs), 4,804 bad-argument calls, 106 Ctrl-C runs:
all right except the rows below. Reproducers: `review/verify_repro/lifecycle/` (`m_*.py`).
| # | tag | finding | status |
|---|---|---|---|
| 74 | L1 | Crash: `v @ None`, `v.dot(None)`, `pc.dot(v, None)` segfault for every vector kind (NumPy: TypeError). `m_dot_none.py` | fixed (`.none(false)` on every shared_ptr argument) |
| 75 | L2 | Crash: `pc.eigvals_arnoldi(None, k)` segfaults. `m_arnoldi_none.py` | fixed |
| 76 | L3 | Crash: a ragged nested list index (`v[[0, [1]]]`, `M[[[1, 2], [3]]]`, also in assignment) segfaults (NumPy: ValueError, inhomogeneous shape). `m_ragged_index.py` | fixed (numpy.asarray raises NumPy's error) |
| 77 | L4 | A file-backed matrix is shared with a forked child (MAP_SHARED): the child's writes show in the parent; a RAM matrix is private. Which one a worker gets depends on size. `m_fork_shared.py`, `m_fork_mp.py` | documented (Storage and Memory); a fix (remap file-backed temporaries private in a fork child) is the maintainer's call |
| 78 | L5 | A forked child that exits normally (atexit) deletes the parent's live backing files (Storage and Memory says files of running processes are left alone). `m_fork_unlink.py` | fixed (only the creating process deletes a temporary file) |
| 79 | L6 | `pc.save_npy(M, True)` (any bool / int path) writes into that file descriptor (stdout) and closes it, then raises TypeError; `save_npz(M, False)` the same with fd 0. `m_save_npy_fd.py` | fixed |
| 80 | L7 | `matrix_power(M, nan)` returns None; `matrix_power(vector, 2)` returns v . v; `matrix_power([2.0], 2)` 4.0; `matrix_power(M, np.array([2]))` a result (NumPy: TypeError / LinAlgError). `m_matrix_power.py` | fixed (nan was already refused by 7b) |
| 81 | L8 | `diagonal` offset takes `"1"` and floats (1.7 is 1, -0.5 is 0); 2**70 gives pybind's dump. `m_diag_offset.py` | fixed |
| 82 | L9 | Ctrl-C does not stop svd, lstsq, pinv, qr, eig / eigvals, solve until the LAPACK call ends (svd n = 4000: 16 s after SIGINT); the docs say long calls can be stopped. | docs: the LAPACK exception is stated (Storage and Memory, set_progress) |
| 83 | L10 | Pickling a causal matrix or CausalSet exports a dense bool array: 16x the saved file (n = 20,000: 400 MB against 25 MB). Pickling is not documented. | open (pickle the packed payload instead of the dense export) |
| 84 | L11 | A loaded (mapped) file truncated by another program: SIGBUS on the next read. The load page should say the file must not be truncated or rewritten in place while loaded. `m_trunc_after_load.py` | docs: the load page says so |
| 85 | L12 | Messages: `v & None` names `~`; `M[(0, 1), (1, 2)]` and `M[pc.vector([0, 1])]` refused (NumPy takes tuples and arrays as index arrays); `TriangularMatrix(3, "float64", nan)` takes any truthy object as `has_diagonal`; `set_io_trace` / `last_io_trace` accept anything. | fixed; also found: `v | None`, `v ^ None`, `None & v` of an integer vector returned `~v` (None was the inversion marker) |
| 86 | own | **Complex `sum(axis=)` of a matrix holding inf gives nan + nan i** (NumPy inf + 0i): it was `ones @ a`, whose complex products give 0 * inf = nan (NumPy's own `a @ ones` does too; its `a.sum(axis)` adds). Found while doing 24b. | fixed (a native complex axis sum, additions only, blocks fixed by the shape; also fixes 67): `test_complex_sum_along_an_axis_adds_and_does_not_depend_on_threads` |

New routes to known rows: VERIFY 7 (pybind dumps from `M.get(1.5, 0)`, `pc.causal_matrix(2**70)`,
`seed="x"` / -1 / 2.5, `pc.zeros(2**70)`, `M.astype(None)`, `M.hint(None)`, `v.dot("abc")`, ...);
VERIFY 46 (no payload checksum for matrices other than causal sets: 84 of 111 payload bit flips
loaded silently with changed values); VERIFY 35 (copy / deepcopy / pickle of a complex_float16
`IdentityMatrix` view gives complex_float32).


## Sixth round, tester C: indexing, element access, iteration (2026-12-06 night, snapshot b1598ca)
About 26,000 random read keys and 11,000 writes over every class, dtype and view (sizes 0-3000,
400 seeds file-backed), 6,720 structured masks, 1,497 aliasing chains, 8-thread reads and
4-6 writer threads, Python subclasses, the new fast path's speed: fine except the rows below.
Reproducers: `review/verify_repro/indexing/min_all.py`.
| # | tag | finding | status |
|---|---|---|---|
| 87 | I1 | **Writes into `v.T` ignore the row selection**: `vt[1:2, 3] = -1`, `vt[2:] = -1` (no rows) and `vt[np.array([False]), 3] = -1` write (NumPy, a (1, n) array: nothing). | fixed: `test_writes_into_a_transposed_vector_honour_the_row_selection` |
| 88 | I2 | **A refused vector write is not atomic**: `v[:] = [1, 2, 300, 4]` on int8 raises OverflowError with `[1, 2]` written (matrices restore). | fixed (old values restored, as matrices): `test_a_refused_vector_write_changes_nothing` |
| 89 | I3 | Structured classes do not broadcast an assignment's right-hand side (`T[0:2, :] = np.zeros(4)`, `T[[0, 1], [3]] = 0.0`, `S[:, :] = np.full(4, 2.0)`); dense does; vectors: `v[:] = np.ones((1, 3))`, `v.T[:, 3] = [5.0]`. | open |
| 90 | I4 | Structured classes and vectors convert an array right-hand side element by element, not by `astype` (uint8 `S[0, :] = [-1, 256, ...]` raises, dense stores 255, 0); a 0-d array on an element write is a Python scalar (`uint8 M[0, 0] = np.array(-1)` raises). | open |
| 91 | I5 | Empty selections of structured classes refuse a valid right-hand side (`T[0:0, :] = np.zeros(3)`) and accept an invalid scalar (`Ti[[], []] = inf`, `vi[5:] = 300` on int8). | open |
| 92 | I6 | A principal window / `copy()` of a scaled Hermitian view with inf gave inf + 0i where the other routes gave NumPy's inf + nan i. | fixed by 24b (every route gives the structural zero now) |
| 93 | I7 | Docs: HermitianMatrix.md / MatrixBase.md say `.copy()` of a Hermitian view is a DenseMatrix; it keeps the class (since 35). | fixed (both pages; astype keeps the class too) |
| 94 | I8 | A principal window of a negated structured view reads +0.0 where export and the other routes read -0.0 (related to 68). | open: maintainer (with 68: which zero sign an antisymmetric transpose, a negated structured view and a window read; any rule must commute with the view factor) |
| 95 | I9 | `M[()]` raises "too many indices" for a matrix (NumPy: the whole array; vectors take it). | fixed (session 18: `()` is the whole matrix, as `...`; `test_an_empty_tuple_key_is_the_whole_matrix`) |
| 96 | I10 | Error types differ from NumPy: mismatched index arrays ValueError (NumPy IndexError); int8 `M[0, 0] = inf` ValueError (OverflowError); `M[0, 0] = vector` an internal float() message; `M[np.True_, 1]` the generic message; a 2-D index array TypeError; `BM[0:0, 0:2]` refused. | open |
| 97 | I11 | Docs: a multi-element write into a Symmetric / Hermitian matrix keeps the last-written mirror (`S[:, :] = [[1, 2], [3, 4]]` stores 3 both sides, silently; `pc.symmetric` refuses that array). | open |
| 98 | own | `det` of a float32 matrix whose determinant is past float32's range returns a finite float (eye(3, float32) * 1e20: 1e60), NumPy's float32 det is inf (the docs say float32 is computed in float32). Found writing 70's test | fixed (session 18: a single-precision det is rounded to float32, outside the derived cache so a derived r^n d0 is too; `test_a_single_precision_determinant_is_in_float32_range`) |

### Seventh round, tester D (causal sets; snapshot at b1598ca; `review/verify_repro/causet2/min_findings.py`)

| # | Id | Finding | Status |
|---|---|---|---|
| 99 | D1 | A file-backed object larger than the backing disk's free space dies with SIGBUS on the first write past it (the file is sized sparse), leaving its `.pycauset-tmp` file (200 MB tmpfs: `causet(n=60000)`, `pc.ones((6000, 6000))`). Docs promise MemoryError for a sprinkle too large. Crash. | fixed (session 18: blocks reserved, fallocate's ENOSPC / EFBIG no longer falls back to a sparse ftruncate; a free-space check before any ftruncate; `pycauset::storage_error` = MemoryError naming bytes needed and free; the file removed. `test_storage_past_the_backing_disk_raises_memory_error_at_once`; checked on a 200 MB tmpfs) |
| 100 | D2 | `causet(n=10**8)` runs 68 s, then raises RuntimeError "Could not size the backing file ... (File too large)", not the documented MemoryError; the bytes are known before any work. | fixed (session 18: the sprinkle allocates its matrix before drawing points: MemoryError in 0.6 s; same test) |
| 101 | D3 | `causal_matrix(n, seed=...)` does not check its seed: pybind11's dump for -1, 2**64, 1.0, strings; `True` taken as 1 (`causet` / `synthetic` give clean messages, 7 / 51). | fixed (session 18: causet's seed rule, `_check_seed` + `_resolve_seed`; strings hashed as in causet; `test_causet_argument_checks_of_tester_d`) |
| 102 | D4 | `causet(density=np.float32(50.0))` / `np.int64(50)` raise "density must be a positive finite number". | fixed (session 18: any real number, NumPy's scalars included; bool / str TypeError; same test) |
| 103 | D5 | `causet(matrix=M, spacetime=st, seed=s)` accepts a seed that did not make M: `coordinates()` contradicts the order (18 of 100 pairs). Low, silent. | open |
| 104 | D6 | `is_causal` takes points of any length; `myrheim_meyer_dimension(dmin='1')` accepted; a non-square `matrix=` says "does not match n (3)" with no n given (a route to 50). | fixed (session 18: is_causal checks the points' lengths; dmin / dmax real numbers; a non-square matrix says square; same test) |
| 105 | D7 | `relation_fraction()` of a 0- or 1-element set is 0.0 (0/0; the guide says a chain has fraction 1; `myrheim_meyer_dimension` says such a set has none). | fixed (session 18: nan, documented; same test) |
| 106 | D8 | `inv(I - C)` writes -0.0 for unrelated pairs where NumPy has +0.0, and the count depends on the thread count (n = 200: 18,120 on 1 thread, 11,910 on 2). Values exact. Same family as 68. | fixed (session 18: +0.0 added to the upper triangle after ?trtri; `test_a_triangular_inverse_has_no_negative_zeros_on_any_thread_count`) |

### Eighth round, tester F (element-wise, reductions, promotion; snapshot at 07427c5; ~495,000 fuzz cases; `review/verify_repro/elementwise/f01..f13`)

| # | Id | Finding | Status |
|---|---|---|---|
| 107 | F1 | Real float `sum(axis=)` / `mean(axis=)` depend on the thread count (float64 n = 700, float32 n = 1000: a few columns' last bits; the docs promise the same for any thread count). Real case of 67. | open |
| 108 | F2 | complex_float16 `sum(axis=)` / `mean(axis=)` turn inf / nan into nan in the other part (`[[nan+1j], [2]]` gives nan+nanj, NumPy nan+1j): route of 86 for complex_float16 only. | fixed (session 18: complex_float16 axis sums add in double too, rounded once; `test_complex_axis_sums_add_so_inf_and_nan_stay_in_their_part`) |
| 109 | F3 | Scaled float16 / float32 / complex_float16 views: `sum`, `mean`, `norm` and element-wise ops with a wider operand use the unrounded product (float32 16777215 * 3: element 50331644, sum 50331645; a complex_float16 view that overflows to inf adds as 90000). Route of 38. | open |
| 110 | F4 | A real multiple of a Hermitian / skew-Hermitian with inf on the diagonal: `V + 0`, `2 + V`, `V + V` re-multiply as a complex product (inf+nanj, export inf+0j); factor 0: export 0j, `copy()` nan+0j, `sum()` nan+nanj. Route of 24b. | open |
| 111 | F5 | An integer factor of exactly 2**53 + 1 is applied as 2**53 (`int64 A * k`, `bool v * k`, `k * C`: a lazy view with a double factor); 2**53+3 and 2**54+1 are exact. | fixed (session 18: the 2^53 bound compared in integers; `test_an_integer_factor_past_two_to_the_53_is_exact_or_materialised`) |
| 112 | F6 | `mean(axis=0)` of an empty vector raises ZeroDivisionError (NumPy nan). Route of 33. | fixed (session 18: nan; `test_axis_reductions_of_a_transposed_or_empty_vector_follow_numpy`) |
| 113 | F7 | A 0-d NumPy array is refused as an operand of a vector (`v * np.array(2.0)`: TypeError) and of any comparison (`M < z`: "Unsupported array rank"); `M * z` works. | open |
| 114 | F8 | Reductions with `axis` on `v.T` ignore its (1, n) shape: `sum(axis=0)` is 6.0 (NumPy [1, 2, 3]), `axis=1` raises AxisError. | fixed (session 18: `_axis_of` reads v.T as (1, n) for sum / mean / any / all; same test) |
| 115 | F9 | Complex `M * 1` (1, 1.0, 1+0j) returns the elements unchanged; Lazy Evaluation says every factor but -1 is NumPy's complex product ((1+inf j) * 1 is nan+inf j). | open |
| 116 | F10 | Docs: `v op w.T` has shape (n,) (the left operand's orientation), NumPy (1, n); not on the Differences page (66 fixed the matrix case). | open |
| 117 | F11 | Dense float64 `A @ B` at n = 129 differs in ~63 elements between 1 and 2 / 4 threads; Lazy Evaluation promises the same bits on every run and machine. | open |
| 118 | F12 | One-liners: 58 via `uint64 - uint64` and `pc.outer`; `M.all(axis=1.0)` says "sum: axis must be"; the Vector Guide's unit-vector arithmetic dtype sentence is wrong (`UnitVector(3, 0, 'int8') * 2.5` is float64); 72 via a zero-length axis sum; `T - np.float64(-0.0)` +0.0 at structural zeros, `-((2+0j)*M)` (-1+0j) (chain folding); `1e300 + V` route of 19/38. | partly fixed (session 18: the axis message names its function; 72's route fixed. Open: 58 via uint64 and outer, the Vector Guide sentence, -0.0 at structural zeros, `1e300 + V`) |
### Ninth round, tester E (linear algebra and reductions; snapshot at b1598ca; ~218,000 sweep cases, n up to 1500; `review/verify_repro/linalg_e/r_*.py`)

| # | Id | Finding | Status |
|---|---|---|---|
| 119 | E1 | A product of two scaled views folds the factors first: `(1e200*A) @ (1e200*A)` with A = 1e-150 I is inf / nan (exact 1e100 I); `(1e-200*B) @ (1e-200*B)` with B = 1e150 I is 0 (exact 1e-100 I); `(1e200*Z) @ (1e200*E)` all nan. No operand value overflows; the folded factor does. `r_factor_fold.py`. | open |
| 120 | E2 | `sum` / `mean` / `norm` / `cond` of a lazily scaled float16 / float32 / complex64 view use the unrounded products (`1e300 * A` float32: sum 6e300, export inf; `1e-300*A` sum 6e-300, values 0; norm of `2.5*X` float32 off by 1e-8 rel., float16 4e-4). Same as 109, more routes. `r_scaled_reduce.py`, `r_scaled_routes.py`. | open |
| 121 | E3 | eigvals / eigvalsh / det / slogdet / inv / svdvals of a scaled half / single view depend on call history: once the unscaled matrix's values are cached, the view's are derived from them in double (float16 `det(2.5*D)` 23.8073 fresh, 23.8059 after `det(D)`; an eigenvalue 8.427734375 that is not a float16). The derived cache's algebra is exact only in the operand's precision. `r_cache_scaled.py`. | open |
| 122 | E4 | Complex `sum(axis=)` / `mean(axis=)` with an infinite element give nan (dense `[[inf+0j, 1], [2, 3]]` axis 0: nan+nanj, NumPy inf+0j; Hermitian / diagonal inf+nanj). Whole sums right. Same family as 108 (all complex dtypes, not only complex_float16). `r_complex_axis_sum_inf.py`. | fixed before this round (86, 3f9defe: the axis sums add); complex_float16 with 108; same test |
| 123 | E5 | `cond(a, p)` of a non-square matrix returns inf for p = 1, -1, inf, -inf, 'fro', 'nuc'; NumPy and the cond page: LinAlgError. `r_cond_nonsquare.py`. | fixed (session 18: LinAlgError, NumPy's message; `test_cond_matrix_rank_and_norm_edges_of_tester_e`) |
| 124 | E6 | A complex scalar times a float16 structured matrix (triangular, diagonal, symmetric, identity, antisymmetric) is a DenseMatrix; every other dtype keeps the class (so eigvals' order, solve and det take the dense routes). `r_half_complex_scale_class.py`. | fixed (session 18: a structured half operand under * or / is widened exactly and computed by the structured kernels, then cast back with its class; an identity by its value; `test_a_half_precision_structured_matrix_keeps_its_class_under_a_complex_factor`) |
| 125 | E7 | `matrix_rank(tol=-1.0)` gives 1 for diag(1, 0) (NumPy 2); `matrix_rank` and `norm` refuse a 1-D input / list though their pages say any shape / array-like. `r_rank_edges.py`. | fixed (session 18: a negative tol counts every non-nan singular value; 1-D inputs are vectors for matrix_rank and norm; docstrings; same test) |

New routes to known findings (tester E): 67, complex lazy products (`pc.sum(A @ B)`, `x @ A`, n = 257) differ in the last bits between 1 and 2 / 4 threads, real ones do not; an eager float64 `A @ B` at n = 255 is thread-dependent through OpenBLAS (see 117). 69, `cond([[inf]])` with p None / 2 / -2 raises "SVD did not converge" (NumPy inf). 72, `zeros((0, 0)).sum(axis=0)` and `vector(0) @ zeros((0, 0))` (fixed with 72). 57, the "no integer dtype holds both" error also for empty operands. Covered and fine: every factorization's values, exceptions and dtypes over 20 operand kinds x 15 dtypes x views at n = 0-3, 31-33, 255-257; n = 600 / 1500 timings (nothing over 3x NumPy); exact closures and matrix powers; integer limits.
