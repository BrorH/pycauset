# The I/O column's known problems (generated: python -m tests.atlas.io_column --merge DIR --write)

Every atlas cell past the memory, held to one read per operand and one write per result through
the shared reader and writer (tests/atlas/io_column.py). This list may only shrink (CI: --ratchet).

5468 cells, 9576 problems.

## op read through the mapping (Nx: past the stored-rows source) (236 ops)

absolute, add, add_scalar, all_axis0, all_axis1, and, angle, angle_deg, any_axis0, any_axis1, arccos, arccosh, arcsin, arcsinh, arctan, arctan2, arctan2_scalar, arctanh, argmax, argmax_axis0, argmax_axis1, argmin, argmin_axis0, argmin_axis1, argwhere, astype_bool, astype_complex128, astype_complex64, astype_float16, astype_float32, astype_float64, astype_int16, astype_int32, astype_int64, astype_int8, astype_uint16, astype_uint32, astype_uint64, astype_uint8, astype_wrap_int8, astype_wrap_uint8, cbrt, ceil, clip, clip_float, clip_low, clip_matrix, clip_matrix_hi, conjugate, copy, copysign, cos, cosh, count_nonzero, count_nonzero_axis0, count_nonzero_axis1, cumprod, cumprod_axis0, cumprod_axis1, cumsum, cumsum_axis0, cumsum_axis1, deg2rad, diagonal, div, div_scalar, eq, exp, exp2, expm1, export, fabs, flatnonzero, flatten, flip, fliplr, flipud, float_power, floor, floor_divide, floordiv_scalar, fmax, fmin, fmin_scalar, fmod, gcd, gcd_scalar, ge_scalar, getitem, heaviside, heaviside_scalar, hypot, imag, invert, iscomplex, isfinite, isinf, isnan, isneginf, isposinf, isreal, lcm, ldexp, ldexp_scalar, left_shift, log, log10, log1p, log2, logaddexp, logaddexp2, logical_and, logical_not, logical_or, logical_or_scalar, logical_xor, lshift_scalar, lt, mask_getitem, materialize, matvec, max_axis0, max_axis1, maximum, maximum_scalar, mean, mean_axis0, mean_axis1, min_axis0, min_axis1, minimum, mod_scalar, mul, mul_scalar_complex, mul_scalar_float, nan_to_num, nancumprod, nancumprod_axis0, nancumprod_axis1, nancumsum, nancumsum_axis0, nancumsum_axis1, nanmax_axis0, nanmax_axis1, nanmean, nanmean_axis0, nanmean_axis1, nanmin_axis0, nanmin_axis1, nansum, nansum_axis0, nansum_axis1, neg, nextafter, nonzero, norm, norm1_axis0, norm1_axis1, norm3_axis0, norm3_axis1, norm_axis0, norm_axis1, norm_inf_axis0, norm_inf_axis1, np_power, or, pack_as_antisymmetric, pack_as_dense, pack_as_diagonal, pack_as_hermitian, pack_as_skew_hermitian, pack_as_strict_triangular, pack_as_symmetric, pack_as_triangular, pow_float, pow_half, pow_int, pow_matrix, pow_square, power, prod_axis0, prod_axis1, ptp_axis0, ptp_axis1, rad2deg, radd_scalar, ravel, rdiv_scalar, real, reciprocal, remainder, reshape, rfloordiv_scalar, right_shift, rint, rmod_scalar, round, round_2, round_neg, rpow, rpow_float, rshift_scalar, rsub_scalar, sign, signbit, sin, sinh, sqrt, square, std_axis0, std_axis1, std_ddof1, sub, sum, sum_axis0, sum_axis1, tan, tanh, tensordot_crossed, trace, tril, tril_k, tril_strict, triu, triu_k, triu_strict, trunc, var, var_axis0, var_axis1, vecmat, where, where1, where_scalar, where_scalars, xor

## op read Nx (106 ops)

absolute, add, add_scalar, argmax_axis0, argmax_axis1, argmin_axis0, argmin_axis1, argwhere, astype_complex128, astype_complex64, astype_float64, astype_int64, astype_uint64, astype_wrap_int8, astype_wrap_uint8, count_nonzero, count_nonzero_axis0, count_nonzero_axis1, cumprod, cumprod_axis0, cumprod_axis1, cumsum, cumsum_axis0, cumsum_axis1, flatnonzero, flatten, flip, fliplr, flipud, floor_divide, fmax, fmin, fmod, getitem, left_shift, mask_getitem, matvec, max_axis0, max_axis1, mean, mean_axis0, mean_axis1, min_axis0, min_axis1, nancumprod, nancumprod_axis0, nancumprod_axis1, nancumsum, nancumsum_axis0, nancumsum_axis1, nanmax_axis0, nanmax_axis1, nanmean, nanmean_axis0, nanmean_axis1, nanmin_axis0, nanmin_axis1, nansum, nansum_axis0, nansum_axis1, nonzero, norm, norm1_axis0, norm1_axis1, norm3_axis0, norm3_axis1, norm_axis0, norm_axis1, norm_inf_axis0, norm_inf_axis1, pack_as_antisymmetric, pack_as_dense, pack_as_hermitian, pack_as_skew_hermitian, pack_as_strict_triangular, pack_as_symmetric, pack_as_triangular, pow_matrix, prod, prod_axis0, prod_axis1, ptp_axis0, ptp_axis1, ravel, rdiv_scalar, reshape, std_axis0, std_axis1, std_ddof1, sum, sum_axis0, sum_axis1, tensordot_crossed, tril, tril_k, tril_strict, triu, triu_k, triu_strict, var, var_axis0, var_axis1, vecmat, where, where1, where_scalar

## N temporary file(s), N MiB (86 ops)

all_axis0, all_axis1, any_axis0, any_axis1, argmax_axis0, argmax_axis1, argmin_axis0, argmin_axis1, argwhere, astype_bool, astype_wrap_int8, astype_wrap_uint8, count_nonzero_axis0, count_nonzero_axis1, cumprod, cumprod_axis0, cumprod_axis1, cumsum, cumsum_axis0, cumsum_axis1, div_scalar, flatnonzero, flatten, flip, fliplr, flipud, logical_and, logical_or, logical_or_scalar, logical_xor, mask_getitem, matvec, max_axis0, max_axis1, min_axis0, min_axis1, mul_scalar_float, nancumprod, nancumprod_axis0, nancumprod_axis1, nancumsum, nancumsum_axis0, nancumsum_axis1, nanmax_axis0, nanmax_axis1, nanmin_axis0, nanmin_axis1, nansum_axis0, nansum_axis1, nonzero, norm1_axis0, norm1_axis1, norm3_axis0, norm3_axis1, norm_axis0, norm_axis1, norm_inf_axis0, norm_inf_axis1, pack_as_dense, pack_as_diagonal, pack_as_strict_triangular, pack_as_symmetric, pack_as_triangular, prod_axis0, prod_axis1, ptp_axis0, ptp_axis1, ravel, reshape, save_load, std_axis0, std_axis1, tensordot_crossed, tril, tril_k, tril_strict, triu, triu_k, triu_strict, var_axis0, var_axis1, vecmat, where, where1, where_scalar, where_scalars

## temp NN written raw (N MiB past the shared writer) (77 ops)

all_axis0, all_axis1, any_axis0, any_axis1, argmax_axis0, argmax_axis1, argmin_axis0, argmin_axis1, argwhere, count_nonzero_axis0, count_nonzero_axis1, cumprod, cumprod_axis0, cumprod_axis1, cumsum, cumsum_axis0, cumsum_axis1, div_scalar, flatnonzero, flatten, flip, fliplr, flipud, mask_getitem, matvec, max_axis0, max_axis1, min_axis0, min_axis1, mul_scalar_float, nancumprod, nancumprod_axis0, nancumprod_axis1, nancumsum, nancumsum_axis0, nancumsum_axis1, nanmax_axis0, nanmax_axis1, nanmin_axis0, nanmin_axis1, nansum_axis0, nansum_axis1, nonzero, norm1_axis0, norm1_axis1, norm3_axis0, norm3_axis1, norm_axis0, norm_axis1, norm_inf_axis0, norm_inf_axis1, pack_as_dense, pack_as_diagonal, pack_as_strict_triangular, pack_as_symmetric, pack_as_triangular, prod_axis0, prod_axis1, ptp_axis0, ptp_axis1, ravel, reshape, save_load, std_axis0, std_axis1, tril, tril_k, tril_strict, triu, triu_k, triu_strict, var_axis0, var_axis1, vecmat, where, where1, where_scalar

## result N written raw (N MiB past the shared writer) (38 ops)

and, astype_bool, conjugate, div_scalar, eq, export, fmax, fmin, ge_scalar, invert, iscomplex, isfinite, isinf, isnan, isneginf, isposinf, isreal, logical_and, logical_not, logical_or, logical_or_scalar, logical_xor, lt, maximum, minimum, mul, mul_scalar_complex, mul_scalar_float, neg, nonzero, or, real, signbit, tril, tril_strict, where, where1, xor

## result written raw (N MiB past the shared writer) (28 ops)

absolute, argwhere, astype_bool, ceil, copy, flatnonzero, flatten, flip, fliplr, flipud, floor, imag, mask_getitem, materialize, nan_to_num, nonzero, pack_as_dense, pack_as_strict_triangular, pack_as_symmetric, pack_as_triangular, ravel, reshape, tril_k, triu, triu_k, triu_strict, trunc, where1

## unplanned: matrix (import) placed N bytes with no plan (11 ops)

absolute, add, add_scalar, all_axis0, arctan2, argmax_axis0, clip_matrix_hi, count_nonzero, div, fmax, fmin

## io check: matrix (import) made a file of N MiB and wrote it past the shared writer (11 ops)

absolute, add, add_scalar, all_axis0, arctan2, argmax_axis0, clip_matrix_hi, count_nonzero, div, fmax, fmin

## unplanned: causal matrix placed N bytes with no plan (10 ops)

absolute, add, add_scalar, all_axis0, arctan2, clip_matrix_hi, count_nonzero, div, fmax, fmin

## io check: causal matrix made a file of N MiB and wrote it past the shared writer (10 ops)

absolute, add, add_scalar, all_axis0, arctan2, clip_matrix_hi, count_nonzero, div, fmax, fmin

## unplanned: norm placed N bytes with no plan (8 ops)

norm1_axis0, norm1_axis1, norm3_axis0, norm3_axis1, norm_axis0, norm_axis1, norm_inf_axis0, norm_inf_axis1

## io check: norm made a file of N MiB and wrote it past the shared writer (8 ops)

norm1_axis0, norm1_axis1, norm3_axis0, norm3_axis1, norm_axis0, norm_axis1, norm_inf_axis0, norm_inf_axis1

## io check: cumprod made a file of N MiB and wrote it past the shared writer (6 ops)

cumprod, cumprod_axis0, cumprod_axis1, cumsum_axis0, cumsum_axis1, deg2rad

## io check: nancumprod made a file of N MiB and wrote it past the shared writer (6 ops)

nancumprod, nancumprod_axis0, nancumprod_axis1, nancumsum_axis0, nancumsum_axis1, nanmax

## io check: element-wise arithmetic read a storage of N MiB N times (declared N) (4 ops)

add, add_scalar, astype_wrap_int8, astype_wrap_uint8

## io check: cumsum made a file of N MiB and wrote it past the shared writer (3 ops)

cumsum, cumsum_axis0, cumsum_axis1

## io check: nancumsum made a file of N MiB and wrote it past the shared writer (3 ops)

nancumsum, nancumsum_axis0, nancumsum_axis1

## io check: nanmean read a storage of N MiB N times (undeclared: allowed N) (3 ops)

nanmean, nanmean_axis0, nanmean_axis1

## io check: tril made a file of N MiB and wrote it past the shared writer (3 ops)

tril, tril_k, tril_strict

## io check: triu made a file of N MiB and wrote it past the shared writer (3 ops)

triu, triu_k, triu_strict

## io check: where made a file of N MiB and wrote it past the shared writer (3 ops)

where, where1, where_scalar

## unplanned: all placed N bytes with no plan (2 ops)

all_axis0, all_axis1

## io check: all made a file of N MiB and wrote it past the shared writer (2 ops)

all_axis0, all_axis1

## unplanned: any placed N bytes with no plan (2 ops)

any_axis0, any_axis1

## io check: any made a file of N MiB and wrote it past the shared writer (2 ops)

any_axis0, any_axis1

## unplanned: argmax placed N bytes with no plan (2 ops)

argmax_axis0, argmax_axis1

## io check: argmax made a file of N MiB and wrote it past the shared writer (2 ops)

argmax_axis0, argmax_axis1

## unplanned: argmin placed N bytes with no plan (2 ops)

argmin_axis0, argmin_axis1

## io check: argmin made a file of N MiB and wrote it past the shared writer (2 ops)

argmin_axis0, argmin_axis1

## unplanned: count nonzero placed N bytes with no plan (2 ops)

count_nonzero_axis0, count_nonzero_axis1

## io check: count nonzero made a file of N MiB and wrote it past the shared writer (2 ops)

count_nonzero_axis0, count_nonzero_axis1

## unplanned: max placed N bytes with no plan (2 ops)

max_axis0, max_axis1

## io check: max made a file of N MiB and wrote it past the shared writer (2 ops)

max_axis0, max_axis1

## unplanned: min placed N bytes with no plan (2 ops)

min_axis0, min_axis1

## io check: min made a file of N MiB and wrote it past the shared writer (2 ops)

min_axis0, min_axis1

## unplanned: nanmax placed N bytes with no plan (2 ops)

nanmax_axis0, nanmax_axis1

## io check: nanmax made a file of N MiB and wrote it past the shared writer (2 ops)

nanmax_axis0, nanmax_axis1

## unplanned: nanmin placed N bytes with no plan (2 ops)

nanmin_axis0, nanmin_axis1

## io check: nanmin made a file of N MiB and wrote it past the shared writer (2 ops)

nanmin_axis0, nanmin_axis1

## unplanned: nansum placed N bytes with no plan (2 ops)

nansum_axis0, nansum_axis1

## io check: nansum made a file of N MiB and wrote it past the shared writer (2 ops)

nansum_axis0, nansum_axis1

## unplanned: prod placed N bytes with no plan (2 ops)

prod_axis0, prod_axis1

## io check: prod made a file of N MiB and wrote it past the shared writer (2 ops)

prod_axis0, prod_axis1

## unplanned: ptp placed N bytes with no plan (2 ops)

ptp_axis0, ptp_axis1

## io check: ptp made a file of N MiB and wrote it past the shared writer (2 ops)

ptp_axis0, ptp_axis1

## unplanned: std placed N bytes with no plan (2 ops)

std_axis0, std_axis1

## io check: std made a file of N MiB and wrote it past the shared writer (2 ops)

std_axis0, std_axis1

## unplanned: tril placed N bytes with no plan (2 ops)

tril, tril_strict

## unplanned: triu placed N bytes with no plan (2 ops)

triu, triu_strict

## unplanned: var placed N bytes with no plan (2 ops)

var_axis0, var_axis1

## io check: var made a file of N MiB and wrote it past the shared writer (2 ops)

var_axis0, var_axis1

## unplanned: absolute placed N bytes with no plan (1 ops)

absolute

## io check: absolute made a file of N MiB and wrote it past the shared writer (1 ops)

absolute

## io check: absolute read a storage of N MiB N times (declared N) (1 ops)

absolute

## unplanned: argwhere placed N bytes with no plan (1 ops)

argwhere

## io check: argwhere made a file of N MiB and wrote it past the shared writer (1 ops)

argwhere

## unplanned: type conversion placed N bytes with no plan (1 ops)

astype_bool

## io check: type conversion made a file of N MiB and wrote it past the shared writer (1 ops)

astype_bool

## unplanned: ceil placed N bytes with no plan (1 ops)

ceil

## io check: ceil made a file of N MiB and wrote it past the shared writer (1 ops)

ceil

## unplanned: copy placed N bytes with no plan (1 ops)

copy

## io check: copy made a file of N MiB and wrote it past the shared writer (1 ops)

copy

## io check: count nonzero read a storage of N MiB N times (declared N) (1 ops)

count_nonzero

## unplanned: flatnonzero placed N bytes with no plan (1 ops)

flatnonzero

## io check: flatnonzero made a file of N MiB and wrote it past the shared writer (1 ops)

flatnonzero

## io check: flip made a file of N MiB and wrote it past the shared writer (1 ops)

flip

## io check: fliplr made a file of N MiB and wrote it past the shared writer (1 ops)

fliplr

## io check: flipud made a file of N MiB and wrote it past the shared writer (1 ops)

flipud

## unplanned: floor placed N bytes with no plan (1 ops)

floor

## io check: floor made a file of N MiB and wrote it past the shared writer (1 ops)

floor

## io check: floor divide read a storage of N MiB N times (declared N) (1 ops)

floor_divide

## io check: fmax read a storage of N MiB N times (declared N) (1 ops)

fmax

## io check: fmin read a storage of N MiB N times (declared N) (1 ops)

fmin

## io check: fmod read a storage of N MiB N times (declared N) (1 ops)

fmod

## unplanned: imag placed N bytes with no plan (1 ops)

imag

## io check: imag made a file of N MiB and wrote it past the shared writer (1 ops)

imag

## io check: left shift read a storage of N MiB N times (declared N) (1 ops)

left_shift

## unplanned: computing a lazy result placed N bytes with no plan (1 ops)

materialize

## io check: computing a lazy result made a file of N MiB and wrote it past the shared writer (1 ops)

materialize

## io check: matrix-vector product made a file of N MiB and wrote it past the shared writer (1 ops)

matvec

## io check: mean read a storage of N MiB N times (declared N) (1 ops)

mean

## io check: mean read a storage of N MiB N times (undeclared: allowed N) (1 ops)

mean

## unplanned: nan to num placed N bytes with no plan (1 ops)

nan_to_num

## io check: nan to num made a file of N MiB and wrote it past the shared writer (1 ops)

nan_to_num

## io check: nanmean read a storage of N MiB N times (declared N) (1 ops)

nanmean

## io check: nansum read a storage of N MiB N times (declared N) (1 ops)

nansum

## io check: nansum read a storage of N MiB N times (undeclared: allowed N) (1 ops)

nansum

## unplanned: nonzero placed N bytes with no plan (1 ops)

nonzero

## io check: nonzero made a file of N MiB and wrote it past the shared writer (1 ops)

nonzero

## io check: norm read a storage of N MiB N times (declared N) (1 ops)

norm

## io check: power read a storage of N MiB N times (declared N) (1 ops)

pow_matrix

## io check: prod read a storage of N MiB N times (declared N) (1 ops)

prod

## io check: ravel made a file of N MiB and wrote it past the shared writer (1 ops)

ravel

## io check: reshape made a file of N MiB and wrote it past the shared writer (1 ops)

reshape

## io check: export to NumPy made a file of N MiB and wrote it past the shared writer (1 ops)

save_load

## unplanned: export to NumPy placed N bytes with no plan (1 ops)

save_load

## io check: std read a storage of N MiB N times (declared N) (1 ops)

std_ddof1

## io check: sum read a storage of N MiB N times (declared N) (1 ops)

sum

## io check: sum read a storage of N MiB N times (undeclared: allowed N) (1 ops)

sum

## io check: tensordot read a storage of N MiB N times (declared N) (1 ops)

tensordot_crossed

## unplanned: trunc placed N bytes with no plan (1 ops)

trunc

## io check: trunc made a file of N MiB and wrote it past the shared writer (1 ops)

trunc

## io check: var read a storage of N MiB N times (declared N) (1 ops)

var

## io check: vector-matrix product made a file of N MiB and wrote it past the shared writer (1 ops)

vecmat

## io check: where read a storage of N MiB N times (declared N) (1 ops)

where

## unplanned: where placed N bytes with no plan (1 ops)

where1
