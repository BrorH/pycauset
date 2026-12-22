# The memory week's bugs by root cause (pattern review, FINISH_R2_WEEK.md C3)

Written 2026-12-22 from BUG_CATALOG.md rows 468-617 (about 150 findings, 18-21 December) and issue #216. Each pattern below
gives its rule (the one sentence that would have prevented the whole group), the plan step or PR that removed it, and
what is still open. Where the catalog's status column is older than #216, #216 wins, and the row is listed at the end
for the catalog's owner to update.

## The short version

Seven causes explain almost every finding. Three of them are already rules in the code, enforced by one shared
mechanism each: the panel product, "a range is measured on the operation's own read", and one budget. Two are being
finished by the access planner (D2): reading stored rows and mirror tiles, and the read gate. Two are mostly
Windows-only and wait for the PC: write speed and file space. The lazy-algebra cases were deferred on purpose
(FINISH §6).

| # | Root cause | Rule now | Findings | Removed by | Still open |
|---|---|---|---|---|---|
| 1 | The pager did the out-of-core work: one BLAS call over a whole mapped file | a product past the memory runs on panels sized from the budget | 468, 496, 522, 528, 554, 579 | #163 (row panels), step 4 (block width), step 5 (tiled GEMM), PR 215, PR 248 (`gemm_grid` by result size) | 528 / 579: `eigvalsh(S, k=4)` of packed files (row 5), now the planner's packed product row reader (A19) |
| 2 | A transposed or mirrored operand read across its storage (strided segments, stored columns, a page per value) | a class is read by its stored rows; a transpose or mirror is read by tiles; this is decided once, by the access planner | 469, 470, 493-495, 527, 555, 561, 564, 565, 569-573, 581, 583, 586, 588, 589, 591, 593, 596, 598, 601, 602 | #157, #178, step 6 (PR 212), PRs 248, 257, 261, 268, 273, 274, 277, 282, 300, 303, 306; D1 (the read gate, PR 311) | D2 replaces the families' own readers (`mirrored_lines`, MirrorTiles, the packed row readers) with one planner: PRs 343, 344, 346, 348. A33 / A42 / A45 / A46's remainders. 568 (Windows `A + A.T` 7 passes) |
| 3 | A second pass where one would do: a checksum, extremes, a range or a finiteness check read the operand before the work | a range or check is measured on the operation's own read | 501 (`2 * A`), 502, 533, 557, 558, 562, 563, 578, 587, 596, 597 | step 8 (PR 220), PRs 249, 254, 256, 271, 282, 305 | none known |
| 4 | A temporary written whole that its consumer could have read in place: a lazy result, a cast, a window, a scaled view, an export | a consumer reads its producer where it is used; a written-out temporary is never copied again | 474-477, 485, 486, 499, 500, 524, 530-532, 534, 552, 553, 556, 560, 574, 576, 577, 584, 592, 599, 600 | #136, #137, step 8, step 10 (PR 238, PR 247), PRs 249, 251, 285, 296, 301, 308, 310 | 524's element-wise fusion (LAZY.md L5); 574 (`sum(B & B)`, int and complex `abs`) |
| 5 | Two rules or two figures for one question: per call site, per system, per parser | one meaning per reading, one rule per mechanism, on both systems | 471, 472, 520, 521, 529, 539, 604-607, 611-617 | step 2 (#183, the budget), step 3 (the plan at the entry), step 11 (PR 224), rounds 15-16 (PRs 317, 322, 349, 351) | PC measurements of 614 and 616 (a commit-tight Windows machine, a write into an opened file) |
| 6 | Sparse reads paid in whole pages: a column, a diagonal or a point gather faulted a page per value | a reader of runs or points asks for them in one call | 551, 566, 590 | PRs 261, 272, 278 | none known |
| 7 | Windows' own memory and disk behaviour: commit charge, standby list, no `MADV_PAGEOUT`, delayed file space | the same rules as Linux, with each Windows-specific step defined once | 535, 537, 544, 545, 546, 580, 594 | PR 213, PR 250 (544), step 11, PR 317 | 535 / 537 (commit charged at open), 545 (space comes back late), 546 / 580 (dirty pages outpace the write-behind), 594 (the write sink's stripes): slot 2's PC time |

Smaller groups:

- **Writes** (526, 538, 559): in place and `out=` (step 9, PR 222). A write costs what it writes (PR 260, the Linux half).
  Open: 538 (a write beside a live view copies the whole storage) and the Windows half of 559 (the first write charges the
  whole view).
- **Interrupts and the GIL** (542, 585, 608-610, 617): `ParallelForFew`, segmented copies, the async close (PR 322), one
  GIL adapter and the audit (PRs 339 -> 351). Open: 542 (a LAPACK call can't be stopped) and 585 (`v @ M`, which goes
  with P1). The audit's remaining lines are `compute_k`, `save_npy`'s write, `validate_causal_matrix`, and some
  element-wise entries.
- **Wrong results** (575, 603, 613): the accumulators' own `join` (`Seen`), lines in double rounded once, and bits read
  by mapping on every axis route. Each has a test.
- **The measuring tools** (481, 482, 484, 536, 547, 549, 567): the nightly ran from `main`, guard zombies, no reads
  counted on Windows (536, open), the cgroup is invisible to the guard (549, open), and Windows timeouts (567, open).
- **Lazy algebra and the order layer** (487-489, 491, 492, 497, 498, 540, 541): deferred by FINISH §6. They are not
  memory-plan work and wait for R3's order layer or LAZY.md L3.

## What the patterns say about the code

1. **Most findings were one mechanism missing in many places, not many bugs.** Pattern 2 alone has 27 rows, and each
   PR fixed one family's reader. The access planner exists because of that count: one place decides how storage is
   read, and the read gate (READS.md) shows each place that still decides for itself.
2. **The second-pass bugs came from correctness checks** (ranges for the integer dtype rule, finiteness for the
   Hermitian class, checksums). The rule "measured on the op's own read" removed the whole group with no loss of
   checking.
3. **Per-system code was where the rules split.** Rounds 15 and 16 found the same thing in five mechanisms: the flush,
   the disk check, page ranges, the aligned buffers and the memory figures. One definition per system-specific step is
   now the rule. Windows is where it still has to be measured.
4. **Artificial memory caps made up problems and hid others** (FINISH §2). Every fix since 19 December was measured old
   against new at real scale, and that is why the speedups quoted in #216 hold.

## Catalog rows whose status is older than #216 (for slot 2, the catalog's owner)

498 and 500 (fixed: the later tables in the catalog say so), 530 (PR 224), 559 (A13, the Linux half), 563 (A16, PR 271),
582 (A26, PR 271), 501 (half fixed: PR 249 and A15).
