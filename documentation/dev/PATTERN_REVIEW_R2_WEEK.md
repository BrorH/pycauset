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

## Causes or symptoms? The same findings by the three basics (added 2026-12-22)

The maintainer's question: are these being fixed where everything shares the fix, or one operation at a time? The 143
memory and disk rows (468-502, 520-627; the counts by failed assumption are the memory-and-disk review's, section 11)
and 22 December's findings, by which basic they belong to and what removes the cause.

| Basic | Findings | Fixed so far as | What removes the cause | Would the finished plan have prevented them |
|---|---|---|---|---|
| **Which blocks, in what order** (logical rows taken for stored rows; a pass of its own for a measurement) | 37 (29 + 8) | per reader about 12 times, then structurally | the access planner and "measured on the read"; the read gate counts every cell | yes, and it is built: the gate is why this class stopped being a hunt. Not part of E1-E5 |
| **A consumer writes its operand out first** | 31 | mostly structurally (row producers, destinations, the sink) | the sink and the lazy consumers | mostly; the lazy remainders are deferred on purpose |
| **How the bytes arrive and leave** (the pager as the algorithm, read-around, mapped writes, per-system mapping semantics, the let-go rule) | 28, of which the keep-resident rule alone took five rounds (521, 528, 544, 615, 630) | **symptoms**: a hint, a threshold or a per-system branch each time, in whichever of nine loops showed it | E1 (one source), E2 and E3 (explicit routes), E5 (no kernel on a mapped pointer past RAM) | yes for all 28, but only once E5 is reached: E1 alone moves the nine copies into one place and changes no behaviour |
| **Does it fit** (placement per object, two figures for one question, a limit applied to the wrong memory) | 10 + the budget rows of pattern 5; 22 December: a placement changing a value's last bits (F1), PR 401's slowdown under a limit, the Windows MemoryError with 25 GB free, the write handle kept on one system only, refusals that do not name the limit, a 1.3 MB export refused | the budget and the plan are structural; every 22 December row is a **second decider disagreeing with the first** | E4 (the plan decides once; nothing below asks), plus G2 and G4 of EXPLICIT_IO.md | E4 as written prevents the disagreements inside one call. It did **not** cover memory held between calls (G2) or the refusal's text and rule (G4): added |
| Lazy and order-layer consumers, harness, interrupts | 37 | outside this review | | |

**The plain answer.** For *which blocks* the cause is fixed and guarded. For *how bytes move* and *does it fit*, the
week fixed symptoms until 22 December: each finding got a correct local repair, and the next one appeared in another
copy. The plan (EXPLICIT_IO.md, E1-E5) is aimed at the causes, and its end state is the right one. It needed three
additions, all now in that page: reading back and rewriting within a call (G1: `SlabLu.cpp` merged on 22 December with
a private reader and writer because the plan had no shared piece for it), held memory as reclaimable (G2), and one
refusal (G4). No more fundamental redesign is needed than the plan already is: the base it replaces ("map every file
and let kernels hold pointers") is the fundamental change, and it is decided.

**Why the earlier analysis did not stop it.** The memory-and-disk review of 22 December did find both (F3: the bottom
layer built about nine times; F4: 14 independent budget decisions) and they became E1 and E4. What was missing was
not the finding: (1) nothing enforced it, so a PR written the same day could add a tenth loop and pass every check;
(2) the review counted what existed, and the slab code did not exist yet; (3) the plan listed readers and
write-once results, and had no line for a call that rereads its own output. `tools/check_memory.py`'s ratchet closes
(1); (3) is G1.

## Catalog rows whose status is older than #216 (for slot 2, the catalog's owner)

498 and 500 (fixed: the later tables in the catalog say so), 530 (PR 224), 559 (A13, the Linux half), 563 (A16, PR 271),
582 (A26, PR 271), 501 (half fixed: PR 249 and A15).
