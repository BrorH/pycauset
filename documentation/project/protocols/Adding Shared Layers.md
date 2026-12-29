# Protocol: Adding or extending a shared layer

**Status:** authoritative. Companion to
[[project/protocols/Adding Operations|Adding Operations]] and
[[project/protocols/Adding Types|Adding Types]]. The design it applies is
`documentation/dev/design/LAYER_ENFORCEMENT.md`.

**Objective:** a shared layer that no routine can go around, use in part or decide again for
itself, from the day it merges. And a scheme that can hold every layer still to come: a layer
that does not fit the scheme extends the scheme first, it is never left to convention.

A shared layer is a piece that decides or does one thing for every operation: where a result's
bytes are written, which dtype a result has, how much memory a call may hold, how a stored row
is read. The test is simple. If two routines could each do the thing their own way, and the
answer, the reads, the writes or the memory could then differ between them, the thing is a
shared layer and this protocol applies.

The engine has had shared layers that most routines went around. Nothing was wrong with those
layers. Nothing stopped a routine from ignoring them. So a layer is not finished when it works:
it is finished when ignoring it does not build.

## 1. The fit test: answer these before writing the layer

Write the answers in the layer's design note. They decide how the layer is locked.

1. **The door.** Which one function or type does the thing? Every caller comes through it. A
   layer with two doors is two layers, or one that is not designed yet.
2. **The ingredients.** What would a routine need in its hands to do the thing itself? A
   writable pointer into storage, a `DataType` value, a block of memory, a file handle, a thread.
   Each ingredient is a way around the layer.
3. **The three ways past it.** For each, name what stops it (the table below).

| Way past the layer | What it looks like | What stops it | Where it lives |
|---|---|---|---|
| **Goes around** | the routine takes the ingredient and does the work itself | a **key**: the ingredient's accessor takes a key that compiles only in the layer's own files | `include/pycauset/core/Keys.hpp` |
| **Uses it in part** | the routine calls the layer, then ignores its answer or does half of the work beside it | a **column of the operator registry** with a default every operation gets, held at run time by the ledger and the meter | the operator registry, `core/IoLedger.hpp` |
| **Decides again** | the routine computes for itself what the layer decides | a **one-maker type**: the decision's result is a type only the layer can make, and what consumes the decision accepts only that type | the layer's header |

4. **It must stay callable in many files?** Mark it: `PYCAUSET_DOOR(kind)` before its declaration, with the kind,
   the layer's own files and what to do instead in `KINDS` of `tools/check_doors.py`, a planted bypass in
   `tools/doors_planted.cpp`, and `["tools/doors.json", kind]` among the layer's counts in `tools/layers.json`. The
   compiler then lists every use outside the layer, and the list only shrinks (`LAYER_ENFORCEMENT.md` §2.6).
5. **The ingredient has no name to mark?** A plain language feature (`new`, a `DataType` written
   out, a `std::thread`) has no accessor to put a key on. Then lock the place that consumes it
   (the factories accept only the one-maker type), and add a test that runs the code and fails on a
   planted bypass. No new text-search rule: those in `tools/check_bypasses.py` stay until a
   compiler lock or a run-time test replaces each. `tools/layers.json` has no kind of lock for a
   run-time test yet, so the first layer that needs one adds it by point 6.
6. **None of this fits?** Then the scheme grows first: a new mechanism in
   `LAYER_ENFORCEMENT.md`, with its own planted violation and its own check, in a PR of its own
   that carries the `layer-guards` label. A layer never merges with "by convention" as its lock.

## 2. What the PR of a new layer contains

Every line is held by a tool, named in the last column. A PR that leaves one out does not pass.

| What | Where | Held by |
|---|---|---|
| The layer's entry: its name, its own files, the pattern of a use | `LAYERS` in `tools/check_engine_map.py` | `check_engine_map.py` |
| Its locks: for each way past it, what stops that. Not `open` | `tools/layers.json` | `check_layers.py` (every layer has an entry, every lock is real), `check_pr_rules.py` (a new layer does not arrive open) |
| For a key: its class and macro, and the list of files that still hold the ingredient themselves | `core/Keys.hpp`, a `Legacy...Grants.inc` beside it | the compiler; `check_layers.py` |
| Planted violations: for each lock, a small file that goes past the layer and **must not compile**, and a control with the same statement that must | `cmake/enforcement/`, registered in `Enforcement.cmake` | the configure step of every build fails when a violation compiles or a control does not |
| For an ingredient with no accessor: a test that runs the code (§1, point 5) | `tests/engine/` | the test fails on its planted bypass |
| A count of the uses left on the legacy list | `tools/doors.json`, the compiler's list (the accessor that takes the key is marked `PYCAUSET_DOOR`) | `check_doors.py`: a count only goes down, and a file with no use left loses its grant |
| Its column in the operator registry, with the default every operation gets | the operator registry | the completeness test: every operation answers the column |
| Its probe at run time, for "uses it in part" | `core/IoLedger.hpp` | the meter in CI runs every registered operation |
| **Every routine that fits is moved onto it in the same PR.** One that is not is on the legacy list, with the reason in the PR | the routines | the legacy list only shrinks |
| Its box, its column in the adoption table, the generated wiring | `documentation/internals/Architecture.md` | `check_engine_map.py` |

The order of work that keeps the build green: the door first, then the key on the ingredient
with every existing user on the legacy list (the build passes, nothing has changed), then the
moves, each one deleting a line of the list.

## 3. A layer gains an ability

When a layer learns something new (the plan learned to give a route its passes at a given
working memory), the routines written before it do not know. That is how most of the old gaps
came about. So an ability arrives as a **new column of the operator registry**:

1. Add the column, with no default. The build then fails on every row.
2. Answer it for every row: the operation uses the ability, or it does not need it and the row
   says why in a few words.
3. Add the probe that checks the answer at run time.
4. Add the column to the adoption table of the engine map.

No row can stay silent, so nobody has to remember to go back.

**An ability is never opt-in.** When the layer learns a cheaper answer or a better route, every
caller gets it from the layer's one entry. It is not a flag a caller passes, and it is not a
virtual function with a default that does nothing. Both leave the old callers where they were:
the structure check gave its free answer only to callers that passed `by_class`, and one of the
others spent 3 h 45 min reading what the class already knew. Where the answer truly differs per
caller or per subclass, it is a question with no default (a required argument, a pure virtual
function), so the build fails until each one has answered.

## 4. A shared layer gains a path

An operation has two halves
([[internals/Architecture|Architecture]], "The two halves of an operation"): its mathematics, in
its own place, and its access half, which is the shared layers'. This rule binds the access half.

**A path inside a shared layer may depend on how the data is stored or selected, never on which
operation asks.** Every path is one cell of a table: access style x storage class. So:

1. The layer's entry takes no argument that names the operation. An operation that needs something
   special states it as an access style ("only the diagonal", "rows once, in order").
2. A new cell comes with a measurement that shows its gain.
3. The same PR moves every caller that fits the cell onto it.

A shortcut that only one operation can use is mathematics: it goes in the operation's own place.

## 5. Moving a routine onto a shared layer

A move is accepted when all four hold:

1. **Same results:** identical values and dtypes.
2. **Nothing added per element or per row.** A fixed cost per call is allowed, and is recorded.
3. **No extra copy.**
4. **Nothing changes when memory is tight** or the data is past the memory.

Show it with the time of old against new at three sizes. A measured slowdown caused by the move is
not accepted, and no shortcut may be lost: a structured class reads and computes no more than before.
The old path is deleted in the same PR.

A fix for memory, disk or Windows behaviour is done only when it is confirmed at real size on the
reference PC, not on a cloud reproduction.

## 6. Prove that the lock bites

A lock nobody has tried to break is a comment. Before the PR is opened:

1. Write the bypass the lock is for, the way a hurried author would, in a file of
   `cmake/enforcement/`. It must fail to compile, for the lock's reason: read the compiler's
   message once, do not trust the exit code alone.
2. Write its control: the same statement where it is allowed. It must compile. Without it, a
   typing mistake in the violation would pass for a working lock.
3. Weaken the lock on purpose (remove the key from the accessor, add the file to the list). The
   configure step must now fail, naming the planted violation. Put it back.
4. For a registry column: run an operation that breaks the default with the meter on. It must be
   reported.

## 7. What the compiler's lists prove

Two one-off checks listed the places that go around the layers from the compiler's own output, not
from a text search. `CLAUDE.md` says where those lists and scripts are. The first of them, for every marked
door, runs on each engine change since 29 December 2026 (`tools/check_doors.py`, `LAYER_ENFORCEMENT.md` §2.6).

| Check | Proves | Does not prove |
|---|---|---|
| **Who touches stored values** | every use, in the code the compilers built, of a door to stored values (an address, or a single element read or written) is on the list | that each verdict is right (a person read the lines); that a shared loop is fast for every shape (narrow matrices were found by timing); arithmetic copied by hand; Python loops, which were searched |
| **The other layers** | for some layers, such as dtype comparisons, file calls and threads, that every place is on the list | for the rest, such as dtype rules, bit loops and scratch memory, it is a search or covers only what was run |

## 8. The guards have guards

The keys, the planted cases, the table of locks and the checks themselves are the **guard
files** (`GUARDS` in `tools/check_layers.py`). Two sign-offs govern them, and both belong to
the project's owner. A thread asks with its reason. It never gives one itself.

| Sign-off | Needed when a PR | Why |
|---|---|---|
| the label `layer-guards` | changes a guard file | a guard changes on purpose, in the open |
| Bror's approval (the status "Bror's sign-off", yellow until then: [[dev/design/SIGNOFF]]) | adds a file to a legacy list, raises a bypass count, adds a layer with an open lock, opens or removes a lock (a declared exception) | the lists and counts only shrink, and an exception must not become every new operation's route |

`.github/workflows/layer-guards.yml` and `bror-signoff.yml` run from the base branch's copy of
the tools, so a PR cannot change the check that judges it. Every use of the label is written to
the issue "Layer guards: labels used".

## 9. What this does not do

No scheme stops a person with write access who sets out to defeat it. This one makes sure that
going past a layer is never an accident and never quiet: it takes a change to a guard file, a
label that is not the author's to give, and a line in a log the project's owner reads.

Every layer has something that blocks a new way around it, and `check_layers.py` refuses one that has
not. A single lock listed as `open` in the scorecard is a way past that only shows at run time: it says
which phase locks it, and the review holds it until then. A layer listed as `none` has no way around
that changes a result: its reason is Bror's to approve.
