# Docs Dogfooding

The protocols are only complete once someone has used them. So before each release, a fresh
agent (or a contributor new to the area) builds **one new thing from the documentation alone**,
logs every guess it had to make, and the same PR fixes the documentation for each guess. The
first round, cumsum, found 15 gaps in a protocol that had just been audited
(the log: `documentation/dev/DOGFOOD_LOG.md`).

## When

Once per release, before the release checklist's first step
([[project/protocols/Release Process|Release Process]]), and again after a change to a protocol
that a whole kind of addition depends on (a new family, a new storage route).

## What to build

Rotate the kind each time, so every protocol gets used. The order:

1. a new operation in an existing family (element-wise or binary)
2. a reduction, or a new family (cumsum, the scan family, was this kind)
3. a dtype ([[project/protocols/Adding Types|Adding Types]])
4. a structure (Adding Types)
5. a view
6. a causal-set addition: a space, a question or a representation
   ([[internals/Order Layer|Order Layer]], "Extending it")

Pick something the project wants anyway, from the plan of record or the R2 scope, so the work
is real. The log names the kind that is due next.

## How

1. **The brief.** The agent gets `CLAUDE.md`, the documentation and the code, and the rule: when
   the documents do not answer a question, it does not ask. It finds the answer in the code,
   writes down the guess, and goes on. It does not read earlier rounds' logs or PRs, so the
   round tests the documents and not what someone remembers.
2. **The guess log.** Every guess, contradiction, or rule found only in code goes in the PR
   description under **What the docs missed**, one numbered entry each, in this form:

   ```
   N. **<What was missing, in one line.>** <Where the documents sent you (file and section),
      what you found instead (file, function, or test), and what it decided in your work.>
      *Fixed:* <the document and section changed>. (Or: *Not fixed:* <why, and where it is
      tracked>.)
   ```

   A rule that a check could enforce gets its check, or the entry says why not
   ([[project/protocols/Adding Operations|Adding Operations]] §1b, "what catches a miss").
3. **The fixes go in the same PR** as the addition, so the next reader finds the documents
   already right. A guess that needs a decision is put to the project's owner, and the decision is
   written into the protocol.
4. **The log.** The PR adds one entry to `documentation/dev/DOGFOOD_LOG.md`: the date, the
   kind, what was built, the PR, the number of gaps, and the themes. It also moves "next due" to
   the following kind.

## Reading the trend

The number of gaps per round is the documentation's own test result. It should fall for a
kind that has been done before. If a round finds many gaps in one system (memory and disk,
say), that system's protocol needs a rewrite, not more patches.
