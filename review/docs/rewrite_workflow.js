export const meta = {
  name: 'docs-reader-first',
  description: 'Rewrite the guides for the reader, then a newcomer critic per group, then fix the critique',
  phases: [
    { title: 'Rewrite', detail: 'one writer per group of guides' },
    { title: 'Critique', detail: 'a newcomer reads each page and lists violations' },
    { title: 'Fix', detail: 'apply the critique' },
  ],
}

const BRIEF = 'review/docs/WRITER_BRIEF.md'
const G = 'documentation/guides/'
const H = 'documentation/guides/howto/'
const GROUPS = [
  { key: 'userguide', files: [G + 'User Guide.md', G + 'index.md'] },
  { key: 'matrix', files: [G + 'Matrix Guide.md', G + 'Vector Guide.md'] },
  { key: 'numpy-diff', files: [G + 'NxM Support.md', G + 'Value Bounds.md', G + 'Differences from NumPy.md'] },
  { key: 'lazy', files: [G + 'Lazy Evaluation.md', G + 'Performance Guide.md', G + 'Advanced Usage.md'] },
  { key: 'storage', files: [G + 'Storage and Memory.md', G + 'Saving and Loading Data.md', G + 'The PyCauset File Format.md'] },
  { key: 'linalg', files: [G + 'Linear Algebra Operations.md', G + 'Numpy Integration.md'] },
  { key: 'causets', files: [G + 'Causal Sets.md', G + 'Analyzing a Causal Set.md'] },
  { key: 'pj-vis', files: [G + 'Pauli-Jordan.md', G + 'Visualization.md', G + 'Examples.md'] },
  { key: 'howto-a', files: [H + 'index.md', H + 'Eigenvalues.md', H + 'Solve a Linear System.md', H + 'Invert or Factor a Matrix.md', H + 'Norms Rank and Reductions.md', H + 'Build a Structured Matrix.md', H + 'Choose a dtype.md', H + 'Convert to and from NumPy.md'] },
  { key: 'howto-b', files: [H + 'Save and Reload.md', H + 'Bigger than RAM.md', H + 'Time an Operation.md', H + 'Progress and Ctrl-C.md', H + 'Threads and Memory.md', H + 'Sprinkle a Causal Set.md', H + 'Intervals Chains and Layers.md', H + 'Pauli-Jordan Spectrum.md'] },
]

const DONE = {
  type: 'object',
  properties: {
    pages: { type: 'array', items: { type: 'string' } },
    snippets_pass: { type: 'boolean' },
    notes: { type: 'string' },
  },
  required: ['pages', 'snippets_pass', 'notes'],
}
const CRITIQUE = {
  type: 'object',
  properties: {
    issues: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          page: { type: 'string' },
          quote: { type: 'string', description: 'the exact words or code line' },
          problem: { type: 'string', description: 'relevance / quantity / manner / durability / setup / rhetoric / unlinked / wrong: and why, for a newcomer' },
          fix: { type: 'string' },
        },
        required: ['page', 'quote', 'problem', 'fix'],
      },
    },
    verdict: { type: 'string', description: 'per page: would a newcomer enjoy and understand it? one line each' },
  },
  required: ['issues', 'verdict'],
}

function writePrompt(g) {
  return `Read the brief, whole: ${BRIEF}. Then rewrite these pages of the PyCauset documentation so they meet it: ${JSON.stringify(g.files)}.
For each page: read it, decide what this page's reader came for, and rewrite it around that: cut what does not serve them, move caveats where they belong (a link is enough), turn print-and-comment examples into \`\`\`pycon sessions with real output, simplify every setup, use .dot(), link every PyCauset name in prose to its API page. Keep the facts correct (run things to check). Keep the page's scope; don't shrink a reference-like page into a stub, and don't pad.
Return the structured result (notes: anything the session must know, e.g. code that looks wrong).`
}
function critiquePrompt(g) {
  return `You are a physicist who has never used PyCauset, reading its documentation for the first time. Read the brief that the writers followed: ${BRIEF}, then the Documentation Protocol section it names. Then read these pages as that newcomer: ${JSON.stringify(g.files)}.
List every place that fails the brief: a sentence there because the writer worked on it, not because you need it; showing off (numbers, class names, feature lists in an introduction); the wrong form (print-and-comment instead of a session, @ instead of .dot, settings in passing); time-relative words; a setup more complicated than the point; rhetoric or claims about what physics matters; an em or en dash; a PyCauset name in prose without a link; anything unclear or that assumes knowledge you don't have yet; anything wrong (check by running small code with PYTHONPATH=python). Quote exactly. Be strict: the maintainer found many such issues in three pages. Do not edit files.`
}
function fixPrompt(g, crit) {
  return `Read the brief: ${BRIEF}. A newcomer critic reviewed these pages: ${JSON.stringify(g.files)}. Apply every issue below that is right (skip one only if it is wrong, and say why in notes), then run the doc test for each page and make it pass. Critique:
${JSON.stringify(crit, null, 1)}`
}

const results = await pipeline(
  GROUPS,
  g => agent(writePrompt(g), { label: `write:${g.key}`, phase: 'Rewrite', schema: DONE, effort: 'medium' }),
  (w, g) => agent(critiquePrompt(g), { label: `critic:${g.key}`, phase: 'Critique', schema: CRITIQUE, model: 'sonnet', effort: 'medium' }),
  (c, g) => agent(fixPrompt(g, c), { label: `fix:${g.key}`, phase: 'Fix', schema: DONE, model: 'sonnet', effort: 'medium' })
    .then(f => ({ group: g.key, critique_count: c ? c.issues.length : null, verdict: c ? c.verdict : null, fix: f })),
)
return results
