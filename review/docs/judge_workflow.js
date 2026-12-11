export const meta = {
  name: 'docs-newcomer-judges',
  description: 'Newcomer judges grade every guide section by section; the poorest sections are rewritten and judged again',
  phases: [
    { title: 'Judge', detail: 'newcomers to causal sets and PyCauset grade each section' },
    { title: 'Rewrite', detail: 'the poorest-scoring sections, from the judges\u2019 comments' },
    { title: 'Rejudge', detail: 'fresh judges grade the rewritten pages' },
  ],
}

const BRIEF = 'review/docs/WRITER_BRIEF.md'
const BATCHES = args.batches            // arrays of page paths
const THRESHOLD = args.threshold || 7   // a section below this is rewritten

const DEFAULT_PERSONA = `You are reading the PyCauset documentation for the first time. Who you are: you know Python and have used NumPy for arrays and a little linear algebra (solving systems, eigenvalues). You have never heard of causal sets or causal set theory, and you have never used PyCauset. You are curious, but you have limited patience: you stop reading where a page wastes your time, assumes what you don't know, or shows off instead of helping.`
const PERSONA = args.persona || DEFAULT_PERSONA  // a round may judge as another reader

const GRADES = {
  type: 'object',
  properties: {
    pages: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          page: { type: 'string' },
          overall: { type: 'number', description: '1-10' },
          sections: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                heading: { type: 'string', description: 'the ## heading, or "(opening)" for the text before the first' },
                score: { type: 'number', description: '1-10: 10 = I understood it, it told me what I needed, its examples were simple and showed something I care about; 1 = lost me or wasted my time' },
                problems: { type: 'array', items: { type: 'string' }, description: 'quote the words, say what went wrong for you' },
              },
              required: ['heading', 'score', 'problems'],
            },
          },
        },
        required: ['page', 'overall', 'sections'],
      },
    },
  },
  required: ['pages'],
}

const DONE = {
  type: 'object',
  properties: { page: { type: 'string' }, rewritten: { type: 'array', items: { type: 'string' } }, snippets_pass: { type: 'boolean' }, notes: { type: 'string' } },
  required: ['page', 'rewritten', 'snippets_pass'],
}

function judgePrompt(pages, round) {
  return `${PERSONA}

Read these pages in this order, each whole, as that reader (they render as Markdown on a website; [[...]] are links to other pages, \`\`\`pycon blocks are interactive Python sessions): ${JSON.stringify(pages)} (repo: C:/Users/ireal/Documents/Projects/pycauset).
Grade every section of every page (each ## heading, plus the opening before the first heading) from 1 to 10, honestly and strictly: a 7 means "fine, I'd keep reading", a 9 means "this was a pleasure". For each section below 9, quote what went wrong for you: jargon used before it is explained (sprinkle, Minkowski diamond, interval, link, layer, Myrheim-Meyer, Pauli-Jordan, dtype tiers, views...), examples with complicated setup or that show internals instead of a result you care about, detail that is there for the developers rather than for you, showing off, missing "why would I want this", walls of text, things that contradict each other. Do not edit files. ${round > 1 ? 'These pages were rewritten after an earlier judge marked them down; judge them fresh.' : ''}`
}

function rewritePrompt(page, low) {
  return `Read the brief: ${BRIEF} (and Documentation Protocol section 4). Newcomer judges (Python/NumPy users who have never seen causal sets or PyCauset) graded ${page} section by section; these sections scored below ${THRESHOLD} out of 10:
${JSON.stringify(low, null, 1)}
Rewrite those sections (and only what else they force) so that reader understands them and wants to keep reading: explain each causal-set or PyCauset term at first use in one plain sentence or link the page that does, show a simple example whose result matters, cut what is there for developers. Keep facts correct (run code with PYTHONPATH=python), follow every rule of the brief, run the page's doc test (tests/engine/test_doc_snippets.py -k "<file stem>") and make it pass. Do not touch other files; no builds, no git commands that change state.`
}

phase('Judge')
const graded = (await parallel(BATCHES.map((b, i) => () =>
  agent(judgePrompt(b, 1), { label: `judge:${i}`, phase: 'Judge', schema: GRADES, model: 'sonnet', effort: 'medium' })))).filter(Boolean)
const allPages = graded.flatMap(g => g.pages)
const lowByPage = {}
for (const p of allPages) {
  const low = p.sections.filter(s => s.score < THRESHOLD)
  if (low.length) lowByPage[p.page] = low
}
const targets = Object.keys(lowByPage)
log(`${allPages.length} pages graded; ${targets.length} have sections below ${THRESHOLD}`)

phase('Rewrite')
const rewritten = await parallel(targets.map(page => () =>
  agent(rewritePrompt(page, lowByPage[page]), { label: `rewrite:${page.split('/').pop()}`, phase: 'Rewrite', schema: DONE, effort: 'medium' })))

phase('Rejudge')
const reBatches = []
for (let i = 0; i < targets.length; i += 3) reBatches.push(targets.slice(i, i + 3))
const regraded = (await parallel(reBatches.map((b, i) => () =>
  agent(judgePrompt(b, 2), { label: `rejudge:${i}`, phase: 'Rejudge', schema: GRADES, model: 'sonnet', effort: 'medium' })))).filter(Boolean)

return { first: allPages, rewritten: rewritten.filter(Boolean), second: regraded.flatMap(g => g.pages) }
