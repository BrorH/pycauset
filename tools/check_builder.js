// The causal set builder (python/pycauset/_web/builder.html) in a headless browser, on a desktop
// and a phone: draws a set by clicks / taps and drags, checks the page's analysis, and with a
// pc.draw session sends the set back. Run by tests/engine/test_draw.py where Node and Playwright
// are installed:  node tools/check_builder.js [url] [--send] [--shots dir]
const { chromium, devices } = require('playwright');
const path = require('path');

const args = process.argv.slice(2);
const send = args.includes('--send');
const shots = args.includes('--shots') ? args[args.indexOf('--shots') + 1] : null;
const url = args.find((a) => /^(https?|file):/.test(a)) ||
  'file://' + path.resolve(__dirname, '..', 'python', 'pycauset', '_web', 'builder.html');

function check(cond, what) { if (!cond) { console.error('FAIL: ' + what); process.exitCode = 1; } }

(async () => {
  const browser = await chromium.launch(process.env.PYCAUSET_CHROMIUM ? { executablePath: process.env.PYCAUSET_CHROMIUM } : {});
  const runs = send ? [['desktop', { viewport: { width: 1280, height: 800 } }]]
                    : [['desktop', { viewport: { width: 1280, height: 800 } }], ['phone', devices['iPhone 13']]];
  for (const [name, opts] of runs) {
    const ctx = await browser.newContext(opts);
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(String(e)));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto(url);
    await page.waitForTimeout(200);
    const analysis = () => page.evaluate(() => {
      const A = window.__builder.analysis;
      return { n: A.n, relations: A.relations, links: A.links.length, chain: A.chain.length,
               C: A.C.map((r) => Array.from(r).join('')).join('/') };
    });
    // Draw: three points, 0 < 1 < 2 by two drags.
    await page.click('#clear');
    const box = await page.locator('#canvas').boundingBox();
    const at = (fx, fy) => [box.x + box.width * fx, box.y + box.height * fy];
    const pts = [at(0.5, 0.8), at(0.4, 0.5), at(0.6, 0.25), at(0.75, 0.5)];
    for (const [x, y] of pts) { if (name === 'phone') await page.touchscreen.tap(x, y); else await page.mouse.click(x, y); }
    await page.click('#t-rel');
    for (const [p, q] of [[0, 1], [1, 2], [0, 3]]) {
      await page.mouse.move(...pts[p]); await page.mouse.down(); await page.mouse.move(...pts[q], { steps: 6 }); await page.mouse.up();
    }
    let a = await analysis();
    check(a.n === 4 && a.relations === 4 && a.links === 3 && a.chain === 3, `${name}: drawn set ${JSON.stringify(a)}`);
    // A cycle is refused.
    await page.mouse.move(...pts[2]); await page.mouse.down(); await page.mouse.move(...pts[0], { steps: 6 }); await page.mouse.up();
    check((await analysis()).relations === 4, `${name}: a cycle was accepted`);
    // Undo the last relation, redo it.
    await page.click('#undo');
    check((await analysis()).relations === 3, `${name}: undo`);
    await page.click('#redo');
    check((await analysis()).relations === 4, `${name}: redo`);
    // The code names the matrix.
    const code = await page.inputValue('#code');
    check(code.includes('pc.causal_matrix([') && code.includes('c = pc.causet(C)'), `${name}: code`);
    if (send) {
      await page.click('#send');
      await page.waitForTimeout(300);
      check((await page.textContent('body')).includes('Sent to Python'), 'send');
    } else {
      // Light cones: the sprinkle example.
      await page.selectOption('#preset', 'sprinkle');
      a = await analysis();
      check(a.n === 30 && a.relations === 197 && a.links === 58 && a.chain === 7, `${name}: sprinkle ${JSON.stringify(a)}`);
      // A matrix in another labelling.
      await page.fill('#importbox', '[[0,0,1],[1,0,1],[0,0,0]]');
      await page.click('#import');
      a = await analysis();
      check(a.C === '011/001/000', `${name}: import ${JSON.stringify(a)}`);
      if (shots) await page.screenshot({ path: path.join(shots, `builder-${name}.png`), fullPage: name === 'phone' });
    }
    check(errors.length === 0, `${name}: page errors ${errors}`);
    await ctx.close();
  }
  await browser.close();
  if (!process.exitCode) console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
