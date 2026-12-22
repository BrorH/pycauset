// The causal set builder (python/pycauset/_web/builder.html) in a headless browser, on a desktop
// and a phone: draws a set by clicks / taps and drags, checks the page's analysis, and with a
// pc.build session sends the set back. Run by tests/engine/test_build.py where Node and Playwright
// are installed:  node tools/check_builder.js [url] [--send] [--shots dir]
const { chromium, devices } = require('playwright');
const path = require('path');

const args = process.argv.slice(2);
const send = args.includes('--send');
const shots = args.includes('--shots') ? args[args.indexOf('--shots') + 1] : null;
const saves = args.includes('--saves') ? args[args.indexOf('--saves') + 1] : null;  // --send: download the .pycauset files here
// --files cases.json dir: write the page's .pycauset file of each case ({name, what, C, points,
// labels}) into dir (tests/engine/test_build.py compares them with the engine's), and stop.
const files = args.includes('--files') ? args.slice(args.indexOf('--files') + 1, args.indexOf('--files') + 3) : null;
// --open paths.json out.json: open each .pycauset file in the page (as Load .pycauset file does)
// and write what the page then holds (tests/engine/test_build.py compares it with the engine's).
const opens = args.includes('--open') ? args.slice(args.indexOf('--open') + 1, args.indexOf('--open') + 3) : null;
const fileUrl = 'file://' + path.resolve(__dirname, '..', 'python', 'pycauset', '_web', 'builder.html');
const url = args.find((a) => /^(https?|file):/.test(a)) || fileUrl;

function check(cond, what) { if (!cond) { console.error('FAIL: ' + what); process.exitCode = 1; } }

(async () => {
  const browser = await chromium.launch(process.env.PYCAUSET_CHROMIUM ? { executablePath: process.env.PYCAUSET_CHROMIUM } : {});
  if (opens) {
    const fs = require('fs');
    const page = await browser.newPage();
    await page.goto(url);
    const out = [];
    for (const file of JSON.parse(fs.readFileSync(opens[0], 'utf8'))) {
      out.push(await page.evaluate((bytes) => {
        const B = window.__builder;
        try {
          const kind = B.openFile(Uint8Array.from(bytes)), A = B.analysis, P = B.state.points;
          const byNat = A.order;  // natural index -> point
          return { kind, mode: B.state.mode, n: A.n, M: A.M.map((r) => Array.from(r)), keep: B.options.keep,
                   labels: byNat.map((v) => A.name[v]), names: byNat.map((v) => (P[v].tag != null ? P[v].tag : null)),
                   points: B.state.mode === 'cone' ? byNat.map((v) => [P[v].t, P[v].x]) : null };
        } catch (e) { return { error: e.message }; }
      }, Array.from(fs.readFileSync(file))));
    }
    fs.writeFileSync(opens[1], JSON.stringify(out));
    await browser.close();
    console.log('ok');
    return;
  }
  if (files) {
    const fs = require('fs');
    const page = await browser.newPage();
    await page.goto(url);
    for (const c of JSON.parse(fs.readFileSync(files[0], 'utf8'))) {
      const bytes = await page.evaluate(({ what, C, points, labels, names }) => Array.from(what === 'matrix'
        ? window.__builder.PycausetFile.matrix(C) : window.__builder.PycausetFile.causalSet(C, points, labels, names)), c);
      fs.writeFileSync(path.join(files[1], c.name + '.pycauset'), Buffer.from(bytes));
    }
    await browser.close();
    console.log('ok');
    return;
  }
  const runs = send ? [['desktop', { viewport: { width: 1280, height: 800 } }]]
                    : [['desktop', { viewport: { width: 1280, height: 800 } }], ['phone', devices['iPhone 13']]];
  for (const [name, opts] of runs) {
    const phone = name === 'phone';
    const ctx = await browser.newContext(opts);
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(String(e)));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto(url);
    await page.waitForTimeout(200);
    const analysis = () => page.evaluate(() => {
      const A = window.__builder.analysis;
      return { n: A.n, relations: A.relations, links: A.links.length, chain: A.chain.length, natural: A.natural,
               C: A.C.map((r) => Array.from(r).join('')).join('/'), names: A.name };
    });
    // A share link opens the same set (same order, labels and mode) on a fresh page.
    const roundTrip = async (what) => {
      const link = await page.evaluate(() => window.__builder.shareLink());
      const fresh = await browser.newContext();  // no stored set or options
      const other = await fresh.newPage();
      await other.goto(fileUrl + link.slice(link.indexOf('#')));  // the page alone (a link never opens a Python session)
      await other.waitForFunction(() => !location.hash);
      await other.waitForTimeout(100);
      const source = await other.evaluate(() => [document.getElementById('source').hidden, document.getElementById('sourcekind').textContent,
                                                 document.getElementById('sourcetext').textContent]);
      check(!source[0] && source[1] === 'Loaded from URL' && source[2].endsWith(link.slice(link.indexOf('#'))), `${what}: says it came from the URL ${JSON.stringify(source)}`);
      const there = await other.evaluate(() => { const A = window.__builder.analysis; return { mode: window.__builder.state.mode, n: A.n,
        C: A.C.map((r) => Array.from(r).join('')).join('/'), names: A.name.join(), keep: window.__builder.options.keep }; });
      const here = await page.evaluate(() => { const A = window.__builder.analysis; return { mode: window.__builder.state.mode, n: A.n,
        C: A.C.map((r) => Array.from(r).join('')).join('/'), names: A.name.join(), keep: window.__builder.options.keep }; });
      check(JSON.stringify(there) === JSON.stringify(here) && link.startsWith('https://brorh.github.io/pycauset/builder/#set='),
            `${name}: share link of ${what}: ${JSON.stringify([here, there, link.length])}`);
      await fresh.close();
    };
    const box = await page.locator('#canvas').boundingBox();
    const at = (fx, fy) => [box.x + box.width * fx, box.y + box.height * fy];
    const tap = async ([x, y]) => { if (phone) await page.touchscreen.tap(x, y); else await page.mouse.click(x, y); };
    // A point is added by a double-click (a double-tap) on the background.
    const add = async ([x, y]) => { if (phone) { await page.touchscreen.tap(x, y); await page.touchscreen.tap(x, y); } else await page.mouse.dblclick(x, y); };
    // On a phone the panels live in sheets under the drawing: a step on one of their parts opens
    // its sheet first and shuts it after (unless the step itself moved to another), so the
    // drawing is back at its size for the next tap.
    if (phone) {
      const openSheet = () => page.evaluate(() => { const m = document.querySelector('main'); return m.classList.contains('sheet-open') ? m.dataset.sheet : null; });
      const inSheet = async (sel, fn) => {
        const s = await page.evaluate((q) => { const e = document.querySelector(q), p = e && e.closest('#sheetin > *');
          return p ? { build: 'build', viewbox: 'view', results: 'results' }[p.id] || null : null; }, sel);
        const was = s && await openSheet();
        if (!s || was === s) return fn();
        await page.evaluate((n) => window.__builder.sheet(n), s); await page.waitForTimeout(320);
        const r = await fn();
        if (await openSheet() === s) { await page.evaluate((n) => window.__builder.sheet(n), was); await page.waitForTimeout(320); }
        return r;
      };
      for (const m of ['click', 'fill', 'isVisible', 'isChecked', 'textContent', 'getAttribute']) {
        const f = page[m].bind(page);
        page[m] = (sel, ...rest) => inSheet(sel, () => f(sel, ...rest));
      }
    }
    const click = (sel) => page.click(sel);
    // Raw touches (Playwright's touchscreen only taps).
    const cdp = phone ? await ctx.newCDPSession(page) : null;
    const touch = (type, points) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: points.map(([x, y], id) => ({ x, y, id })) });
    // Relate p < q: a right-button drag on a desktop, a double-tap and drag on a phone.
    const relate = async (p, q) => {
      if (phone) {
        await touch('touchStart', [p]); await touch('touchEnd', []); await page.waitForTimeout(60);
        await touch('touchStart', [p]);
        for (let k = 1; k <= 6; k++) await touch('touchMove', [[p[0] + (q[0] - p[0]) * k / 6, p[1] + (q[1] - p[1]) * k / 6]]);
        await touch('touchEnd', []);
        await page.waitForTimeout(420);  // not the start of the next double-tap
        return;
      }
      await page.mouse.move(...p); await page.mouse.down({ button: 'right' });
      await page.mouse.move(...q, { steps: 6 }); await page.mouse.up({ button: 'right' });
    };

    // The gestures card shows on a first visit; "?" brings it back.
    check(await page.isVisible('#help'), `${name}: the gestures on a first visit`);
    await page.click('#helpclose');
    await page.click('#helpbtn');
    check(await page.isVisible('#help'), `${name}: ? shows the gestures`);
    await page.click('#helpbtn');
    check(!(await page.isVisible('#help')), `${name}: ? hides them`);

    // Draw four points, then 0 < 1 < 2 and 0 < 3.
    await page.click('#clear');
    const pts = [at(0.5, 0.8), at(0.4, 0.5), at(0.6, 0.25), at(0.75, 0.5)];
    await tap(pts[0]);
    check((await analysis()).n === 0, `${name}: a single click added a point`);
    await page.waitForTimeout(450);
    for (const p of pts) await add(p);
    for (const [p, q] of [[0, 1], [1, 2], [0, 3]]) await relate(pts[p], pts[q]);
    let a = await analysis();
    check(a.n === 4 && a.relations === 4 && a.links === 3 && a.chain === 3, `${name}: drawn set ${JSON.stringify(a)}`);
    check(JSON.stringify(a.names) === '[0,1,3,2]', `${name}: natural labels ${a.names}`);
    // A cycle is refused.
    await relate(pts[2], pts[0]);
    check((await analysis()).relations === 4, `${name}: a cycle was accepted`);
    // Undo the last relation, redo it.
    await page.click('#undo');
    check((await analysis()).relations === 3, `${name}: undo`);
    await page.click('#redo');
    check((await analysis()).relations === 4, `${name}: redo`);
    await roundTrip('the drawn set');
    // A link whose relations have a cycle is refused.
    const refused = await page.evaluate(async () => {
      const z = new Uint8Array(await new Response(new Blob([JSON.stringify({ v: 1, m: 'rel', q: 1e6, p: [0, 0, 0, 1], e: [0, 1, 1, 0] })]).stream()
        .pipeThrough(new CompressionStream('deflate-raw'))).arrayBuffer());
      const t = btoa(String.fromCharCode(...z)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
      try { await window.__builder.openShared(t); return 'opened'; } catch (e) { return e.message; }
    });
    check(refused === 'its relations have a cycle' && (await analysis()).n === 4, `${name}: a cyclic link ${refused}`);
    // The interval: a point, then Shift+click (on a phone, a tap) a second; 1 lies between 0 and 2.
    await tap(pts[0]);
    await page.waitForTimeout(450);
    if (phone) await tap(pts[2]);
    else { await page.keyboard.down('Shift'); await page.mouse.click(...pts[2]); await page.keyboard.up('Shift'); }
    const between = await page.evaluate(() => [...document.querySelectorAll('#stats tr.pick')].map((r) => r.textContent));
    check(between.length === 1 && /^Between .* and .*1$/.test(between[0]), `${name}: the interval ${JSON.stringify(between)}`);
    check(!(await page.$('#o-two')), `${name}: no interval option`);
    await page.waitForTimeout(450);
    await tap(at(0.1, 0.9));
    await page.waitForTimeout(450);
    check((await page.$$('#stats tr.pick')).length === 0 && (await analysis()).n === 4, `${name}: a click on the background clears`);
    // The matrix: every 1 drawn alike (link or implied by transitivity), every 0 (the diagonal too) empty.
    const cells = await page.evaluate(() => {
      const cv = document.getElementById('matrix'), g = cv.getContext('2d'), c = cv._cell, n = window.__builder.analysis.n;
      const px = (i, j) => Array.from(g.getImageData(j * c + c / 2 | 0, i * c + c / 2 | 0, 1, 1).data).join();
      return { link: px(0, 1), implied: px(0, 3), zero: px(1, 0), diag: px(0, 0) };
    });
    check(cells.link === cells.implied && cells.zero === cells.diag && cells.link !== cells.zero && !(await page.$('#legend')), `${name}: matrix cells ${JSON.stringify(cells)}`);
    // What Copy copies: the matrix alone.
    check(await page.isVisible('#save-set') && !(await page.isVisible('#savenote')), `${name}: the save buttons`);
    const text = await page.textContent('#code');
    check(text === '[[0, 1, 1, 1],\n [0, 0, 0, 1],\n [0, 0, 0, 0],\n [0, 0, 0, 0]]', `${name}: matrix text ${JSON.stringify(text)}`);

    // Hovering a matrix cell marks its two elements and their relation in the drawing.
    if (!phone) {
      const mb = await page.locator('#matrix').boundingBox(), cell = mb.width / 4;
      await page.mouse.move(mb.x + 2.5 * cell, mb.y + 0.5 * cell);  // row 0, column 2: 0 < 2
      const marks = await page.evaluate(() => document.querySelectorAll('#canvas circle[fill-opacity="0.18"]').length +
                                              document.querySelectorAll('#canvas line[stroke-opacity="0.22"]').length);
      check(marks === 3 && (await page.textContent('#matrixinfo')).startsWith('0 < 2'), `${name}: matrix hover ${marks}`);
      await page.mouse.move(5, 5);
    }

    // Zoom: the scroll wheel (a pinch on a phone) about a point, which stays put; a drag on the
    // background pans; Reset zoom goes back.
    const getView = () => page.evaluate(() => window.__builder.view);
    const p0 = await page.evaluate(() => window.__builder.state.points[0]);
    const screenOf = () => page.evaluate(() => { const r = document.querySelector('#canvas circle[data-p="0"]').getBoundingClientRect();
      return [r.left + r.width / 2, r.top + r.height / 2]; });
    const before0 = await screenOf();
    if (phone) {
      const m = at(0.5, 0.5);
      await touch('touchStart', [[m[0] - 40, m[1]], [m[0] + 40, m[1]]]);
      for (let k = 1; k <= 5; k++) await touch('touchMove', [[m[0] - 40 - 12 * k, m[1]], [m[0] + 40 + 12 * k, m[1]]]);
      await touch('touchEnd', []);
    } else {
      await page.mouse.move(...before0); await page.mouse.wheel(0, -400); await page.waitForTimeout(50);
    }
    let view = await getView();
    check(view.zoom > 1.5, `${name}: zoom ${JSON.stringify(view)}`);
    if (!phone) {
      const after0 = await screenOf();
      check(Math.hypot(after0[0] - before0[0], after0[1] - before0[1]) < 1.5, `${name}: the point under the wheel stays ${before0} ${after0}`);
      const n0 = (await analysis()).n, bg = at(0.08, 0.1);
      await page.mouse.move(...bg); await page.mouse.down(); await page.mouse.move(bg[0] + 60, bg[1] + 30, { steps: 5 }); await page.mouse.up();
      const panned = await getView();
      check((await analysis()).n === n0 && Math.abs((panned.panX - view.panX) * view.ui - 60) < 1 && Math.abs((panned.panY - view.panY) * view.ui - 30) < 1,
            `${name}: a background drag pans ${JSON.stringify([view, panned])}`);
    }
    await click('#fit');
    view = await getView();
    check(view.zoom === 1 && view.panX === 0 && view.panY === 0, `${name}: reset zoom`);
    check(p0.x === (await page.evaluate(() => window.__builder.state.points[0])).x, `${name}: zooming moved no point`);
    // The magnifiers zoom in and out about the middle; out stops at the smallest zoom.
    await click('#zoomin'); await click('#zoomin');
    view = await getView();
    check(Math.abs(view.zoom - 1.5625) < 1e-9 && await page.isVisible('#fit'), `${name}: zoom in ${JSON.stringify(view)}`);
    await click('#zoomout');
    check(Math.abs((await getView()).zoom - 1.25) < 1e-9, `${name}: zoom out`);
    for (let k = 0; k < 10 && !(await page.isDisabled('#zoomout')); k++) await click('#zoomout');
    check((await getView()).zoom === 0.25 && await page.isDisabled('#zoomout') && !(await page.isDisabled('#zoomin')), `${name}: zoom out stops at 0.25`);
    if (!phone) { await page.keyboard.press('0'); await page.keyboard.press('+'); check((await getView()).zoom === 1.25, `${name}: + zooms in`); }
    await click('#fit');

    if (send) {
      // Keep the labels and move point 3 (label 2) to the top: it keeps label 2.
      await click('#o-keep');
      await page.mouse.move(...pts[3]); await page.mouse.down(); await page.mouse.move(...at(0.75, 0.15), { steps: 6 }); await page.mouse.up();
      a = await analysis();
      check(JSON.stringify(a.names) === '[0,1,3,2]', `send: kept labels ${a.names}`);
      if (saves) {
        for (const [button, file] of [['#save-matrix', 'causal_matrix.pycauset'], ['#save-set', 'causal_set.pycauset']]) {
          const [download] = await Promise.all([page.waitForEvent('download'), page.click(button)]);
          check(download.suggestedFilename() === file, `send: ${download.suggestedFilename()}`);
          await download.saveAs(path.join(saves, file));
        }
      }
      await page.click('#send');
      await page.waitForTimeout(300);
      check((await page.textContent('body')).includes('Sent to Python'), 'send');
    } else {
      // Double-click (double-tap) a point deletes it.
      if (phone) { await page.touchscreen.tap(...pts[3]); await page.touchscreen.tap(...pts[3]); }
      else await page.mouse.dblclick(...pts[3]);
      a = await analysis();
      check(a.n === 3 && a.relations === 3, `${name}: double-click delete ${JSON.stringify(a)}`);
      await page.click('#undo');
      check((await analysis()).n === 4, `${name}: undo the delete`);
      if (!phone) {  // a double-click held and dragged relates (3 < 2 is not drawn yet)
        await page.mouse.click(...pts[3]);
        await page.mouse.move(...pts[3]); await page.mouse.down(); await page.mouse.move(...pts[2], { steps: 6 }); await page.mouse.up();
        check((await analysis()).relations === 5, `${name}: double-click and drag relates`);
        await page.click('#undo');
        check((await analysis()).relations === 4, `${name}: undo the relation`);
      }
      // Moving a point relabels it; with "keep labels" it keeps its label.
      const move = async (p, q) => { await page.mouse.move(...p); await page.mouse.down(); await page.mouse.move(...q, { steps: 6 }); await page.mouse.up(); };
      await move(pts[3], at(0.75, 0.15));
      check(JSON.stringify((await analysis()).names) === '[0,1,2,3]', `${name}: moved, relabelled`);
      await move(at(0.75, 0.15), pts[3]);
      await click('#o-keep');
      await move(pts[3], at(0.75, 0.15));
      check(JSON.stringify((await analysis()).names) === '[0,1,3,2]', `${name}: moved, labels kept`);
      await click('#o-keep');  // off: the switch itself changes no label (the next change does)
      check(JSON.stringify((await analysis()).names) === '[0,1,3,2]', `${name}: switching Keep off changes no label`);
      await click('#o-keep');
      // A kept labelling that is not natural: a new point (label 4) below 0, related to it.
      const low = at(0.3, 0.88);
      await add(low);
        await relate(low, pts[0]);
      a = await analysis();
      check(a.n === 5 && !a.natural && a.names[4] === 4, `${name}: kept, not natural ${JSON.stringify(a)}`);
      check(await page.isVisible('#renumber'), `${name}: Force natural labelling, offered`);
      await roundTrip('kept labels');
      check((await page.textContent('#code')).startsWith('[[0, 1, 1, 1, 0],'), `${name}: matrix in kept labels`);
      await click('#renumber');
      a = await analysis();
      check(a.natural && a.names[4] === 0, `${name}: renumbered ${JSON.stringify(a)}`);
      check(!(await page.$('#renumber')) && (await page.textContent('#stats')).includes('Natural labelling✓'), `${name}: natural, nothing to force`);
      // An empty set: the right side is one line.
      await page.evaluate(() => { document.getElementById('clear').click(); });
      check(await page.isVisible('#emptyhint') && !(await page.isVisible('#stats')) && !(await page.isVisible('#save-set')), `${name}: the empty right side`);
      // Three single clicks on the empty drawing: the hint at its foot, and the ? wiggles.
      for (let k = 0; k < 3; k++) { await tap(at(0.5, 0.5)); await page.waitForTimeout(450); }
      check(await page.evaluate(() => document.getElementById('nudge').classList.contains('show') && document.getElementById('helpbtn').classList.contains('wiggle'))
            && (await analysis()).n === 0, `${name}: the empty-drawing hint`);
      // Its button opens the tour: six steps, each lighting one part of the page (folded bars come back for it).
      if (!phone) {
        for (const q of ['#fold-build', '#fold-results', '#fold-view']) await page.click(q);
        await page.waitForTimeout(400);  // they slide out
        check(!(await page.isVisible('#build')) && !(await page.isVisible('#results')) && !(await page.isVisible('#viewbar')), `${name}: the bars fold`);
      }
      if (phone) await click('#tourbtn'); else { await click('#helpbtn'); await click('#helptour'); }  // the folded right bar hides #tourbtn
      check(await page.isVisible('#build') && await page.isVisible('#emptyhint') && await page.isVisible('#viewbar'), `${name}: the tour unfolds the bars`);
      const lit = [];
      for (let k = 0; k < 6; k++) { lit.push(await page.evaluate(() => document.querySelectorAll('.tourspot').length)); await page.click('#tournext'); }
      check(JSON.stringify(lit) === '[1,1,1,1,1,1]' && !(await page.isVisible('#tour')) && !(await page.evaluate(() => document.querySelector('.tourspot'))),
            `${name}: the tour ${JSON.stringify(lit)}`);
      await page.click('#undo');
        await click('#o-keep');
      // The grid, and points snapped to it.
      await click('#o-grid');
      await click('#o-snap');
      await add(at(0.23, 0.31));
      const p = await page.evaluate(() => window.__builder.state.points.slice(-1)[0]);
      const onGrid = (v) => Math.abs(v / 0.05 - Math.round(v / 0.05)) < 1e-6;
      check(onGrid(p.x) && onGrid(p.t), `${name}: snapped ${JSON.stringify(p)}`);
      if (shots) await page.screenshot({ path: path.join(shots, `builder-${name}-drawn.png`), fullPage: phone });
      await click('#o-snap');
      await click('#o-grid');
      // Light cones: the sprinkle example.
      await page.evaluate(() => window.__builder.preset('sprinkle'));
      a = await analysis();
      check(a.n === 30 && a.relations === 197 && a.links === 58 && a.chain === 7, `${name}: sprinkle ${JSON.stringify(a)}`);
      await roundTrip('the sprinkle');
      // The spacetime picker shows the diamond, and its Sprinkle row draws that many points.
      // The Spacetime side of the switch: the spacetime and Sprinkle, no Create box; the other side the reverse.
      const panes = () => Promise.all(['#sprinklerow', '#importbox'].map((q) => page.isVisible(q)));
      check(JSON.stringify(await panes()) === '[true,false]' && await page.getAttribute('#m-cone', 'class') === 'on', `${name}: the spacetime side`);
      await click('#m-rel');
      check(JSON.stringify(await panes()) === '[false,true]', `${name}: the no-spacetime side`);
      await page.click('#undo');
      await page.fill('#sprinklen', '45'); await click('#sprinkle');
      a = await analysis();
      check(a.n === 45 && await page.evaluate(() => window.__builder.state.mode) === 'cone', `${name}: sprinkle 45 ${JSON.stringify(a)}`);
      await page.evaluate(() => window.__builder.state.points[0].x = 0.9);  // outside: drawn red
      await page.evaluate(() => window.__builder.setOption('labels', true));
      await click('#o-grid'); await click('#o-grid');  // drawn again
      check(await page.evaluate(() => [...document.querySelectorAll('#canvas circle[stroke-dasharray]')].length) === 1, `${name}: an outside point is ringed`);
      // The switch never changes a set's order: back to Spacetime, an order its light cones do not give starts empty.
      await click('#m-rel'); await click('#m-cone');  // asks first: Cancel keeps all
      await page.waitForTimeout(350);  // it opens
      check(await page.isVisible('#modewarn') && (await analysis()).n === 45 && await page.evaluate(() => window.__builder.state.mode) === 'rel', `${name}: the switch asks first`);
      await click('#modekeep');
      await page.waitForTimeout(350);  // it folds away
      check(!(await page.isVisible('#modewarn')) && (await analysis()).n === 45, `${name}: Cancel keeps the set`);
      await click('#m-cone'); await click('#modeclear');
      check((await analysis()).n === 0 && await page.evaluate(() => window.__builder.state.mode) === 'cone', `${name}: the switch keeps the order`);
      await page.click('#undo');
      check((await analysis()).n === 45, `${name}: Undo brings the set back`);
      await page.click('#undo'); await page.click('#undo');
      await page.evaluate(() => window.__builder.preset('sprinkle'));
      await click('#m-rel'); await click('#m-cone');  // there and back: the order is the light cones', so the set stays
      a = await analysis();
      check(a.n === 30 && a.relations === 197, `${name}: a sprinkle survives the switch ${JSON.stringify(a)}`);
      if (shots) {
        await tap(at(0.5, 0.45));  // select a point for its cones, if one is there
        await page.screenshot({ path: path.join(shots, `builder-${name}-cones.png`), fullPage: phone });
      }
      // A matrix in another labelling, and relation pairs (typed on the no-spacetime side).
      await click('#m-rel');
      await page.fill('#importbox', '[[0,0,1],[1,0,1],[0,0,0]]');
      await click('#import');
      a = await analysis();
      check(a.C === '011/001/000', `${name}: import ${JSON.stringify(a)}`);
      // Two longest chains (a diamond): both drawn, each in its own colour, and counted.
      await page.fill('#importbox', '[[0,1,1,1],[0,0,0,1],[0,0,0,1],[0,0,0,0]]');
      await click('#import');
      check(!(await page.isChecked('#o-chain')), `${name}: the longest chain is not highlighted by default`);
      await click('#o-chain');
      const chains = await page.evaluate(() => ({ count: window.__builder.analysis.chainCount, drawn: window.__builder.analysis.chains.length,
        label: document.getElementById('chainlabel').textContent,
        colours: new Set([...document.querySelectorAll('#canvas line[stroke-width="1.8"], #canvas line[stroke-width="2.2"]')].map((l) => l.getAttribute('stroke'))).size }));
      check(chains.count === 2 && chains.drawn === 2 && chains.label === 'Longest chains' && chains.colours === 2, `${name}: longest chains ${JSON.stringify(chains)}`);
      await click('#o-chain');
      await page.fill('#importbox', '[(0, 1), (1, 2), (0, 3)]');
      await click('#import');
      a = await analysis();
      check(a.n === 4 && a.relations === 4 && a.links === 3, `${name}: pairs ${JSON.stringify(a)}`);
    }
    if (!phone && !send) {
      // Poset strings, read as pc.causet reads them (tests/engine/test_poset_string.py's cases):
      // the relations by name (closed), the number of elements, and what is refused. Each set's
      // own poset string reads back as the same set.
      const posets = await page.evaluate(() => {
        const B = window.__builder, closure = (pairs) => { const out = new Set(pairs.map((p) => p.join('<')));
          for (let more = true; more;) { more = false; for (const x of [...out]) for (const y of [...out]) { const [a, b] = x.split('<'), [c, d] = y.split('<');
            if (b === c && !out.has(a + '<' + d)) { out.add(a + '<' + d); more = true; } } } return [...out].sort().join(' '); };
        const relations = () => { const A = B.analysis, P = B.state.points, name = (v) => (P[v].tag != null ? P[v].tag : String(A.name[v])), out = [];
          for (let u = 0; u < A.n; u++) for (let v = 0; v < A.n; v++) if (A.C[A.nat[u]][A.nat[v]]) out.push(name(u) + '<' + name(v)); return out.sort().join(' '); };
        const load = (text) => { try { B.loadPoset(text); return null; } catch (e) { return e.message; } };
        const cases = [
          ['a<b, b<c, a<d', 4, [['a', 'b'], ['b', 'c'], ['a', 'd']], false],
          [' x < y <= z ,  w >= z ,v ≤ x, u ≥ w , t>u', 7, [['x', 'y'], ['y', 'z'], ['z', 'w'], ['v', 'x'], ['w', 'u'], ['u', 't']], true],
          ['A<B, C=A, C<D', 3, [['A', 'B'], ['A', 'D']], false],
          ['q < r, s = q, r < s2, s < t', 4, [['q', 'r'], ['r', 's2'], ['q', 't']], false],
          ['1<=2,2<4,5<=1, 5<6', 7, [['1', '2'], ['2', '4'], ['5', '1'], ['5', '6']], true],
          ['0 < 1, 1 < 3', 4, [['0', '1'], ['1', '3']], false],
          ['3 = 1, 1 < 2', 4, [['1', '2']], false],
          ['a < b, c = c', 3, [['a', 'b']], false],
          ['a<b c', 2, [['a', 'bc']], false],
        ];
        const bad = [];
        for (const [text, n, pairs, notice] of cases) {
          document.getElementById('toast').classList.remove('show');
          const err = load(text), want = closure(pairs), got = relations(), noted = /strict relation/.test(document.getElementById('toast').textContent) && document.getElementById('toast').classList.contains('show');
          if (err || B.analysis.n !== n || got !== want || noted !== notice) { bad.push([text, err, B.analysis.n, got, want, noted]); continue; }
          const again = B.posetText();
          if (load(again) || relations() !== want || B.analysis.n !== n || /<=|>/.test(again)) bad.push(['round trip', text, again, relations()]);
        }
        for (const [text, what] of [['a < a', 'precedes itself'], ['a < b, b = a', 'precedes itself'], ['a > b = a', 'precedes itself'],
                                    ['a<b,', 'claim 2 is empty'], ['a<b,,c<d', 'claim 2 is empty'], ['a<b, c', "claim 2, 'c'"], ['a<', "claim 1, 'a<'"],
                                    ['<a', "claim 1, '<a'"], ['a<<b', "claim 1, 'a<<b'"], ['a < b, b < c, c < a', 'cycle']]) {
          const err = load(text);
          if (!err || !err.includes(what)) bad.push(['refused', text, err]);
        }
        return bad;
      });
      check(posets.length === 0, `${name}: poset strings ${JSON.stringify(posets)}`);
      // The writer: links as chains, = for a lone element, < only.
      const written = await page.evaluate(() => { window.__builder.loadPoset('a < b < c, a < d, e = e'); return [window.__builder.posetText(), document.getElementById('poset').textContent]; });
      check(written[0] === 'a < b < c, a < d, e = e' && written[1] === written[0], `${name}: poset string written ${JSON.stringify(written)}`);
      // Load .pycauset file: the page's own causal set file opens as the same set and labels.
      const saved = await page.evaluate(() => { window.__builder.loadPoset('2 < 0, 0 < 1, 3 = 3');
        return { bytes: Array.from(window.__builder.fileOf('set')), M: window.__builder.analysis.M.map((r) => Array.from(r).join('')).join('/') }; });
      await page.evaluate(() => window.__builder.loadPoset('a < b'));
      await page.setInputFiles('#openfile', { name: 'set.pycauset', mimeType: 'application/octet-stream', buffer: Buffer.from(saved.bytes) });
      await page.waitForTimeout(150);
      const opened = await page.evaluate(() => window.__builder.analysis.M.map((r) => Array.from(r).join('')).join('/'));
      check(opened === saved.M && saved.M === '0100/0000/1100/0000', `${name}: open a .pycauset file ${JSON.stringify([saved.M, opened])}`);
      const from = await page.evaluate(() => [document.getElementById('sourcekind').textContent, document.getElementById('sourcetext').textContent]);
      check(await page.isVisible('#sourcetext') && from[0] === 'Loaded from file' && from[1] === 'set.pycauset', `${name}: says it came from the file ${JSON.stringify(from)}`);
      // The Create box takes a poset string.
      check((await page.getAttribute('#posethelp', 'href')).endsWith('/guides/Causal%20Sets%20from%20a%20Poset/') && await page.isVisible('#posethelp'),
            `${name}: the link to how to write posets`);
      // It says what it reads as you type: a poset string, a matrix or pairs.
      const kinds = [];
      for (const t of ['a < b', '[[0, 1], [0, 0]]', '[(0, 1), (1, 2)]', 'ab']) { await page.fill('#importbox', t); kinds.push(await page.textContent('#importkind')); }
      check(kinds[0] === 'Reads as a poset string' && kinds[1] === 'Reads as a 2 x 2 causal matrix' && kinds[2] === 'Reads as relation pairs' &&
            kinds[3].startsWith('Not yet'), `${name}: what Load reads ${JSON.stringify(kinds)}`);
      await page.fill('#importbox', 'p < q, q < r');
      await click('#import');
      check((await analysis()).n === 3 && (await analysis()).relations === 3, `${name}: poset string from Load`);
    }
    check(errors.length === 0, `${name}: page errors ${errors}`);
    await ctx.close();
  }
  if (!send) {
    // In Claude's artifact viewer the page saves through the viewer's file saver, as a .zip that
    // holds the .pycauset file (stored, so the file's bytes stand in it as they are).
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 } });
    await ctx.addInitScript(() => {
      window.__saved = [];
      window.claude = { use: async (n) => (n === 'downloads'
        ? { save: async (r) => { window.__saved.push({ filename: r.filename, data: Array.from(r.data) }); return { status: 'saved' }; } }
        : null) };
    });
    const page = await ctx.newPage();
    await page.goto(url);
    await page.waitForTimeout(200);
    await page.evaluate(() => window.__builder.loadMatrix([[0, 1, 1], [0, 0, 1], [0, 0, 0]]));
    // The save buttons come first on the right, above the counts, with no note in the preview;
    // the view options sit under the drawing.
    const shown = await page.evaluate(() => [getComputedStyle(document.getElementById('saves')).display,
                                             getComputedStyle(document.getElementById('savenote')).display,
                                             document.querySelector('#results > section').id,
                                             document.getElementById('o-layers').closest('#stage') !== null]);
    check(shown[0] !== 'none' && shown[1] === 'none' && shown[2] === 'savesec' && shown[3], `viewer: layout ${shown}`);
    await page.click('#save-matrix');
    await page.click('#save-set');
    await page.waitForTimeout(100);
    const got = await page.evaluate(() => window.__saved.map((s) => {
      const name = s.filename.slice(0, -4), want = Array.from(window.__builder.fileOf(name.startsWith('causal_matrix') ? 'matrix' : 'set'));
      const z = Uint8Array.from(s.data), dv = new DataView(z.buffer), nl = dv.getUint16(26, true), len = dv.getUint32(18, true);
      const inner = new TextDecoder().decode(z.subarray(30, 30 + nl)), body = Array.from(z.subarray(30 + nl, 30 + nl + len));
      // the file's own bytes, but its payload_uuid: compare everything up to it and the sizes
      return { filename: s.filename, inner, same: body.length === want.length && body.slice(0, 4096).join() === want.slice(0, 4096).join(),
               end: dv.getUint32(z.length - 22, true) === 0x06054b50 };
    }));
    check(got.length === 2 && got[0].filename === 'causal_matrix.pycauset.zip' && got[1].filename === 'causal_set.pycauset.zip' &&
          got.every((g) => g.inner + '.zip' === g.filename && g.same && g.end), `viewer: zipped saves ${JSON.stringify(got)}`);
    await ctx.close();
  }
  await browser.close();
  if (!process.exitCode) console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
