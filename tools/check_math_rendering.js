// Check that every formula on a documentation page renders.
//
// Build and serve the site, open a page in a browser, and run this in its console (or through a
// browser automation tool):
//     mkdocs build -d build/site && python -m http.server 8765 --bind 127.0.0.1 --directory build/site
// It waits for MathJax, then reports: the number of formulas, MathJax's errors, TeX left as
// visible text (a formula the Markdown or the delimiters broke) and formulas that drew nothing.
// The pages with math: `grep -rl '\$' documentation --include=*.md`, outside code.
(async () => {
  await new Promise((r) => setTimeout(r, 2500));
  const mj = window.MathJax;
  if (mj && mj.startup && mj.startup.promise) await mj.startup.promise;
  const content = document.querySelector("article") || document.body;
  const formulas = content.querySelectorAll("mjx-container");
  const errors = [...content.querySelectorAll("mjx-merror, [data-mjx-error]")]
    .map((e) => e.getAttribute("data-mjx-error") || e.textContent);
  const raw = [];
  const walker = document.createTreeWalker(content, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const n = walker.currentNode;
    if (n.parentElement.closest("code, pre, mjx-container, script")) continue;
    if (/\\[a-zA-Z]+|\$[^$]+\$/.test(n.textContent)) raw.push(n.textContent.trim().slice(0, 80));
  }
  const empty = [...content.querySelectorAll("mjx-container svg")]
    .filter((s) => { const b = s.getBBox(); return b.width === 0 || b.height === 0; }).length;
  return {
    page: location.pathname,
    mathjax: mj && mj.version,
    output: mj && mj.startup && mj.startup.output && mj.startup.output.name,
    formulas: formulas.length,
    errors,
    rawTeX: raw,
    empty,
  };
})();
