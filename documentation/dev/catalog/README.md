# The bug catalog, one file per finding

`<number>.md` is one finding: `table: <name>` (`hunt` for new ones), then its table row on one line.
`page.md` is the page's prose and table headers, `reports/` the write-ups appended to it. The page
itself, [BUG_CATALOG.md](../BUG_CATALOG.md), is generated from these files (`tools/catalog.py`) and
rebuilt on r2 after each merge: edit the files here, never the page. The procedure:
[Testing and Bug Tracking](../../project/protocols/Testing%20and%20Bug%20Tracking.md).
