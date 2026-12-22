---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_progress

```python
pycauset.set_progress(enabled)
```

Show the progress bar of long calls: one line on stderr, rewritten in place.

Any operation that runs longer than 5 seconds shows
`pycauset eigenvalues [#########-----------]  44%  1 min 05 s spent, ~1 min 21 s left`:
the operation's name (and its stage: `save: computing a lazy result`, `save: writing`), a
bar, the share done (never going back within a stage), the time spent and the time left
(`estimating time left...` until there is an estimate, `time left unknown` where there will
be none), twice a second, erased when it ends (Storage and Memory, "Long calls"). On by
default. Ctrl-C stops long calls either way (one LAPACK routine when it ends, with a notice at
once; the line is not drawn after it). When the error output is not a terminal or a notebook
(a batch job's log file), the same text is a plain line once a minute instead;
`PYCAUSET_PROGRESS=off`, `bar` or `log` chooses at import.

## Parameters

* **enabled** (*bool*): True to show progress lines, False for none.

## Returns

* **bool**: The previous setting.

## Raises

* **TypeError**: `enabled` is not a bool.

## Examples

```python
import pycauset as pc

previous = pc.set_progress(False)   # quiet
pc.set_progress(previous)
```

## See also

* [[docs/functions/pycauset.set_num_threads.md|pycauset.set_num_threads]]: the thread budget
* [[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]]: turn the IO trace on or off
* [[guides/Lazy Evaluation.md|Lazy Evaluation]]
