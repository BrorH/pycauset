# pycauset.AccessPattern

```python
pycauset.AccessPattern
```

How a file-backed object's bytes will be read: part of a `MemoryHint`, which `A.hint(...)` passes
to the operating system as read-ahead advice. Each member has `.name` and `.value` attributes,
as a Python enum (`AccessPattern.Sequential.value == 0`).

## Members

*   **Sequential**: forward, one element after another.
*   **Reverse**: backward through the buffer.
*   **Random**: no predictable order.
*   **Strided**: fixed stride between accesses.
*   **Once**: a single pass with no reuse.

## See also

*   [[docs/classes/core/pycauset.MemoryHint.md|pycauset.MemoryHint]]
*   [[internals/Out of Core.md|Out of Core]]
