# Demos

Short, runnable examples. Each is a few lines showing one thing.

| Script | Shows |
| :--- | :--- |
| `01_hello_causet.py` | Sprinkle a causal set and plot it. |
| `02_dimension_from_order.py` | Recover the dimension from the order alone. |
| `05_matrix_engine.py` | The matrix engine: solve a linear system. |
| `06_large_n.py` | 100,000 points whose causal matrix is file-backed (the threshold lowered to 256 MiB; about a minute). |
| `07_relations.py` | The causal relations drawn as lines over the embedding. |

Fields and other spacetimes are parked for R1; their demos (03 and 04, hence the gap in the
numbering) are in `experimental/physics/scripts/`.

Run one:

```bash
python demos/01_hello_causet.py
```
