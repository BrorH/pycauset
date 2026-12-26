"""Every call that reads a file tells its plan so (math/EntryPlan.hpp, entry_plan with a cost).

The LAPACK routines', the Cholesky's and the panel product's plans were built by hand from costs
that named no operand: the plan did not know that the call reads its matrix, so the matrix's pages
were in no account and its bytes in no prediction (MEMORY_PLAN.md §10.3.1)."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
N = 600  # float64: 2.75 MB, past the plan's small-call bound
ROOM = 1 << 32

CALLS = {
    "cholesky": lambda a: pc.cholesky(a),
    "lu_factor": lambda a: pc.lu_factor(a),
    "inv": lambda a: pc.inv(a),
    "solve": lambda a: pc.solve(a, pc.matrix(np.ones((N, 2)))),
    "lstsq": lambda a: pc.lstsq(a, pc.matrix(np.ones((N, 2)))),
    "eigvalsh": lambda a: pc.eigvalsh(a),
    "eigh": lambda a: pc.eigh(a),
    "eigvals": lambda a: pc.eigvals(a),
    "svdvals": lambda a: pc.svdvals(a),
    "qr": lambda a: pc.qr(a),
    "pinv": lambda a: pc.pinv(a),
    "expm": lambda a: pc.expm(a),
    "matmul": lambda a: pc.materialize(a @ a),
    "thin matmul": lambda a: pc.materialize(a @ pc.matrix(np.ones((N, 2)))),
}


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
@pytest.mark.parametrize("name", CALLS)
def test_the_plan_names_the_file_the_call_reads(name, dtype):
    values = np.random.default_rng(3).integers(-4, 5, (N, N))
    a = pc.matrix((values + values.T + 20 * N * np.eye(N)).astype(dtype), storage="disk")
    d = nat._plan_preview(lambda: CALLS[name](a), ROOM)
    operands = [s for s in d["storages"] if s["name"] == "operand"]
    assert any(s["bytes"] >= N * N * np.dtype(dtype).itemsize for s in operands), d
