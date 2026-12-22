"""The quick subset of the linear algebra proof (tests/linalg_proof/proof.py): every check on
every hard-matrix family at three sizes, two dtypes, 1, 2 and 4 threads.

    PYTHONPATH=python python -m pytest tests/linalg_proof -q
"""
import argparse

import pytest

from tests.linalg_proof import proof
from tests.linalg_proof.matrices import FAMILIES

_ARGS = argparse.Namespace(quick=True, checks=None, families=None, sizes=None, dtypes=None, forms=None)
_CASES = sorted({(check, family.name) for check, family, *_ in proof.cases(_ARGS)})


@pytest.mark.parametrize("check,family", _CASES)
def test_backward_error(check, family):
    args = argparse.Namespace(quick=True, checks=[check], families=[family], sizes=None, dtypes=None, forms=None)
    if not hasattr(proof.pc, check) and check not in ("eigh_generalized", "slogdet"):
        pytest.skip(f"pycauset.{check} has not landed")
    bad = []
    for _, fam, n, dtype, form in proof.cases(args):
        rows, _ = proof.run_one(check, FAMILIES[family], n, dtype, form)
        bad += [r for r in rows if not r.ok and not r.known]
    assert not bad, "\n".join(
        f"{r.measure}: n={r.n} {r.dtype} {r.form} threads={r.threads}: {r.value:.3g} n*eps "
        f"(SciPy {r.reference}, bound {r.bound}) {r.note}" for r in bad[:8])
