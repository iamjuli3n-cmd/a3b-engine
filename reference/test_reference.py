"""La référence Python contre le corrigé. Une étape pas encore écrite est ignorée, pas en échec."""

import pytest

import blocks
from verifier import Checker


@pytest.fixture(scope="module")
def checker():
    return Checker(blocks)


@pytest.mark.parametrize("step", Checker.STEPS)
def test_etape(checker, step):
    r = checker.run(step)
    if r.state == "à écrire":
        pytest.skip("pas encore écrite")
    assert r.state == "juste", "\n".join(r.lines)
