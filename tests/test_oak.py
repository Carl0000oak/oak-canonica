import numpy as np
import pytest
from oak import OAK


def test_invariancia_afim_positiva():
    rng = np.random.default_rng(42)
    x = rng.gamma(shape=2.0, scale=1.5, size=250)
    x_new = rng.gamma(shape=2.0, scale=1.5, size=60)
    a, b = 25.0, -40.0

    m1 = OAK(f="raiz4").fit(x)
    m2 = OAK(f="raiz4").fit(a * x + b)

    assert np.allclose(m1.transform(x_new), m2.transform(a * x_new + b), rtol=1e-12, atol=1e-12)


def test_nao_invariancia_reflexao():
    rng = np.random.default_rng(12)
    x = rng.gamma(shape=2.0, scale=1.5, size=200)
    m_pos = OAK(f="raiz4").fit(x)
    m_neg = OAK(f="raiz4").fit(-x)

    diff = np.max(np.abs(m_pos.transform(x) - m_neg.transform(-x)))
    assert diff > 0.1


def test_monotonicidade_e_inversa():
    rng = np.random.default_rng(7)
    x = np.sort(rng.lognormal(mean=0.5, sigma=0.8, size=150))
    for fn in ("raiz4", "log1p", "sqrt"):
        m = OAK(f=fn).fit(x)
        y = m.transform(x)
        assert np.all(np.diff(y) >= 0.0)
        assert np.allclose(x, m.inverse(y), rtol=1e-11, atol=1e-11)


def test_iqr_zero_cascata_equivariante():
    x = np.concatenate([np.full(85, 5.0), np.linspace(5.2, 12.0, 15)])
    a, b = 8.0, -15.0

    m1 = OAK(f="raiz4").fit(x)
    m2 = OAK(f="raiz4").fit(a * x + b)

    assert m1.esc is not None and m1.esc > 0.0
    assert np.allclose(m1.transform(x), m2.transform(a * x + b), rtol=1e-11, atol=1e-11)


def test_vetor_constante_emite_aviso():
    x = np.full(30, 7.5)
    m = OAK(f="raiz4")
    with pytest.warns(RuntimeWarning):
        m.fit(x)
    assert m.constante_total is True
    assert np.allclose(m.transform(x), 0.0)
