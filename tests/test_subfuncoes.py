import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from oak import OAK
from oak.funcoes import listar_subfuncoes

TODAS_SUBFUNCOES = listar_subfuncoes()


@pytest.fixture
def dados_reais():
    df = load_breast_cancer(as_frame=True).frame
    x = df["area error"].to_numpy(dtype=np.float64)
    return x[np.isfinite(x)]


@pytest.mark.parametrize("fn", TODAS_SUBFUNCOES)
def test_transformacao_e_inversa_todas_subfuncoes(dados_reais, fn):
    modelo = OAK(f=fn, c=0.10).fit(dados_reais)
    y = modelo.transform(dados_reais)
    x_rec = modelo.inverse(y)

    assert np.all(np.isfinite(y))
    assert np.all(np.isfinite(x_rec))
    assert np.max(np.abs(dados_reais - x_rec)) < 1e-10


@pytest.mark.parametrize("fn", TODAS_SUBFUNCOES)
def test_invariancia_afim_positiva_todas_subfuncoes(dados_reais, fn):
    fator = 3.5
    y_orig = OAK(f=fn, c=0.10).fit_transform(dados_reais)
    y_escalado = OAK(f=fn, c=0.10).fit_transform(fator * dados_reais)

    assert np.max(np.abs(y_orig - y_escalado)) < 1e-10


def test_subfuncao_invalida_levanta_erro():
    with pytest.raises(ValueError):
        OAK(f="funcao_inexistente", c=0.10)
