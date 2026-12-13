import numpy as np


def _as_float_array(x):
    return np.asarray(x, dtype=np.float64)


def _signed_power(u, p):
    u_arr = _as_float_array(u)
    return np.sign(u_arr) * np.power(np.abs(u_arr), p)


def _inv_signed_power(v, p):
    v_arr = _as_float_array(v)
    return np.sign(v_arr) * np.power(np.abs(v_arr), 1.0 / p)


def _ln_signed(u):
    u_arr = _as_float_array(u)
    return np.sign(u_arr) * np.log1p(np.abs(u_arr))


def _inv_ln_signed(v):
    v_arr = _as_float_array(v)
    return np.sign(v_arr) * np.expm1(np.abs(v_arr))


def _arcsec_mapeada(u):
    """Mapeia |u| >= 0 para v = 1 + |u| >= 1, retornando sign(u) * arccos(1 / v)."""
    u_arr = _as_float_array(u)
    v = 1.0 + np.abs(u_arr)
    return np.sign(u_arr) * np.arccos(1.0 / v)


def _inv_arcsec_mapeada(w):
    """Inversa exata de _arcsec_mapeada: cos(|w|) = 1 / (1 + |u|)."""
    w_arr = _as_float_array(w)
    cos_w = np.clip(np.cos(np.abs(w_arr)), 1e-15, 1.0)
    abs_u = np.maximum((1.0 / cos_w) - 1.0, 0.0)
    return np.sign(w_arr) * abs_u


SUBFUNCOES = {
    "raiz4":  (lambda u: _signed_power(u, 0.25),        lambda v: _inv_signed_power(v, 0.25)),
    "sqrt":   (lambda u: _signed_power(u, 0.50),        lambda v: _inv_signed_power(v, 0.50)),
    "log1p":  (_ln_signed,                            _inv_ln_signed),
    "4":      (lambda u: _signed_power(u, 1.0 / 4.0),   lambda v: _inv_signed_power(v, 1.0 / 4.0)),
    "8":      (lambda u: _signed_power(u, 1.0 / 8.0),   lambda v: _inv_signed_power(v, 1.0 / 8.0)),
    "13":     (lambda u: _signed_power(u, 1.0 / 13.0),  lambda v: _inv_signed_power(v, 1.0 / 13.0)),
    "14":     (lambda u: _signed_power(u, 1.0 / 14.0),  lambda v: _inv_signed_power(v, 1.0 / 14.0)),
    "ln":     (_ln_signed,                            _inv_ln_signed),
    "arcsec": (_arcsec_mapeada,                       _inv_arcsec_mapeada),
    "arctg":  (np.arctan,                             np.tan),
}


def listar_subfuncoes():
    return list(SUBFUNCOES.keys())


def obter_subfuncao(nome):
    chave = str(nome)
    if chave not in SUBFUNCOES:
        disponiveis = ", ".join(SUBFUNCOES.keys())
        raise ValueError(f"Subfuncao '{nome}' desconhecida. Disponiveis: {disponiveis}")
    return SUBFUNCOES[chave]
