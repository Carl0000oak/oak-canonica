from __future__ import annotations

import warnings
from typing import Callable, Dict, Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _build_functions() -> Dict[str, Callable[[NDArray[np.float64]], NDArray[np.float64]]]:
    return {
        "raiz4": lambda u: np.maximum(u, 0.0) ** 0.25,
        "log1p": lambda u: np.log1p(np.maximum(u, 0.0)),
        "sqrt": lambda u: np.sqrt(np.maximum(u, 0.0)),
        "4": lambda u: np.maximum(u, 0.0) ** (1.0 / 4.0),
        "8": lambda u: np.maximum(u, 0.0) ** (1.0 / 8.0),
        "13": lambda u: np.maximum(u, 0.0) ** (1.0 / 13.0),
        "14": lambda u: np.maximum(u, 0.0) ** (1.0 / 14.0),
        "ln": lambda u: np.log1p(np.maximum(u, 0.0)),
        "arcsec": lambda u: np.arccos(1.0 / (1.0 + np.maximum(u, 0.0))),
        "arctg": lambda u: np.arctan(np.maximum(u, 0.0)),
    }


FUNCOES = _build_functions()


class OAK:
    """Transformacao OAK estruturada por quantis e escala equivariante."""

    def __init__(
        self,
        f: str = "raiz4",
        c: float = 0.10,
        eps_rel: float = 1e-9,
    ) -> None:
        if f not in FUNCOES:
            raise ValueError(
                f"Funcao '{f}' nao suportada. Use uma de: {sorted(FUNCOES.keys())}."
            )
        if not np.isfinite(c) or c < 0.0:
            raise ValueError("O parametro 'c' deve ser finito e maior ou igual a zero.")
        if not np.isfinite(eps_rel) or eps_rel <= 0.0:
            raise ValueError("O parametro 'eps_rel' deve ser finito e maior que zero.")

        self.fname: str = f
        self.f: Callable[[NDArray[np.float64]], NDArray[np.float64]] = FUNCOES[f]
        self.c: float = float(c)
        self.eps_rel: float = float(eps_rel)

        self.q1: float | None = None
        self.q2: float | None = None
        self.q3: float | None = None
        self.xmin: float | None = None
        self.xmax: float | None = None
        self.esc: float | None = None
        self.d32: float | None = None
        self.d21: float | None = None
        self.dm3: float | None = None
        self.d1m: float | None = None
        self.constante_total: bool = False

    def _check_is_fitted(self) -> None:
        if self.esc is None or self.q2 is None:
            raise RuntimeError("OAK ainda nao foi ajustada. Chame 'fit(x)' primeiro.")

    def _escala_cascata(self, arr: NDArray[np.float64]) -> float:
        pares_quantis = [(25.0, 75.0), (10.0, 90.0), (5.0, 95.0), (1.0, 99.0)]
        for q_lo, q_hi in pares_quantis:
            p_lo, p_hi = np.percentile(arr, [q_lo, q_hi])
            amp_q = float(p_hi - p_lo)
            if amp_q > 0.0:
                return amp_q

        amp_total = float(np.max(arr) - np.min(arr))
        if amp_total > 0.0:
            return amp_total

        self.constante_total = True
        warnings.warn(
            "Amostra de treino totalmente constante (variacao zero). "
            "Usando fallback esc=1.0; transformacoes fora da amostra sao degeneradas.",
            RuntimeWarning,
            stacklevel=2,
        )
        return 1.0

    def fit(self, x: ArrayLike | Iterable[float]) -> "OAK":
        """Ajusta quantis, extremos e escala equivariante sobre a amostra de treino."""
        arr = np.asarray(x, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError("A entrada 'x' nao contem valores finitos.")

        self.constante_total = False
        q1, q2, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
        self.q1 = float(q1)
        self.q2 = float(q2)
        self.q3 = float(q3)
        self.xmin = float(np.min(arr))
        self.xmax = float(np.max(arr))

        self.esc = self._escala_cascata(arr)

        eps_int = self.eps_rel * self.esc
        self.d32 = max(self.q3 - self.q2, eps_int)
        self.d21 = max(self.q2 - self.q1, eps_int)

        piso_ext = self.c * self.esc
        self.dm3 = max(self.xmax - self.q3, piso_ext)
        self.d1m = max(self.q1 - self.xmin, piso_ext)
        return self

    def p(self, x: ArrayLike | Iterable[float]) -> NDArray[np.float64]:
        """Calcula a posicao estrutural por faixas para x."""
        self._check_is_fitted()
        assert self.q1 is not None and self.q2 is not None and self.q3 is not None
        assert self.d1m is not None and self.d21 is not None and self.d32 is not None and self.dm3 is not None

        arr = np.asarray(x, dtype=np.float64)
        out = np.empty_like(arr, dtype=np.float64)

        m_a = arr < self.q1
        m_b = (arr >= self.q1) & (arr < self.q2)
        m_c = (arr >= self.q2) & (arr <= self.q3)
        m_d = arr > self.q3

        out[m_a] = -(1.0 + (self.q1 - arr[m_a]) / self.d1m)
        out[m_b] = -(self.q2 - arr[m_b]) / self.d21
        out[m_c] = (arr[m_c] - self.q2) / self.d32
        out[m_d] = 1.0 + (arr[m_d] - self.q3) / self.dm3
        return out

    def transform(self, x: ArrayLike | Iterable[float]) -> NDArray[np.float64]:
        """Aplica a transformacao OAK em x."""
        self._check_is_fitted()
        assert self.q2 is not None and self.esc is not None

        arr = np.asarray(x, dtype=np.float64)
        u_norm = np.abs(arr - self.q2) / self.esc
        return self.p(arr) * self.f(u_norm)

    def fit_transform(self, x: ArrayLike | Iterable[float]) -> NDArray[np.float64]:
        """Ajusta em x e retorna a transformacao de x."""
        return self.fit(x).transform(x)

    def inverse(
        self,
        y: ArrayLike | Iterable[float],
        iters: int = 120,
        max_expand: int = 80,
    ) -> NDArray[np.float64]:
        """Aproxima a inversa de y por expansao de intervalo e bissecao."""
        self._check_is_fitted()
        assert self.q2 is not None and self.esc is not None
        assert self.xmin is not None and self.xmax is not None

        if iters <= 0:
            raise ValueError("'iters' deve ser maior que zero.")
        if max_expand < 0:
            raise ValueError("'max_expand' deve ser maior ou igual a zero.")

        y_arr = np.asarray(y, dtype=np.float64)
        span = max(self.xmax - self.xmin, self.esc, 1e-12)
        limite = 1e150

        lo = np.full_like(y_arr, self.xmin - span, dtype=np.float64)
        hi = np.full_like(y_arr, self.xmax + span, dtype=np.float64)

        for _ in range(max_expand):
            m_lo = np.isfinite(y_arr) & (self.transform(lo) > y_arr) & (lo > -limite)
            m_hi = np.isfinite(y_arr) & (self.transform(hi) < y_arr) & (hi < limite)
            if not (np.any(m_lo) or np.any(m_hi)):
                break
            passo_lo = np.clip(self.q2 - lo, span, limite)
            passo_hi = np.clip(hi - self.q2, span, limite)
            lo = np.where(m_lo, np.maximum(lo - 2.0 * passo_lo, -limite), lo)
            hi = np.where(m_hi, np.minimum(hi + 2.0 * passo_hi, limite), hi)

        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            up = self.transform(mid) < y_arr
            lo = np.where(up, mid, lo)
            hi = np.where(up, hi, mid)

        return 0.5 * (lo + hi)
