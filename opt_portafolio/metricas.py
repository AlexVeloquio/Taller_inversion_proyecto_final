"""
Métricas de desempeño y riesgo (funciones puras, sin estado global).

Todas aceptan un arreglo de rendimientos simples r de forma (T,) o (T, m) y
devuelven un arreglo de longitud m. Así la misma función sirve para un activo,
para un portafolio o para miles de portafolios candidatos a la vez.

CORRECCIÓN respecto al original: el CAGR se anualiza con los años de la serie
que se recibe (T / fa), no con la variable global ANIOS. En el original, evaluar
una submuestra (entrenamiento/prueba) daba un CAGR incorrecto.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _como_matriz(r) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    return r[:, None] if r.ndim == 1 else r


def trayectoria(r) -> np.ndarray:
    """Valor acumulado incluyendo el punto inicial 1.0 → forma (T+1, m)."""
    r = _como_matriz(r)
    return np.vstack([np.ones((1, r.shape[1])), np.cumprod(1 + r, axis=0)])


def cagr(r, fa: float) -> np.ndarray:
    r = _como_matriz(r)
    anios = r.shape[0] / fa
    return np.prod(1 + r, axis=0) ** (1 / anios) - 1


def volatilidad(r, fa: float, ddof: int = 1) -> np.ndarray:
    return _como_matriz(r).std(axis=0, ddof=ddof) * np.sqrt(fa)


def serie_drawdown(r) -> np.ndarray:
    v = trayectoria(r)
    return v / np.maximum.accumulate(v, axis=0) - 1          # (T+1, m), ≤ 0


def max_drawdown(r) -> np.ndarray:
    return serie_drawdown(r).min(axis=0)                     # negativo


def ulcer_index(r) -> np.ndarray:
    """Martin (1987): raíz del promedio de los drawdowns al cuadrado. Mide profundidad y duración."""
    dd = serie_drawdown(r)[1:]
    return np.sqrt(np.mean(dd ** 2, axis=0))


def tiempo_bajo_agua(r) -> np.ndarray:
    """Máximo número de observaciones consecutivas por debajo del máximo previo."""
    dd = serie_drawdown(r)[1:] < 0
    salida = np.zeros(dd.shape[1], dtype=int)
    for j in range(dd.shape[1]):
        racha = mejor = 0
        for x in dd[:, j]:
            racha = racha + 1 if x else 0
            mejor = max(mejor, racha)
        salida[j] = mejor
    return salida


def desviacion_baja(r, rf_d: float, fa: float) -> np.ndarray:
    """Raíz del segundo momento parcial inferior respecto a rf (dividiendo entre todos los días)."""
    ex = _como_matriz(r) - rf_d
    return np.sqrt(np.mean(np.minimum(ex, 0) ** 2, axis=0)) * np.sqrt(fa)


def _division(num, den, condicion):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(condicion, num / den, np.nan)


def sortino(r, rf: float, fa: float) -> np.ndarray:
    rf_d = (1 + rf) ** (1 / fa) - 1
    dd = desviacion_baja(r, rf_d, fa)
    return _division(cagr(r, fa) - rf, dd, dd > 0)


def calmar(r, rf: float, fa: float) -> np.ndarray:
    mdd = max_drawdown(r)
    return _division(cagr(r, fa) - rf, np.abs(mdd), mdd < 0)


def martin(r, rf: float, fa: float) -> np.ndarray:
    """Ulcer Performance Index = (CAGR − rf) / Ulcer."""
    ui = ulcer_index(r)
    return _division(cagr(r, fa) - rf, ui, ui > 0)


def omega(r, tau: float) -> np.ndarray:
    r = _como_matriz(r)
    g = np.maximum(r - tau, 0).sum(axis=0)
    p = np.maximum(tau - r, 0).sum(axis=0)
    return _division(g, p, p > 0)


def agregar(r, cortes: np.ndarray | None) -> np.ndarray:
    """Compone rendimientos diarios en periodos (semanas, meses) definidos por las posiciones de corte."""
    r = _como_matriz(r)
    if cortes is None:
        return r
    return np.expm1(np.add.reduceat(np.log1p(r), cortes, axis=0))


def var_cvar(r, nivel: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """VaR y CVaR históricos a un periodo, como PÉRDIDAS positivas (el original los daba negativos)."""
    r = _como_matriz(r)
    corte = np.percentile(r, (1 - nivel) * 100, axis=0)
    cola = np.where(r <= corte, r, np.nan)
    return -corte, -np.nanmean(cola, axis=0)


def sharpe_cagr(r, rf: float, fa: float, ddof: int = 1) -> np.ndarray:
    """Sharpe con la convención del notebook original: (CAGR − rf) / vol. SOLO evaluación externa."""
    return (cagr(r, fa) - rf) / volatilidad(r, fa, ddof)


def sharpe_aritmetico(r, rf: float, fa: float, ddof: int = 1) -> np.ndarray:
    """Sharpe estándar con media aritmética de excesos (el que usan PSR/DSR)."""
    rf_d = (1 + rf) ** (1 / fa) - 1
    ex = _como_matriz(r) - rf_d
    return ex.mean(axis=0) / ex.std(axis=0, ddof=ddof) * np.sqrt(fa)


# ── Métricas de pesos ────────────────────────────────────────────────────
def hhi(w) -> float:
    w = np.asarray(w, dtype=float)
    s = w.sum()
    return float(((w / s) ** 2).sum()) if s > 0 else np.nan


def n_efectivo(w) -> float:
    h = hhi(w)
    return 1 / h if h and np.isfinite(h) else np.nan


def contribucion_riesgo(w, S) -> np.ndarray:
    """RC_i = w_i (Σw)_i / σ_p; suma σ_p. Se reporta normalizada (% del riesgo)."""
    w = np.asarray(w, dtype=float)
    sp = np.sqrt(max(w @ S @ w, 1e-18))
    rc = w * (S @ w) / sp
    return rc / rc.sum() if rc.sum() != 0 else rc


def ratio_diversificacion(w, S) -> float:
    """Choueifaty y Coignard (2008): Σ w_i σ_i / σ_p ≥ 1. Invariante a la escala de w."""
    w = np.asarray(w, dtype=float)
    sp = np.sqrt(max(w @ S @ w, 1e-18))
    return float(w @ np.sqrt(np.diag(S)) / sp)


def ratio_diversificacion_matriz(W: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Versión vectorizada: W de forma (m, N)."""
    sp = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", W, S, W), 1e-18))
    return (W @ np.sqrt(np.diag(S))) / sp


def rotacion(w_nuevo, w_viejo) -> float:
    """Rotación en una dirección: ½ Σ|Δw| (incluye el movimiento contra efectivo)."""
    w_nuevo, w_viejo = np.asarray(w_nuevo), np.asarray(w_viejo)
    return 0.5 * (np.abs(w_nuevo - w_viejo).sum() + abs(w_nuevo.sum() - w_viejo.sum()))


# ── Desempeño relativo ───────────────────────────────────────────────────
def information_ratio(r, r_bench, fa: float) -> tuple[float, float]:
    """IR anualizado del rendimiento activo y su estadístico t (IR·√años)."""
    a = np.asarray(r) - np.asarray(r_bench)
    if a.std(ddof=1) == 0:
        return np.nan, np.nan
    ir = a.mean() / a.std(ddof=1) * np.sqrt(fa)
    return float(ir), float(ir * np.sqrt(len(a) / fa))


# ── Significancia: Probabilistic y Deflated Sharpe (Bailey y López de Prado) ──
def psr(r, sr_referencia: float = 0.0, rf_d: float = 0.0) -> float:
    """
    Probabilistic Sharpe Ratio: P(SR verdadero > sr_referencia) dado el SR observado,
    la longitud de la muestra, el sesgo y la curtosis. SR por periodo (no anualizado).
    """
    x = np.asarray(r, dtype=float) - rf_d
    T = len(x)
    sr = x.mean() / x.std(ddof=1)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr_referencia) * np.sqrt(T - 1) / den))


def sr_maximo_esperado(var_sr: float, n_pruebas: int) -> float:
    """SR* esperado del mejor de n pruebas sin habilidad (Bailey y López de Prado 2014)."""
    if n_pruebas <= 1:
        return 0.0
    g = 0.5772156649
    return float(np.sqrt(var_sr) * ((1 - g) * stats.norm.ppf(1 - 1 / n_pruebas)
                                    + g * stats.norm.ppf(1 - 1 / (n_pruebas * np.e))))


def dsr(r, srs_de_pruebas, rf_d: float = 0.0) -> float:
    """Deflated Sharpe Ratio: PSR contra el máximo esperado por azar dadas las pruebas realizadas."""
    srs = np.asarray(srs_de_pruebas, dtype=float)
    srs = srs[np.isfinite(srs)]
    ref = sr_maximo_esperado(srs.var(ddof=1) if len(srs) > 1 else 0.0, len(srs))
    return psr(r, ref, rf_d)


# ── Tabla resumen de una serie de rendimientos ───────────────────────────
def resumen_serie(r: pd.Series, rf: float, fa: float, nivel: float = 0.95, ddof: int = 1) -> dict:
    x = r.values
    rf_d = (1 + rf) ** (1 / fa) - 1
    var_, cvar_ = var_cvar(x, nivel)
    return {
        "Rend. acumulado": float(np.prod(1 + x) - 1),
        "CAGR": float(cagr(x, fa)[0]),
        "Volatilidad": float(volatilidad(x, fa, ddof)[0]),
        "Sharpe (externo)": float(sharpe_cagr(x, rf, fa, ddof)[0]),
        "Sortino": float(sortino(x, rf, fa)[0]),
        "Max Drawdown": float(max_drawdown(x)[0]),
        "Calmar": float(calmar(x, rf, fa)[0]),
        "Ulcer": float(ulcer_index(x)[0]),
        "Martin": float(martin(x, rf, fa)[0]),
        "Omega (diario)": float(omega(x, rf_d)[0]),
        f"VaR {nivel:.0%} 1d": float(var_[0]),
        f"CVaR {nivel:.0%} 1d": float(cvar_[0]),
        "Días bajo agua (máx)": int(tiempo_bajo_agua(x)[0]),
        "Sesgo": float(stats.skew(x)),
        "Curtosis exc.": float(stats.kurtosis(x)),
        "PSR(SR>0)": psr(x, 0.0, rf_d),
    }
