"""
§K. Criterio de Kelly: cuánto apostar.

Fundamento (Kelly 1956; Thorp 2006; MacLean, Thorp y Ziemba 2011):
  binario       f* = (b·p − q) / b
  continuo      f* = (μ − rf) / σ²             μ ARITMÉTICA anual, σ² varianza anual
  multivariado  w* = Σ⁻¹ (μ − rf·1)            maximiza g(w) = rf + w'(μ−rf) − ½ w'Σw
  fraccional    c·w*  ≡  media-varianza con aversión al riesgo λ = 1/c

Propiedades que justifican el Kelly fraccional:
  * crecimiento relativo con fracción c:  g(c)/g* = c (2 − c)   → ½ Kelly conserva 75%
  * P(la riqueza toca alguna vez x·W0) = x^(2/c − 1)            → con c=1, 50% de tocar la mitad
  * con c > 2 el crecimiento esperado en exceso es NEGATIVO: sobre-apostar por un μ
    sobreestimado es peor que sub-apostar.

Papel en el modelo (ver documento, Entrega 3): Kelly NO es el objetivo ni un
componente del Fitness. Es la capa de TAMAÑO:
  (1) techo por activo     w_i ≤ min(W_MAX, c · f*_i⁺)     con f*_i = (μ̂_i − rf) / σ̂_i²
  (2) exposición total     Σw ≤ min(1, c · f*_p)          con f*_p = x'(μ̂−rf) / x'Σ̂x
  (3) piso condicional     w_i ≥ W_MIN·E solo si el techo de Kelly lo permite
  El Fitness es casi homogéneo de grado 0 en la exposición (Sortino y Omega en exceso
  no cambian si se escala el riesgo), así que no puede decidir cuánto invertir;
  Kelly sí.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def kelly_binario(p: float, b: float) -> float:
    """f* = (b·p − q)/b. p: probabilidad de ganar; b: ganancia neta por unidad arriesgada."""
    return (b * p - (1 - p)) / b


def kelly_continuo(exceso: np.ndarray, varianza: np.ndarray) -> np.ndarray:
    """f*_i = (μ_i − rf) / σ_i² (univariado, ignora correlaciones)."""
    return np.asarray(exceso) / np.asarray(varianza)


def kelly_multivariado(exceso: np.ndarray, S: np.ndarray) -> np.ndarray:
    """w* = Σ⁻¹(μ − rf). Sin restricciones: puede pedir cortos y apalancamiento."""
    return np.linalg.solve(S, np.asarray(exceso))


def crecimiento_log(w: np.ndarray, exceso: np.ndarray, S: np.ndarray, rf: float = 0.0) -> float:
    """Tasa de crecimiento logarítmico esperada (aprox. continua): rf + w'(μ−rf) − ½ w'Σw."""
    w = np.asarray(w)
    return float(rf + w @ exceso - 0.5 * w @ S @ w)


def crecimiento_relativo(c: float) -> float:
    """g(c·f*) / g(f*) para un activo: c(2 − c)."""
    return c * (2 - c)


def prob_caida(x: float, c: float) -> float:
    """Probabilidad de que la riqueza caiga alguna vez a x·W0 apostando c veces Kelly (GBM)."""
    return float(x ** (2 / c - 1))


def topes_kelly(exceso: np.ndarray, S: np.ndarray, c: float, w_max: float) -> np.ndarray:
    """Techo por activo: min(W_MAX, c·max(f*_i, 0)). Activo sin ventaja → techo 0."""
    f = kelly_continuo(exceso, np.diag(S))
    return np.minimum(w_max, c * np.maximum(f, 0.0))


def exposicion_kelly(x: np.ndarray, exceso: np.ndarray, S: np.ndarray, c: float) -> float:
    """
    Exposición total de Kelly fraccional para la mezcla x (Σx = 1):
    E = c · x'(μ̂−rf) / x'Σ̂x, acotada a [0, ∞). E > 1 significa que Kelly pediría apalancarse.
    """
    x = np.asarray(x, dtype=float)
    x = x / x.sum() if x.sum() > 0 else x
    var = float(x @ S @ x)
    if var <= 0:
        return 0.0
    return max(0.0, c * float(x @ exceso) / var)


def kelly_fraccional_restringido(exceso: np.ndarray, S: np.ndarray, c: float,
                                 lo: np.ndarray, hi: np.ndarray, total_max: float = 1.0) -> np.ndarray:
    """
    Kelly como OBJETIVO (estrategia de comparación): max w'(μ̂−rf) − (1/2c) w'Σw
    s.a. lo ≤ w ≤ hi, Σw ≤ total_max. Es un QP convexo; SLSQP con gradiente analítico.
    """
    N = len(exceso)
    lam = 1.0 / c

    def f(w):
        return -(w @ exceso - 0.5 * lam * w @ S @ w)

    def g(w):
        return -(exceso - lam * S @ w)

    w0 = np.clip(np.full(N, min(total_max / N, hi.max())), lo, hi)
    r = minimize(f, w0, jac=g, method="SLSQP", bounds=list(zip(lo, hi)),
                 constraints=[{"type": "ineq", "fun": lambda w: total_max - w.sum(),
                               "jac": lambda w: -np.ones(N)}],
                 options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(r.x, lo, hi)
    if w.sum() > total_max:
        w *= total_max / w.sum()
    return w


def tabla_kelly(nombres, exceso: np.ndarray, S: np.ndarray, anios: float, c: float = 0.5):
    """Tabla diagnóstica por activo: f*, c·f*, estadístico t de μ y crecimiento implícito."""
    import pandas as pd
    vol = np.sqrt(np.diag(S))
    f = kelly_continuo(exceso, vol ** 2)
    return pd.DataFrame({
        "μ−rf (aritm.)": exceso, "Vol": vol, "t(μ)": exceso / (vol / np.sqrt(anios)),
        "Kelly f*": f, f"{c:g}·Kelly": c * f,
        "Crec. a f* (exceso)": exceso ** 2 / (2 * vol ** 2),
    }, index=nombres)
