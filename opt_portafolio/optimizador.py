"""
§7–§8. Proceso de optimización y aplicación de restricciones.

Mantiene el esquema del original (búsqueda aleatoria vectorizada + refinamiento
SLSQP multi-arranque) y corrige dos detalles:
  * El original hacía np.clip(w, W_MIN, W_MAX) y luego w / w.sum(); la división
    puede volver a sacar los pesos de sus cotas. Aquí se usa la proyección
    euclidiana exacta sobre {lo ≤ w ≤ hi, Σw = total} (bisección sobre τ).
  * La semilla aleatoria se deriva de la fecha de rebalanceo, no de un rng global:
    el resultado no depende del orden en que se ejecuten las celdas.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import minimize


# ── Restricciones ────────────────────────────────────────────────────────
def factible(lo: np.ndarray, hi: np.ndarray, total: float, tol: float = 1e-9) -> bool:
    return lo.sum() - tol <= total <= hi.sum() + tol and np.all(lo <= hi + tol)


def proyectar(v: np.ndarray, lo: np.ndarray, hi: np.ndarray, total: float) -> np.ndarray:
    """Proyección euclidiana de v sobre {lo ≤ w ≤ hi, Σw = total}."""
    v = np.asarray(v, dtype=float)
    if not factible(lo, hi, total):
        raise ValueError(f"Cotas infactibles: Σlo={lo.sum():.4f}, Σhi={hi.sum():.4f}, total={total:.4f}")
    a, b = (v - hi).min() - 1.0, (v - lo).max() + 1.0
    for _ in range(100):
        tau = 0.5 * (a + b)
        s = np.clip(v - tau, lo, hi).sum()
        if s > total:
            a = tau
        else:
            b = tau
    return np.clip(v - 0.5 * (a + b), lo, hi)


def proyectar_matriz(V: np.ndarray, lo: np.ndarray, hi: np.ndarray, total: float) -> np.ndarray:
    """proyectar() aplicada a cada fila de V a la vez (bisección vectorizada)."""
    if not factible(lo, hi, total):
        raise ValueError(f"Cotas infactibles: Σlo={lo.sum():.4f}, Σhi={hi.sum():.4f}, total={total:.4f}")
    a = (V - hi).min(axis=1) - 1.0
    b = (V - lo).max(axis=1) + 1.0
    for _ in range(80):
        tau = 0.5 * (a + b)
        s = np.clip(V - tau[:, None], lo, hi).sum(axis=1)
        mayor = s > total
        a = np.where(mayor, tau, a)
        b = np.where(mayor, b, tau)
    return np.clip(V - (0.5 * (a + b))[:, None], lo, hi)


def muestrear(lo: np.ndarray, hi: np.ndarray, total: float, m: int, rng: np.random.Generator) -> np.ndarray:
    """m portafolios factibles: Dirichlet sobre el excedente y proyección a las cotas."""
    N = len(lo)
    libre = total - lo.sum()
    X = lo + libre * rng.dirichlet(np.ones(N), size=m)
    return proyectar_matriz(X, lo, hi, total)


def restricciones_grupo(grupos: dict, activos: Sequence[str]) -> list[tuple[np.ndarray, float]]:
    """Convierte {nombre: ([tickers], tope)} en una lista de (máscara, tope) para los activos presentes."""
    salida = []
    for _, (tickers, tope) in grupos.items():
        mask = np.array([a in tickers for a in activos], dtype=float)
        if mask.sum() > 0:
            salida.append((mask, float(tope)))
    return salida


def ajustar_cotas_por_grupo(lo: np.ndarray, grupos: list, total: float) -> np.ndarray:
    """Si los pisos de un grupo superan su tope, reduce esos pisos proporcionalmente."""
    lo = lo.copy()
    for mask, tope in grupos:
        lim = tope * total
        s = (lo * mask).sum()
        if s > lim and s > 0:
            lo = np.where(mask > 0, lo * lim / s, lo)
    return lo


# ── Optimizador genérico ─────────────────────────────────────────────────
def optimizar(obj_matriz: Callable[[np.ndarray], np.ndarray],
              obj_vector: Callable[[np.ndarray], float],
              lo: np.ndarray, hi: np.ndarray, total: float,
              ineq: Sequence[Callable[[np.ndarray], float]] = (),
              ineq_matriz: Optional[Callable[[np.ndarray], np.ndarray]] = None,
              semillas_extra: Sequence[np.ndarray] = (),
              n_muestras: int = 3000, n_semillas: int = 4, maxiter: int = 150,
              rng: Optional[np.random.Generator] = None) -> tuple[np.ndarray, dict]:
    """
    MAXIMIZA el objetivo. Dos etapas:
      1) n_muestras portafolios factibles evaluados en bloque (obj_matriz) y filtrados por
         ineq_matriz(W) ≥ 0 si se da;
      2) SLSQP desde los n_semillas mejores + semillas_extra (p. ej. los pesos previos).
    El resultado nunca es peor que el mejor candidato factible de la etapa 1.
    """
    rng = rng or np.random.default_rng(0)
    N = len(lo)
    W = muestrear(lo, hi, total, n_muestras, rng)
    for s in semillas_extra:
        if s is not None and np.isfinite(s).all():
            W = np.vstack([W, proyectar(s, lo, hi, total)])
    val = obj_matriz(W)
    ok = np.isfinite(val)
    if ineq_matriz is not None:
        ok &= ineq_matriz(W) >= -1e-10
    info = {"candidatos": len(W), "factibles": int(ok.sum())}
    if not ok.any():
        info["estado"] = "sin candidatos factibles"
        return None, info
    orden = np.argsort(-np.where(ok, val, -np.inf))
    mejor_w, mejor_v = W[orden[0]].copy(), float(val[orden[0]])
    info["mejor_aleatorio"] = mejor_v
    semillas = [W[i] for i in orden[:n_semillas]] + [proyectar(s, lo, hi, total)
                                                      for s in semillas_extra if s is not None]
    restr = [{"type": "eq", "fun": lambda w: w.sum() - total, "jac": lambda w: np.ones(N)}]
    restr += [{"type": "ineq", "fun": f} for f in ineq]
    for w0 in semillas:
        try:
            r = minimize(lambda w: -obj_vector(w), w0, method="SLSQP", bounds=list(zip(lo, hi)),
                         constraints=restr, options={"maxiter": maxiter, "ftol": 1e-10})
        except (ValueError, np.linalg.LinAlgError):
            continue
        w = proyectar(r.x, lo, hi, total)
        if any(f(w) < -1e-8 for f in ineq):
            continue
        v = obj_vector(w)
        if np.isfinite(v) and v > mejor_v:
            mejor_w, mejor_v = w, v
    info.update({"estado": "ok", "objetivo": mejor_v})
    return mejor_w, info


# ── Problemas clásicos (los del Solver del Excel original) ───────────────
def _slsqp_multiarranque(f, lo, hi, total, n_arranques, rng, jac=None):
    N = len(lo)
    cands = [proyectar(np.full(N, total / N), lo, hi, total)] + list(muestrear(lo, hi, total, n_arranques, rng))
    mejor, mejor_val = None, np.inf
    for w0 in cands:
        r = minimize(f, w0, jac=jac, method="SLSQP", bounds=list(zip(lo, hi)),
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - total}],
                     options={"maxiter": 1000, "ftol": 1e-12})
        if r.success and r.fun < mejor_val:
            mejor, mejor_val = r.x, r.fun
    if mejor is None:
        raise RuntimeError("SLSQP no convergió desde ningún arranque.")
    return proyectar(mejor, lo, hi, total)


def min_varianza(S, lo, hi, total=1.0, n_arranques=10, rng=None):
    return _slsqp_multiarranque(lambda w: w @ S @ w, lo, hi, total, n_arranques,
                                rng or np.random.default_rng(0), jac=lambda w: 2 * S @ w)


def max_sharpe(mu, S, rf, lo, hi, total=1.0, n_arranques=10, rng=None):
    def f(w):
        return -(w @ mu - rf) / np.sqrt(max(w @ S @ w, 1e-18))
    return _slsqp_multiarranque(f, lo, hi, total, n_arranques, rng or np.random.default_rng(0))


def max_rendimiento(mu, lo, hi, total=1.0):
    """Problema lineal: llena primero los activos de mayor μ hasta su techo."""
    w = lo.copy()
    resto = total - w.sum()
    for i in np.argsort(-mu):
        extra = min(hi[i] - w[i], resto)
        w[i] += extra
        resto -= extra
    return w
