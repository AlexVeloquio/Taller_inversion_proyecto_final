"""
§6.1 Función Fitness: la medida que sustituye al Sharpe.

Fitness original (v1):  F = signo(CAGR − rf) · ∛(|Sortino| · |Calmar| · Omega)

Fitness compuesta (v2): media geométrica PONDERADA en espacio logarítmico

    log|F| = a_S·log|Sortino| + a_C·log|Calmar| + a_M·log|Martin| + a_O·log Omega
    F      = signo(CAGR − rf) · |F| · DR^(a_D · signo)

  * Martin (Ulcer Performance Index) reparte el peso del drawdown entre la peor
    caída (Calmar) y toda la trayectoria de caídas (Ulcer), para que el optimizador
    no pueda "esquivar" un solo episodio.
  * Omega se calcula sobre rendimientos semanales: en datos diarios Omega se
    concentra cerca de 1 y su influencia en la media geométrica es casi nula.
  * DR (ratio de diversificación, Σw_iσ_i/σ_p) entra como multiplicador. Con
    signo negativo se invierte para que la diversificación nunca empeore el
    Fitness de un portafolio perdedor.
  * Normalización: en espacio logarítmico un cambio relativo de 1% en cualquier
    componente mueve log F en a_k·1%, sin importar sus unidades. Ningún componente
    domina por su escala; cada uno pesa lo que dice su exponente. Además cada
    razón se acota a [ε, RATIO_TOPE] para que una ventana sin caídas no la dispare.

Compatibilidad: con exponentes (1/3, 1/3, 0, 1/3), DR apagado, Omega diaria y
sin tope, la v2 reproduce exactamente la v1 (prueba en tests/test_fitness.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import metricas as M

_EPS = 1e-9


@dataclass(frozen=True)
class ParamsFitness:
    exp_sortino: float = 1 / 3
    exp_calmar: float = 1 / 3
    exp_martin: float = 0.0
    exp_omega: float = 1 / 3
    exp_diversificacion: float = 0.0
    omega_frecuencia: Optional[str] = None     # None = diaria (original)
    ratio_tope: float = np.inf

    @staticmethod
    def original() -> "ParamsFitness":
        return ParamsFitness()

    @staticmethod
    def desde_config(cfg) -> "ParamsFitness":
        return ParamsFitness(cfg.EXP_SORTINO, cfg.EXP_CALMAR, cfg.EXP_MARTIN, cfg.EXP_OMEGA,
                             cfg.EXP_DIVERSIFICACION, cfg.OMEGA_FRECUENCIA, cfg.RATIO_TOPE)


def componentes_fitness_v1(r, rf: float, fa: float) -> dict:
    """
    Réplica del componentes_fitness() del notebook, con la anualización corregida
    (años = T / fa). Para la muestra completa coincide con el original.
    """
    r = M._como_matriz(r)
    rf_d = (1 + rf) ** (1 / fa) - 1
    c = M.cagr(r, fa)
    mdd = M.max_drawdown(r)
    dd = M.desviacion_baja(r, rf_d, fa)
    exceso = c - rf
    s = M._division(exceso, dd, dd > 0)
    cal = M._division(exceso, np.abs(mdd), mdd < 0)
    om = M.omega(r, rf_d)
    fit = np.sign(exceso) * np.cbrt(np.abs(s) * np.abs(cal) * om)
    return {"CAGR": c, "Max Drawdown": mdd, "Desv. a la baja": dd,
            "Sortino": s, "Calmar": cal, "Omega": om, "Fitness": fit}


def componentes_fitness_v2(r, rf: float, fa: float, p: ParamsFitness,
                           cortes_omega: Optional[np.ndarray] = None,
                           dr: Optional[np.ndarray] = None) -> dict:
    """
    r: (T,) o (T, m) rendimientos del portafolio (incluido el efectivo, si lo hay).
    cortes_omega: posiciones de inicio de cada semana (datos.cortes_periodo) si Omega es semanal.
    dr: ratio de diversificación de cada uno de los m portafolios (o None).
    """
    r = M._como_matriz(r)
    rf_d = (1 + rf) ** (1 / fa) - 1
    c = M.cagr(r, fa)
    exceso = c - rf
    s = M.sortino(r, rf, fa)
    cal = M.calmar(r, rf, fa)
    mar = M.martin(r, rf, fa) if p.exp_martin > 0 else np.full(r.shape[1], np.nan)
    if cortes_omega is not None:
        n_dias = np.diff(np.r_[cortes_omega, r.shape[0]])
        tau = (1 + rf_d) ** n_dias - 1                       # umbral por periodo
        om = M.omega(M.agregar(r, cortes_omega) - tau[:, None], 0.0)
    else:
        om = M.omega(r, rf_d)

    def lg(x, a):
        if a == 0:
            return 0.0
        return a * np.log(np.clip(np.abs(x), _EPS, p.ratio_tope))

    log_core = lg(s, p.exp_sortino) + lg(cal, p.exp_calmar) + lg(mar, p.exp_martin) + lg(om, p.exp_omega)
    signo = np.sign(exceso)
    fit = signo * np.exp(log_core)
    if p.exp_diversificacion > 0 and dr is not None:
        fit = fit * np.power(np.asarray(dr, dtype=float), p.exp_diversificacion * signo)
    # Si un componente activo es NaN (sin caídas, sin pérdidas), el Fitness no está definido.
    activos = [(s, p.exp_sortino), (cal, p.exp_calmar), (mar, p.exp_martin), (om, p.exp_omega)]
    invalido = np.zeros(r.shape[1], dtype=bool)
    for x, a in activos:
        if a > 0:
            invalido |= ~np.isfinite(x)
    fit = np.where(invalido, np.nan, fit)
    return {"CAGR": c, "Sortino": s, "Calmar": cal, "Martin": mar, "Omega": om,
            "DR": dr if dr is not None else np.full(r.shape[1], np.nan), "Fitness": fit}


def fitness(r, rf: float, fa: float, p: ParamsFitness, cortes_omega=None, dr=None) -> np.ndarray:
    return componentes_fitness_v2(r, rf, fa, p, cortes_omega, dr)["Fitness"]
