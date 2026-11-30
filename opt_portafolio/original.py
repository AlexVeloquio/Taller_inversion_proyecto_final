"""
Réplica IN-SAMPLE del notebook original (§6, §7, §9), con funciones puras.

Sirve para dos cosas:
  1) Conciliar: con ACCIONES.xlsx, estas cifras deben coincidir con las impresas
     en Analisis_Portafolio_ACCIONES_Fitness (validacion.reconciliar_con_pdf).
  2) Ser la columna "Modelo original (in-sample)" de la comparación: lo que el
     modelo reporta cuando conoce todo el periodo. Es una cota optimista.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import estimadores as E
from . import metricas as M
from . import optimizador as O
from .config import Config
from .datos import Panel
from .fitness import componentes_fitness_v1


def metricas_por_activo(panel: Panel, cfg: Config) -> pd.DataFrame:
    R, fa = panel.rends, panel.fa
    rf = cfg.TASA_LIBRE_ORIGINAL
    comp = componentes_fitness_v1(R.values, rf, fa)
    vol = M.volatilidad(R.values, fa, cfg.DDOF)
    df = pd.DataFrame(comp, index=R.columns)
    df["Vol anual"] = vol
    df["Sharpe (ref.)"] = (df["CAGR"] - rf) / vol
    df["Media aritm. anual"] = R.mean().values * fa
    return df


def portafolios_originales(panel: Panel, cfg: Config) -> dict:
    """Los cinco portafolios del §9 con la muestra completa (μ = CAGR, Σ muestral, rf original)."""
    R, fa = panel.rends, panel.fa
    N = R.shape[1]
    rf = cfg.TASA_LIBRE_ORIGINAL
    S = E.covarianza_muestral(R, fa, cfg.DDOF)
    mu = M.cagr(R.values, fa)
    lo, hi = np.full(N, cfg.W_MIN), np.full(N, cfg.W_MAX)
    rng = np.random.default_rng(cfg.SEMILLA)
    w_mv = O.min_varianza(S, lo, hi, 1.0, cfg.N_ARRANQUES, rng)
    w_sh = O.max_sharpe(mu, S, rf, lo, hi, 1.0, cfg.N_ARRANQUES, rng)
    w_mr = O.max_rendimiento(mu, lo, hi, 1.0)
    w_eq = np.full(N, 1 / N)
    Rv = R.values
    w_fit, info = O.optimizar(lambda W: componentes_fitness_v1(Rv @ W.T, rf, fa)["Fitness"],
                              lambda w: float(componentes_fitness_v1(Rv @ w, rf, fa)["Fitness"][0]),
                              lo, hi, 1.0, semillas_extra=[w_sh, w_mv, w_mr, w_eq],
                              n_muestras=6000, n_semillas=15, maxiter=400, rng=rng)
    return {"Equiponderado": w_eq, "Mínima Varianza": w_mv, "Máximo Sharpe": w_sh,
            "Máximo Rendimiento": w_mr, "Máximo Fitness": w_fit}


def resumen_portafolio(w, panel: Panel, cfg: Config, nombre: str) -> dict:
    """Equivalente a resumen_port() del original, con las cifras tal como las reportaba."""
    R, fa = panel.rends, panel.fa
    S = E.covarianza_muestral(R, fa, cfg.DDOF)
    mu = M.cagr(R.values, fa)
    rp = R.values @ w
    f = componentes_fitness_v1(rp, cfg.TASA_LIBRE_ORIGINAL, fa)
    var_, cvar_ = M.var_cvar(rp, cfg.NIVEL_VAR)
    return {
        "Portafolio": nombre,
        "Rend. esperado (w'CAGR, como el original)": float(w @ mu),
        "CAGR realizado (pesos constantes)": float(f["CAGR"][0]),
        "Volatilidad": float(np.sqrt(w @ S @ w)),
        "Sharpe (ref.)": float((w @ mu - cfg.TASA_LIBRE_ORIGINAL) / np.sqrt(w @ S @ w)),
        "Sortino": float(f["Sortino"][0]), "Calmar": float(f["Calmar"][0]),
        "Omega": float(f["Omega"][0]), "Fitness": float(f["Fitness"][0]),
        "Max Drawdown": float(f["Max Drawdown"][0]),
        "VaR 95% (1d)": float(var_[0]), "CVaR 95% (1d)": float(cvar_[0]),
        "Peso máximo": float(w.max()), "HHI": M.hhi(w), "N efectivo": M.n_efectivo(w),
    }
