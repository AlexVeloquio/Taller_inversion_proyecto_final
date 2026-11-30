"""
Estimación de Σ y μ, y construcción de la alpha de momentum.

Σ (riesgo):
  * covarianza muestral (la del original), anualizada con fa;
  * Ledoit-Wolf hacia correlación constante (2003) o hacia identidad (2004);
  * EWMA (RiskMetrics) para la volatilidad objetivo;
  * opción de estimar con rendimientos SEMANALES para mitigar los cierres
    asíncronos (Tokio/Seúl/Taipéi cierran antes de que abra Fráncfort): con datos
    diarios las correlaciones Asia–Europa salen sesgadas a la baja.
  Nota: el blanco "identidad" encoge las correlaciones hacia 0, es decir, en la
  dirección del sesgo que ya traen los datos. Por eso el blanco por omisión es
  correlación constante.

μ (rendimiento esperado, en EXCESO sobre rf, anual y ARITMÉTICO — lo que pide Kelly):
  * prior de Sharpe constante π_i = SR · σ_i (por omisión: neutral, sin medias históricas);
  * o prior de equilibrio π = δ Σ w_EW, con δ tal que el 1/N gane PRIMA_RIESGO
    (cuidado: con 1/N de este universo como "mercado", premia a lo que covaría con
    Japón y castiga a Europa, cuya correlación está además sesgada a la baja);
  * o Bayes-Stein (Jorion 1986) sobre medias históricas winsorizadas;
  * más la inclinación de la alpha: α_i = IC · σ_i · z_i (regla de Grinold).
  Con prior de Sharpe constante y alpha: μ̂_i − rf = σ_i (SR + IC·z_i).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datos import rends_periodo


# ── Σ ────────────────────────────────────────────────────────────────────
def factor_periodo(fa: float, frecuencia: str | None) -> float:
    """Periodos por año para anualizar según la frecuencia de estimación."""
    if frecuencia in (None, "D"):
        return fa
    if frecuencia.startswith("W"):
        return 52.0
    if frecuencia.startswith("M"):
        return 12.0
    raise ValueError(f"Frecuencia no soportada: {frecuencia}")


def ledoit_wolf(X: np.ndarray, objetivo: str = "correlacion_constante") -> tuple[np.ndarray, float]:
    """
    Covarianza encogida (por periodo, no anualizada). Devuelve (Σ*, δ).
      objetivo="identidad":             Ledoit y Wolf (2004), F = (tr S / N)·I
      objetivo="correlacion_constante": Ledoit y Wolf (2003), F_ij = r̄·√(s_ii s_jj)
    """
    X = np.asarray(X, dtype=float)
    T, N = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / T
    if objetivo == "ninguno":
        return S * T / (T - 1), 0.0
    if objetivo == "identidad":
        m = np.trace(S) / N
        F = m * np.eye(N)
        d2 = np.sum((S - F) ** 2) / N
        b2 = sum(np.sum((np.outer(x, x) - S) ** 2) for x in Xc) / N / T ** 2
        b2 = min(b2, d2)
        delta = b2 / d2 if d2 > 0 else 1.0
        return delta * F + (1 - delta) * S, float(delta)
    if objetivo == "correlacion_constante":
        var = np.diag(S)
        sd = np.sqrt(var)
        R = S / np.outer(sd, sd)
        rbar = (R.sum() - N) / (N * (N - 1))
        F = rbar * np.outer(sd, sd)
        np.fill_diagonal(F, var)
        Y = Xc ** 2
        pi_mat = (Y.T @ Y) / T - S ** 2                     # π_ij
        pi_hat = pi_mat.sum()
        # θ_ii,ij = (1/T) Σ_t (x_it² − s_ii)(x_it x_jt − s_ij) = (1/T) Σ x_it³ x_jt − s_ii s_ij
        theta = ((Xc ** 3).T @ Xc) / T - var[:, None] * S
        A = np.sqrt(var[None, :] / var[:, None])            # A[i, j] = √(s_jj / s_ii)
        termino = A * theta + A.T * theta.T
        np.fill_diagonal(termino, 0.0)
        rho_hat = np.trace(pi_mat) + rbar / 2 * termino.sum()
        gamma_hat = np.sum((F - S) ** 2)
        kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 0 else 0.0
        delta = float(np.clip(kappa / T, 0.0, 1.0))
        return delta * F + (1 - delta) * S, delta
    raise ValueError(f"Objetivo de shrinkage desconocido: {objetivo}")


def covarianza(R: pd.DataFrame, fa: float, frecuencia: str | None = "W-FRI",
               objetivo: str = "correlacion_constante") -> tuple[np.ndarray, float]:
    """Σ anualizada estimada con la frecuencia y el shrinkage indicados. Devuelve (Σ, δ)."""
    Rp = rends_periodo(R, frecuencia)
    S, delta = ledoit_wolf(Rp.values, objetivo)
    return S * factor_periodo(fa, frecuencia), delta


def covarianza_muestral(R: pd.DataFrame, fa: float, ddof: int = 1) -> np.ndarray:
    """La del notebook original: RENDS.cov(ddof) * FA."""
    return R.cov(ddof=ddof).values * fa


def covarianza_ewma(R: pd.DataFrame, fa: float, lam: float = 0.94) -> np.ndarray:
    """EWMA (RiskMetrics) con media cero, anualizada. Más peso a lo reciente: la volatilidad viene en grupos."""
    X = R.values
    T = len(X)
    pesos = (1 - lam) * lam ** np.arange(T - 1, -1, -1)
    pesos = pesos / pesos.sum()
    return (X * pesos[:, None]).T @ X * fa


# ── μ ────────────────────────────────────────────────────────────────────
def media_robusta(R: pd.DataFrame, fa: float, winsor: float = 0.01) -> np.ndarray:
    """Media aritmética anual con winsorización de colas diarias (SIVE-SE tiene días de +74%)."""
    X = R.values.copy()
    if winsor > 0:
        lo, hi = np.quantile(X, [winsor, 1 - winsor], axis=0)
        X = np.clip(X, lo, hi)
    return X.mean(axis=0) * fa


def prior_equilibrio(S: np.ndarray, prima: float, w_ref: np.ndarray | None = None) -> np.ndarray:
    """
    Prior de Black-Litterman π = δ Σ w_ref (en EXCESO sobre rf). Con w_ref = 1/N y
    δ = prima / (w_ref' Σ w_ref), el portafolio de referencia gana exactamente 'prima'.
    """
    N = S.shape[0]
    w = np.full(N, 1 / N) if w_ref is None else np.asarray(w_ref)
    delta = prima / float(w @ S @ w)
    return delta * S @ w


def bayes_stein(mu: np.ndarray, S: np.ndarray, anios: float) -> tuple[np.ndarray, float]:
    """
    Jorion (1986). Encoge μ hacia la media del portafolio de mínima varianza con
    intensidad φ = (N+2) / ((N+2) + T (μ−μ0)' Σ⁻¹ (μ−μ0)). μ y Σ anuales, T en años.
    """
    N = len(mu)
    Si = np.linalg.pinv(S)
    uno = np.ones(N)
    mu0 = float(uno @ Si @ mu / (uno @ Si @ uno))
    d = mu - mu0
    phi = (N + 2) / ((N + 2) + anios * float(d @ Si @ d))
    return (1 - phi) * mu + phi * mu0, float(phi)


# ── Alpha: momentum 12-1 ajustado por volatilidad ─────────────────────────
def momentum_12_1(P: pd.DataFrame, ventana: int = 252, salto: int = 21,
                  ajuste_vol: bool = True, fa: float = 252.0) -> pd.Series:
    """
    Señal al cierre de la última fecha de P (solo usa datos ≤ esa fecha):
        mom_i = P_{t−salto} / P_{t−ventana} − 1, dividido entre la vol de la ventana si ajuste_vol.
    El salto de un mes evita la reversión de corto plazo (Jegadeesh 1990).
    """
    if len(P) <= ventana:
        return pd.Series(np.nan, index=P.columns)
    p_fin, p_ini = P.iloc[-1 - salto], P.iloc[-1 - ventana]
    mom = p_fin / p_ini - 1
    if ajuste_vol:
        vol = P.iloc[-1 - ventana:].pct_change(fill_method=None).std() * np.sqrt(fa)
        mom = mom / vol.replace(0, np.nan)
    return mom


def zscore(s: pd.Series, z_max: float = 3.0) -> pd.Series:
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return s * 0.0
    return ((s - s.mean()) / sd).clip(-z_max, z_max).fillna(0.0)


def inclinacion_grinold(z: pd.Series, vol: np.ndarray, ic: float) -> np.ndarray:
    """α_i = IC · σ_i · z_i (Grinold y Kahn 2000). Simplificación: σ total en vez de residual."""
    return ic * np.asarray(vol) * z.values


def mu_exceso(R: pd.DataFrame, P: pd.DataFrame, S: np.ndarray, fa: float, cfg, anios: float) -> dict:
    """
    μ̂ − rf anual por activo = prior + inclinación de la alpha. Devuelve el desglose
    para trazabilidad (prior, z, alpha, mu_exceso).
    """
    vol = np.sqrt(np.diag(S))
    if cfg.MU_PRIOR == "sharpe_constante":
        # Prior neutral: todos los activos con el mismo Sharpe esperado → π_i = SR·σ_i.
        # No usa medias históricas ni un portafolio de mercado que no tenemos.
        prior = cfg.SHARPE_PRIOR * vol
        fi = np.nan
    elif cfg.MU_PRIOR == "equilibrio":
        prior = prior_equilibrio(S, cfg.PRIMA_RIESGO)
        fi = np.nan
    elif cfg.MU_PRIOR == "bayes_stein":
        rf_tasa = cfg.TASA_LIBRE
        mu_hist = media_robusta(R, fa, cfg.WINSOR_DIARIO) - rf_tasa
        prior, fi = bayes_stein(mu_hist, S, anios)
    else:
        raise ValueError(f"MU_PRIOR desconocido: {cfg.MU_PRIOR}")
    mom = momentum_12_1(P, cfg.MOM_VENTANA, cfg.MOM_SALTO, cfg.MOM_AJUSTE_VOL, fa)
    z = zscore(mom, cfg.Z_MAX) if mom.notna().all() else pd.Series(0.0, index=P.columns)
    alpha = inclinacion_grinold(z, vol, cfg.IC_MOMENTUM)
    return {"prior": prior, "momentum": mom.values, "z": z.values, "alpha": alpha,
            "mu_exceso": prior + alpha, "phi_bayes_stein": fi}
