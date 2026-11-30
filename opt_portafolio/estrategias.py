"""
Estrategias de asignación. Cada estrategia es una función pura:

    pesos, info = estrategia(ctx)

donde ctx (Contexto) contiene SOLO datos hasta la fecha de decisión. Los pesos son
fracciones del capital total; 1 − Σw queda en CETES. 'info' guarda todo lo que
explica la decisión (topes, exposición, restricción que ató, componentes del
Fitness) para la trazabilidad que pide el equipo de sistemas.

Estrategias del MODELO ORIGINAL (replicadas tal cual, re-estimadas en cada fecha):
    equiponderado, original_min_varianza, original_max_sharpe, original_max_fitness
Estrategias NUEVAS:
    kelly_objetivo  (Kelly fraccional como función objetivo; sirve para contrastar
                     el diseño elegido)
    mejorado        (Fitness v2 + Kelly como capa de tamaño + volatilidad objetivo +
                     CVaR + momentum + diversificación + regla de corte)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict

import numpy as np
import pandas as pd

from . import estimadores as E
from . import kelly as K
from . import metricas as M
from . import optimizador as O
from .config import Config
from .datos import cortes_periodo
from .fitness import ParamsFitness, componentes_fitness_v1, componentes_fitness_v2


@dataclass
class Contexto:
    fecha: pd.Timestamp
    R: pd.DataFrame                 # rendimientos de la ventana de entrenamiento (≤ fecha)
    P: pd.DataFrame                 # precios hasta la fecha (para la señal de momentum)
    rf: float
    fa: float
    w_prev: np.ndarray              # pesos vigentes (ya desviados por el mercado)
    cfg: Config
    dd_actual: float = 0.0          # drawdown realizado de la estrategia a la fecha
    estado: dict = field(default_factory=dict)

    @property
    def activos(self) -> list:
        return list(self.R.columns)

    @property
    def rng(self) -> np.random.Generator:
        # Semilla derivada de la fecha: reproducible sin importar el orden de ejecución.
        return np.random.default_rng(self.cfg.SEMILLA + int(self.fecha.strftime("%Y%m%d")))


# ── Modelo original ──────────────────────────────────────────────────────
def equiponderado(ctx: Contexto):
    N = len(ctx.activos)
    return np.full(N, 1 / N), {"exposicion": 1.0}


def _cotas_originales(ctx):
    N = len(ctx.activos)
    return np.full(N, ctx.cfg.W_MIN), np.full(N, ctx.cfg.W_MAX)


def original_min_varianza(ctx: Contexto):
    S = E.covarianza_muestral(ctx.R, ctx.fa, ctx.cfg.DDOF)
    lo, hi = _cotas_originales(ctx)
    return O.min_varianza(S, lo, hi, 1.0, 10, ctx.rng), {"exposicion": 1.0}


def original_max_sharpe(ctx: Contexto):
    """μ = CAGR de la ventana (como el original: geométrico) y rf original."""
    S = E.covarianza_muestral(ctx.R, ctx.fa, ctx.cfg.DDOF)
    mu = M.cagr(ctx.R.values, ctx.fa)
    lo, hi = _cotas_originales(ctx)
    return O.max_sharpe(mu, S, ctx.cfg.TASA_LIBRE_ORIGINAL, lo, hi, 1.0, 10, ctx.rng), {"exposicion": 1.0}


def original_max_fitness(ctx: Contexto):
    """Máximo Fitness v1 sobre la trayectoria de la ventana, cotas 5–25%, Σw = 1, rf original."""
    Rv = ctx.R.values
    rf, fa = ctx.cfg.TASA_LIBRE_ORIGINAL, ctx.fa
    lo, hi = _cotas_originales(ctx)

    def obj_m(W):
        return componentes_fitness_v1(Rv @ W.T, rf, fa)["Fitness"]

    def obj_v(w):
        return float(componentes_fitness_v1(Rv @ w, rf, fa)["Fitness"][0])

    w, info = O.optimizar(obj_m, obj_v, lo, hi, 1.0, n_muestras=ctx.cfg.N_MUESTRAS,
                          n_semillas=ctx.cfg.N_SEMILLAS_SLSQP, maxiter=ctx.cfg.MAXITER_SLSQP,
                          semillas_extra=[np.full(len(lo), 1 / len(lo))], rng=ctx.rng)
    info["exposicion"] = 1.0
    return w, info


# ── Utilidades del modelo mejorado ───────────────────────────────────────
def elegibles(ctx: Contexto) -> np.ndarray:
    """Point-in-time: excluye activos con precio congelado DENTRO de la ventana."""
    pct0 = (ctx.R == 0).mean().values
    return pct0 <= ctx.cfg.UMBRAL_STALE


def insumos(ctx: Contexto) -> dict:
    """μ̂ − rf, Σ (Ledoit-Wolf), Σ EWMA: todo con datos ≤ fecha."""
    cfg = ctx.cfg
    S, delta = E.covarianza(ctx.R, ctx.fa, cfg.FRECUENCIA_COV, cfg.OBJETIVO_SHRINK)
    S_ewma = E.covarianza_ewma(ctx.R, ctx.fa, cfg.EWMA_LAMBDA)
    anios = len(ctx.R) / ctx.fa
    mu = E.mu_exceso(ctx.R, ctx.P, S, ctx.fa, cfg, anios)
    return {"S": S, "delta_shrink": delta, "S_ewma": S_ewma, **mu}


def fraccion_kelly(ctx: Contexto) -> float:
    """Regla de corte con histéresis (UnRule): fracción reducida mientras el drawdown realizado sea profundo."""
    cfg = ctx.cfg
    if not cfg.REGLA_CORTE:
        return cfg.KELLY_FRACCION
    activo = ctx.estado.get("corte_activo", False)
    if not activo and ctx.dd_actual <= -cfg.DD_CORTE:
        activo = True
    elif activo and ctx.dd_actual >= -cfg.DD_REARME:
        activo = False
    ctx.estado["corte_activo"] = activo
    return cfg.KELLY_FRACCION_REDUCIDA if activo else cfg.KELLY_FRACCION


def kelly_objetivo(ctx: Contexto):
    """Kelly fraccional como OBJETIVO: max w'(μ̂−rf) − (1/2c) w'Σw, 0 ≤ w ≤ W_MAX, Σw ≤ 1."""
    cfg = ctx.cfg
    ins = insumos(ctx)
    N = len(ctx.activos)
    hi = np.where(elegibles(ctx), cfg.W_MAX, 0.0)
    w = K.kelly_fraccional_restringido(ins["mu_exceso"], ins["S"], cfg.KELLY_FRACCION,
                                       np.zeros(N), hi, 1.0)
    if not cfg.PERMITIR_EFECTIVO and w.sum() > 0:
        w = O.proyectar(w / w.sum(), np.zeros(N), np.maximum(hi, 1 / N), 1.0)
    return w, {"exposicion": float(w.sum()), "mu_exceso": ins["mu_exceso"], "z": ins["z"]}


# ── Modelo mejorado ──────────────────────────────────────────────────────
def mejorado(ctx: Contexto, ajustes: dict | None = None):
    """
    Composición por máximo Fitness v2 con Kelly como capa de tamaño.

    `ajustes` es un punto de extensión opcional (lo usa la estrategia con ML en
    estrategias_ml.py). Con `ajustes=None` el comportamiento es exactamente el de
    antes, carácter por carácter:

        ajustes["mu"](ctx, ins) -> ins          sustituye el rendimiento esperado
                                                (p. ej. prior + alpha del modelo ML)
        ajustes["mult_expo"](ctx) -> float      multiplicador de la exposición en
                                                [0, 1] (p. ej. el régimen de mercado)

    Cualquier gancho debe usar únicamente información con fecha ≤ ctx.fecha; la
    prueba de no anticipación del backtest cubre también esta ruta.
    """
    cfg = ctx.cfg
    act = ctx.activos
    N = len(act)
    Rv = ctx.R.values
    fa, rf = ctx.fa, cfg.TASA_LIBRE
    rf_d = (1 + rf) ** (1 / fa) - 1
    info: dict = {"activos": act}
    ajustes = ajustes or {}

    # 1) Insumos ex-ante y elegibilidad
    ins = insumos(ctx)
    if "mu" in ajustes:
        ins = ajustes["mu"](ctx, ins)
        info["mu_ajustado_por"] = ajustes.get("etiqueta", "externo")
    S, S_ewma, mu_ex = ins["S"], ins["S_ewma"], ins["mu_exceso"]
    eleg = elegibles(ctx)
    c = fraccion_kelly(ctx)
    info.update({"mu_exceso": mu_ex, "prior": ins["prior"], "z_momentum": ins["z"],
                 "alpha": ins["alpha"], "delta_shrink": ins["delta_shrink"],
                 "fraccion_kelly": c, "corte_activo": ctx.estado.get("corte_activo", False),
                 "elegibles": eleg})

    # 2) Techos de Kelly por activo y piso condicional
    if cfg.USAR_TOPE_KELLY_ACTIVO:
        hi = K.topes_kelly(mu_ex, S, c, cfg.W_MAX)
    else:
        hi = np.full(N, cfg.W_MAX)
    hi = np.where(eleg, hi, 0.0)
    if not cfg.PERMITIR_EFECTIVO and hi.sum() < 1.0:
        info["aviso"] = "Kelly no factible con Σw=1: techos relajados a W_MAX"
        hi = np.where(eleg, cfg.W_MAX, 0.0)
    info["techo_kelly"] = hi.copy()
    if hi.sum() <= 1e-9:
        info.update({"exposicion": 0.0, "limite": "sin ventaja (todo a CETES)"})
        return np.zeros(N), info

    # 3) Exposición total: min(1, Kelly del portafolio, volatilidad objetivo, Σ techos)
    x_ref = np.where(hi > 0, 1.0, 0.0)
    x_ref /= x_ref.sum()
    topes = {"mandato": 1.0, "suma_techos": float(hi.sum())}
    if cfg.USAR_EXPOSICION_KELLY:
        topes["kelly_portafolio"] = K.exposicion_kelly(x_ref, mu_ex, S, c)
    if cfg.USAR_VOL_OBJETIVO:
        topes["vol_objetivo"] = cfg.VOL_OBJETIVO / np.sqrt(max(x_ref @ S_ewma @ x_ref, 1e-18))
    if not cfg.PERMITIR_EFECTIVO:
        topes = {"mandato": 1.0, "suma_techos": float(hi.sum())}
    expo = max(min(topes.values()), min(cfg.EXPOSICION_MIN, hi.sum()))
    if "mult_expo" in ajustes:
        # Multiplicador externo (régimen de mercado). Es multiplicativo y no otro
        # tope: un tope en min() se perdería cuando otra restricción ya es más baja,
        # y lo que se busca es reducir el riesgo TAMBIÉN en esos casos.
        m = float(np.clip(ajustes["mult_expo"](ctx), 0.0, 1.0))
        info["mult_expo"] = m
        topes["multiplicador_externo"] = expo * m
        expo = max(expo * m, min(cfg.EXPOSICION_MIN, hi.sum()))
    if expo <= 1e-6:
        info.update({"exposicion": 0.0, "limite": min(topes, key=topes.get), "topes_previos": topes})
        return np.zeros(N), info

    grupos = O.restricciones_grupo(cfg.GRUPOS, act)
    cortes = cortes_periodo(ctx.R.index, cfg.OMEGA_FRECUENCIA)
    pf = ParamsFitness.desde_config(cfg)
    w_prev = np.asarray(ctx.w_prev, dtype=float)

    def rend_port(W):                       # W (m, N) → rendimientos (T, m) con efectivo
        return Rv @ W.T + (1 - W.sum(axis=1)) * rf_d

    def cvar_m(W):
        return M.var_cvar(rend_port(W), cfg.NIVEL_VAR)[1]

    def penal(F, rot):
        return F * np.exp(-cfg.PENALIZACION_ROTACION * rot * np.sign(F))

    def obj_m(W):
        dr = M.ratio_diversificacion_matriz(W, S) if pf.exp_diversificacion > 0 else None
        F = componentes_fitness_v2(rend_port(W), rf, fa, pf, cortes, dr)["Fitness"]
        rot = 0.5 * (np.abs(W - w_prev).sum(axis=1) + np.abs(W.sum(axis=1) - w_prev.sum()))
        return penal(F, rot)

    def obj_v(w):
        return float(obj_m(w[None, :])[0])

    ineq, ineq_m = [], []
    for mask, tope in grupos:
        ineq.append(lambda w, m=mask, t=tope: t * expo - w @ m)
        ineq_m.append(lambda W, m=mask, t=tope: t * expo - W @ m)
    if cfg.USAR_CVAR:
        ineq.append(lambda w: cfg.CVAR_MAX - float(cvar_m(w[None, :])[0]))
        ineq_m.append(lambda W: cfg.CVAR_MAX - cvar_m(W))

    def ineq_matriz(W):
        return np.min(np.vstack([f(W) for f in ineq_m]), axis=0) if ineq_m else np.zeros(len(W))

    # 4) Composición: máximo Fitness v2 con la exposición fija. Si el CVaR no es
    #    alcanzable, se reduce la exposición (el CVaR es homogéneo de grado 1).
    #    Los techos de Kelly se miden contra el CAPITAL (son límites de riesgo);
    #    W_MIN, W_MAX y los topes de grupo, contra la PARTE INVERTIDA (expo), para que la
    #    regla de diversificación del original se conserve cuando hay efectivo.
    w, opt = None, {}
    n_pos = int((hi > 0).sum())
    for intento in range(6):
        for _ in range(60):                     # punto fijo: e = Σ min(techo_i, W_MAX·e)
            tope_manga = cfg.W_MAX * expo if n_pos * cfg.W_MAX >= 1 else cfg.W_MAX
            hi_e = np.minimum(np.minimum(hi, tope_manga), expo)
            if hi_e.sum() >= expo - 1e-12:
                break
            expo = float(hi_e.sum())
        if expo < min(topes.values()) - 1e-9 and intento == 0:
            topes["techos_kelly_y_concentracion"] = expo
        lo = np.where(hi_e >= cfg.W_MIN * expo, cfg.W_MIN * expo, 0.0)    # piso condicional
        lo_e = O.ajustar_cotas_por_grupo(lo, grupos, expo)
        if lo_e.sum() > expo:
            lo_e = lo_e * expo / lo_e.sum()
        info["piso"], info["techo_efectivo"] = lo_e.copy(), hi_e.copy()
        w, opt = O.optimizar(obj_m, obj_v, lo_e, hi_e, expo, ineq, ineq_matriz if ineq_m else None,
                             semillas_extra=[w_prev if w_prev.sum() > 0 else None],
                             n_muestras=cfg.N_MUESTRAS, n_semillas=cfg.N_SEMILLAS_SLSQP,
                             maxiter=cfg.MAXITER_SLSQP, rng=ctx.rng)
        if w is not None:
            break
        if not cfg.PERMITIR_EFECTIVO:
            # Mandato 100% invertido: ni el CVaR ni Kelly pueden bajar la exposición.
            # 1er fallo → el CVaR se vuelve restricción blanda; 2º fallo → techos de Kelly
            # relajados a W_MAX. Ambos se registran.
            if "aviso_cvar" not in info and cfg.USAR_CVAR:
                info["aviso_cvar"] = "CVaR_MAX inalcanzable con Σw=1; se optimizó sin la restricción"
                ineq = [f for f in ineq[:len(grupos)]]
                ineq_m = [f for f in ineq_m[:len(grupos)]]
            else:
                info["aviso"] = "Techos de Kelly + topes de grupo infactibles con Σw=1: techos relajados a W_MAX"
                hi = np.where(eleg, cfg.W_MAX, 0.0)
                n_pos = int((hi > 0).sum())
                expo = 1.0
            continue
        topes[f"cvar_intento_{intento + 1}"] = expo * 0.85
        expo *= 0.85
    if w is None:
        info.update({"exposicion": 0.0, "limite": "CVaR inalcanzable", "topes_previos": topes})
        return np.zeros(N), info

    # 5) Topes ex-post con la mezcla elegida (nunca se escala hacia arriba)
    x = w / w.sum()
    post = {}
    if cfg.PERMITIR_EFECTIVO:
        if cfg.USAR_EXPOSICION_KELLY:
            post["kelly_portafolio"] = K.exposicion_kelly(x, mu_ex, S, c)
        if cfg.USAR_VOL_OBJETIVO:
            post["vol_objetivo"] = cfg.VOL_OBJETIVO / np.sqrt(max(x @ S_ewma @ x, 1e-18))
    e_post = min([w.sum()] + list(post.values()))
    if e_post < w.sum() - 1e-9:
        w = x * max(e_post, 0.0)

    comp = componentes_fitness_v2(rend_port(w[None, :]), rf, fa, pf, cortes,
                                  M.ratio_diversificacion_matriz(w[None, :], S))
    todos = {**topes, **{f"{k}_post": v for k, v in post.items()}}
    info.update({
        "exposicion": float(w.sum()), "topes_previos": topes, "topes_post": post,
        "limite": min(todos, key=todos.get),
        "cvar_entrenamiento": float(cvar_m(w[None, :])[0]),
        "vol_ewma": float(np.sqrt(x @ S_ewma @ x)),
        "fitness_entrenamiento": {k: float(np.asarray(v).ravel()[0]) for k, v in comp.items()},
        **{f"opt_{k}": v for k, v in opt.items()},
    })
    return w, info


def con_config(estrategia: Callable, **cambios) -> Callable:
    """Variante de una estrategia con parámetros distintos (para ablación y sensibilidad)."""
    def envoltura(ctx: Contexto):
        ctx2 = Contexto(ctx.fecha, ctx.R, ctx.P, ctx.rf, ctx.fa, ctx.w_prev, ctx.cfg.con(**cambios),
                        ctx.dd_actual, ctx.estado)
        return estrategia(ctx2)
    envoltura.__name__ = f"{estrategia.__name__}_{'_'.join(cambios)}"
    return envoltura


ESTRATEGIAS: Dict[str, Callable] = {
    "1/N (Equiponderado)": equiponderado,
    "Original · Mín. Varianza": original_min_varianza,
    "Original · Máx. Sharpe": original_max_sharpe,
    "Original · Máx. Fitness": original_max_fitness,
    "Kelly fraccional (objetivo)": kelly_objetivo,
    "Mejorado (Fitness v2 + Kelly)": mejorado,
    "Mejorado · 100% invertido": con_config(mejorado, PERMITIR_EFECTIVO=False),
}
