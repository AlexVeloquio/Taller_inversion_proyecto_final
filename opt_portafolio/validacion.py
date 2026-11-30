"""
§V. Validación: ¿el modelo mejorado aporta valor fuera de muestra?

  * tabla_metricas       métricas OOS homogéneas para todas las estrategias
                         (mismas fechas, mismos costos, misma rf de evaluación)
  * bootstrap_vs         bootstrap estacionario por bloques de la diferencia contra 1/N
  * ablacion             apaga un componente a la vez → qué aporta cada uno
  * sensibilidad         mueve un parámetro a la vez → estabilidad de la conclusión
  * dsr_de_pruebas       Deflated Sharpe con TODAS las variantes probadas
  * verificar_no_anticipacion   prueba de look-ahead del motor
  * reconciliar_con_pdf  la réplica del original debe reproducir las cifras del PDF

Regla de decisión (taller, notas del 9-nov): si no supera a 1/N fuera de muestra
y neto de costos, no justifica su complejidad.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Dict

import numpy as np
import pandas as pd

from . import metricas as M
from .backtest import ResultadoBacktest, simular
from .config import Config
from .datos import Panel, cortes_periodo
from .fitness import ParamsFitness, componentes_fitness_v1, componentes_fitness_v2


# ── Métricas OOS ─────────────────────────────────────────────────────────
def tabla_metricas(res: Dict[str, ResultadoBacktest], panel: Panel, cfg: Config,
                   benchmark: str = "1/N (Equiponderado)") -> pd.DataFrame:
    fa, rf = panel.fa, cfg.TASA_LIBRE
    pf2 = ParamsFitness.desde_config(cfg)
    filas = {}
    r_b = res[benchmark].rends if benchmark in res else None
    for nombre, rb in res.items():
        r = rb.rends
        d = M.resumen_serie(r, rf, fa, cfg.NIVEL_VAR, cfg.DDOF)
        d["Fitness v1 (evaluación)"] = float(componentes_fitness_v1(r.values, rf, fa)["Fitness"][0])
        # Fitness v2 sin el multiplicador DR (que depende de Σ ex-ante, no de la serie realizada)
        pf_eval = replace(pf2, exp_diversificacion=0.0)
        d["Fitness v2 (evaluación)"] = float(componentes_fitness_v2(
            r.values, rf, fa, pf_eval, cortes_periodo(r.index, pf_eval.omega_frecuencia))["Fitness"][0])
        anios = len(r) / fa
        po = rb.pesos_objetivo
        d["Exposición media"] = float(rb.exposicion.mean())
        d["HHI medio (parte invertida)"] = float(np.nanmean([M.hhi(w) for w in po.values if w.sum() > 0])) if len(po) else np.nan
        d["N efectivo medio"] = 1 / d["HHI medio (parte invertida)"] if d["HHI medio (parte invertida)"] else np.nan
        d["Peso máximo observado"] = float(po.values.max()) if len(po) else np.nan
        d["Rotación anual"] = float(rb.rotacion.sum() / anios)
        d["Costos totales (% capital)"] = float(rb.costos.sum())
        if r_b is not None and nombre != benchmark:
            ir, t = M.information_ratio(r.values, r_b.loc[r.index].values, fa)
            d["IR vs 1/N"], d["t(IR)"] = ir, t
        filas[nombre] = d
    return pd.DataFrame(filas).T


# ── Bootstrap estacionario (Politis y Romano 1994) ───────────────────────
def _indices_estacionarios(T: int, bloque: int, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / bloque
    idx = np.empty(T, dtype=int)
    idx[0] = rng.integers(T)
    for t in range(1, T):
        idx[t] = rng.integers(T) if rng.random() < p else (idx[t - 1] + 1) % T
    return idx


def bootstrap_vs(r: pd.Series, r_b: pd.Series, panel: Panel, cfg: Config) -> dict:
    """Distribución de Δ(Sharpe), Δ(CAGR) y Δ(Fitness v1) contra el benchmark, remuestreando días pareados."""
    fa, rf = panel.fa, cfg.TASA_LIBRE
    a, b = r.values, r_b.loc[r.index].values
    rng = np.random.default_rng(cfg.SEMILLA)
    ds, dc, df_ = [], [], []
    for _ in range(cfg.N_BOOTSTRAP):
        i = _indices_estacionarios(len(a), cfg.BLOQUE_BOOTSTRAP, rng)
        x, y = a[i], b[i]
        ds.append(M.sharpe_aritmetico(x, rf, fa)[0] - M.sharpe_aritmetico(y, rf, fa)[0])
        dc.append(M.cagr(x, fa)[0] - M.cagr(y, fa)[0])
        f = componentes_fitness_v1(np.c_[x, y], rf, fa)["Fitness"]
        df_.append(f[0] - f[1])
    ds, dc, df_ = map(np.asarray, (ds, dc, df_))
    return {
        "ΔSharpe medio": ds.mean(), "ΔSharpe IC90": (np.percentile(ds, 5), np.percentile(ds, 95)),
        "P(ΔSharpe > 0)": (ds > 0).mean(),
        "ΔCAGR medio": dc.mean(), "P(ΔCAGR > 0)": (dc > 0).mean(),
        "ΔFitness medio": np.nanmean(df_), "P(ΔFitness > 0)": np.nanmean(df_ > 0),
    }


# ── Ablación y sensibilidad ──────────────────────────────────────────────
ABLACIONES = {
    "Base": {},
    "Sin Kelly (techos ni exposición)": dict(USAR_TOPE_KELLY_ACTIVO=False, USAR_EXPOSICION_KELLY=False),
    "Sin momentum (IC = 0)": dict(IC_MOMENTUM=0.0),
    "Sin volatilidad objetivo": dict(USAR_VOL_OBJETIVO=False),
    "Sin CVaR": dict(USAR_CVAR=False),
    "Sin diversificación en Fitness": dict(EXP_DIVERSIFICACION=0.0),
    "Sin Martin (Calmar 1/3)": dict(EXP_MARTIN=0.0, EXP_CALMAR=1 / 3),
    "Fitness original (v1) en vez de v2": dict(EXP_SORTINO=1 / 3, EXP_CALMAR=1 / 3, EXP_MARTIN=0.0,
                                               EXP_OMEGA=1 / 3, EXP_DIVERSIFICACION=0.0,
                                               OMEGA_FRECUENCIA=None, RATIO_TOPE=np.inf),
    "Sin regla de corte": dict(REGLA_CORTE=False),
    "Sin penalización de rotación": dict(PENALIZACION_ROTACION=0.0),
    "Prior de equilibrio (1/N)": dict(MU_PRIOR="equilibrio"),
    "Prior Bayes-Stein (histórico)": dict(MU_PRIOR="bayes_stein"),
    "Σ diaria (sin corrección asíncrona)": dict(FRECUENCIA_COV="D"),
}

SENSIBILIDAD = {
    "KELLY_FRACCION": [0.25, 0.5, 1.0],
    "IC_MOMENTUM": [0.0, 0.03, 0.06],
    "VOL_OBJETIVO": [0.15, 0.20, 0.25],
    "SHARPE_PRIOR": [0.10, 0.20, 0.30],
    "PENALIZACION_ROTACION": [0.0, 0.10, 0.30],
    "VENTANA_ENTRENAMIENTO": [378, 504, 756],
}


def _correr_variantes(variantes: Dict[str, dict], estrategia: Callable, panel: Panel, cfg: Config,
                      verbose: bool) -> Dict[str, ResultadoBacktest]:
    salida = {}
    for nombre, cambios in variantes.items():
        if verbose:
            print(f"  · {nombre:<40}", end="", flush=True)
        import time
        t0 = time.time()
        salida[nombre] = simular(nombre, estrategia, panel, cfg.con(**cambios))
        if verbose:
            print(f"{time.time() - t0:6.1f} s")
    return salida


def ablacion(estrategia: Callable, panel: Panel, cfg: Config, variantes=None, verbose=True):
    return _correr_variantes(variantes or ABLACIONES, estrategia, panel, cfg, verbose)


def sensibilidad(estrategia: Callable, panel: Panel, cfg: Config, grid=None, verbose=True):
    grid = grid or SENSIBILIDAD
    variantes = {}
    for p, valores in grid.items():
        for v in valores:
            variantes[f"{p} = {v}"] = {p: v}
    return _correr_variantes(variantes, estrategia, panel, cfg, verbose)


def alinear_periodo(res: Dict[str, ResultadoBacktest]) -> Dict[str, ResultadoBacktest]:
    """Recorta todas las corridas al periodo común (necesario si cambian las ventanas)."""
    inicio = max(r.rends.index[0] for r in res.values())
    fin = min(r.rends.index[-1] for r in res.values())
    for r in res.values():
        r.rends = r.rends.loc[inicio:fin]
    return res


def dsr_de_pruebas(res: Dict[str, ResultadoBacktest], elegido: str, panel: Panel, cfg: Config) -> dict:
    """Deflated Sharpe del 'elegido' considerando todas las variantes como pruebas (SR diario)."""
    rf_d = (1 + cfg.TASA_LIBRE) ** (1 / panel.fa) - 1
    srs = [((r.rends - rf_d).mean() / (r.rends - rf_d).std(ddof=1)) for r in res.values()]
    x = res[elegido].rends.values
    return {"N pruebas": len(srs), "PSR(SR>0)": M.psr(x, 0.0, rf_d),
            "SR* esperado por azar (diario)": M.sr_maximo_esperado(np.var(srs, ddof=1), len(srs)),
            "DSR": M.dsr(x, srs, rf_d)}


# ── Look-ahead ───────────────────────────────────────────────────────────
def verificar_no_anticipacion(estrategia: Callable, panel: Panel, cfg: Config, corte: float = 0.8,
                              semilla: int = 1) -> dict:
    """
    Corre el backtest dos veces: con los datos reales y con todos los datos posteriores a
    la fecha de corte alterados al azar. Todas las decisiones tomadas hasta la fecha de
    corte deben ser idénticas. Si no lo son, el código está usando información futura.
    """
    from dataclasses import replace
    T = len(panel.rends)
    k = int(T * corte)
    rng = np.random.default_rng(semilla)
    R2 = panel.rends.copy()
    R2.iloc[k + 1:] = R2.iloc[k + 1:].values * rng.uniform(-3, 3, R2.iloc[k + 1:].shape)
    P2 = panel.precios.copy()
    P2.iloc[k + 2:] = P2.iloc[k + 1] .values * np.cumprod(1 + R2.iloc[k + 1:].clip(-0.9, None).values, axis=0)
    panel2 = replace(panel, rends=R2, precios=P2)
    a = simular("real", estrategia, panel, cfg)
    b = simular("alterado", estrategia, panel2, cfg)
    fecha_corte = panel.rends.index[k]
    pa = a.pesos_objetivo.loc[:fecha_corte]
    pb = b.pesos_objetivo.loc[:fecha_corte]
    dif = float(np.abs(pa.values - pb.values).max()) if len(pa) else 0.0
    return {"decisiones comparadas": len(pa), "diferencia máxima": dif, "sin look-ahead": dif < 1e-10,
            "fecha de corte": fecha_corte.date()}


# ── Conciliación contra el PDF ───────────────────────────────────────────
REFERENCIA_PDF = pd.DataFrame({
    # Tabla FIT_ACT y METRICAS del notebook (rf = 0, ventana 2021-09-07 → 2026-09-07, modo robusto)
    "CAGR":    {"RHM-DE": .6691, "2330-TW": .3193, "005930-KR": .2947, "9984-JP": .3081, "ASMLN-MX": .1132,
                "SAP-DE": .0761, "6954-JP": .0254, "6861-JP": .0152, "SIVE-SE": .0234, "6506-JP": -.0474},
    "Vol anual": {"RHM-DE": .4358, "2330-TW": .3035, "005930-KR": .4087, "9984-JP": .5530, "ASMLN-MX": .4121,
                  "SAP-DE": .2904, "6954-JP": .3669, "6861-JP": .3415, "SIVE-SE": 1.1032, "6506-JP": .4352},
    "Max Drawdown": {"RHM-DE": -.5240, "2330-TW": -.4568, "005930-KR": -.4317, "9984-JP": -.5105,
                     "ASMLN-MX": -.5298, "SAP-DE": -.5422, "6954-JP": -.4230, "6861-JP": -.3997,
                     "SIVE-SE": -.9357, "6506-JP": -.6161},
    "Sortino": {"RHM-DE": 2.371, "2330-TW": 1.633, "005930-KR": 1.128, "9984-JP": .849, "ASMLN-MX": .409,
                "SAP-DE": .379, "6954-JP": .101, "6861-JP": .069, "SIVE-SE": .039, "6506-JP": -.158},
    "Calmar": {"RHM-DE": 1.277, "2330-TW": .699, "005930-KR": .683, "9984-JP": .604, "ASMLN-MX": .214,
               "SAP-DE": .140, "6954-JP": .060, "6861-JP": .038, "SIVE-SE": .025, "6506-JP": -.077},
    "Omega": {"RHM-DE": 1.289, "2330-TW": 1.208, "005930-KR": 1.182, "9984-JP": 1.153, "ASMLN-MX": 1.129,
              "SAP-DE": 1.074, "6954-JP": 1.048, "6861-JP": 1.040, "SIVE-SE": 1.120, "6506-JP": 1.020},
    "Fitness": {"RHM-DE": 1.574, "2330-TW": 1.113, "005930-KR": .969, "9984-JP": .839, "ASMLN-MX": .462,
                "SAP-DE": .385, "6954-JP": .185, "6861-JP": .140, "SIVE-SE": .103, "6506-JP": -.231},
})
REFERENCIA_PDF_GLOBAL = {"Observaciones": 1301, "Factor anual": 260.2, "Vol equiponderado": 0.2447,
                         "Vol mínima varianza": 0.1981, "Fitness máximo": 1.942}
TOLERANCIA = {"CAGR": 6e-4, "Vol anual": 6e-4, "Max Drawdown": 6e-4, "Sortino": 6e-3, "Calmar": 6e-3,
              "Omega": 6e-3, "Fitness": 6e-3}


def reconciliar_con_pdf(metricas_activo: pd.DataFrame, extras: dict) -> pd.DataFrame:
    """Diferencia celda a celda contra las cifras impresas en el PDF. Debe salir todo 'OK'."""
    filas = []
    for col, tol in TOLERANCIA.items():
        for t, ref in REFERENCIA_PDF[col].items():
            if t not in metricas_activo.index:
                filas.append({"Concepto": col, "Activo": t, "PDF": ref, "Modelo": np.nan, "Dif": np.nan,
                              "Estado": "FALTA"})
                continue
            v = float(metricas_activo.loc[t, col])
            filas.append({"Concepto": col, "Activo": t, "PDF": ref, "Modelo": v, "Dif": v - ref,
                          "Estado": "OK" if abs(v - ref) <= tol else "REVISAR"})
    for k, ref in REFERENCIA_PDF_GLOBAL.items():
        v = extras.get(k, np.nan)
        tol = 0.5 if k == "Observaciones" else (0.06 if k == "Factor anual" else (0.02 if k == "Fitness máximo" else 6e-4))
        filas.append({"Concepto": k, "Activo": "—", "PDF": ref, "Modelo": v, "Dif": v - ref,
                      "Estado": "OK" if np.isfinite(v) and abs(v - ref) <= tol else "REVISAR"})
    return pd.DataFrame(filas)
