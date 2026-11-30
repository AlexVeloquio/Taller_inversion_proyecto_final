"""
§11 (reconstruido). Motor de backtest walk-forward sin look-ahead.

Cronología de cada rebalanceo (RETRASO_DIAS = r):
    cierre del día d   → se decide con datos ≤ d (ventana móvil de VENTANA_ENTRENAMIENTO)
    cierre del día d+r → se ejecuta (costos sobre la rotación contra los pesos desviados)
    día d+r+1          → primer rendimiento ganado con los pesos nuevos
Entre rebalanceos los pesos se desvían con el mercado (no se asume rebalanceo diario).
El remanente 1 − Σw gana la tasa de CETES diaria equivalente.

Modos:
    "walk_forward": re-estima en cada fin de periodo con ventana móvil.
    "estatico":     estima una vez con el primer PROPORCION_IS de la muestra y mantiene
                    esos pesos objetivo (rebalanceando a ellos) en el resto (IS/OOS 75/25).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from .config import Config
from .datos import Panel
from .estrategias import Contexto


@dataclass
class ResultadoBacktest:
    nombre: str
    nav: pd.Series
    rends: pd.Series
    pesos_objetivo: pd.DataFrame
    pesos_diarios: pd.DataFrame
    rotacion: pd.Series
    costos: pd.Series
    decisiones: list = field(default_factory=list)

    @property
    def exposicion(self) -> pd.Series:
        return self.pesos_diarios.sum(axis=1)


def posiciones_decision(indice: pd.DatetimeIndex, frecuencia: str, desde: int) -> list[int]:
    """Último día hábil de cada periodo, a partir de la posición 'desde'."""
    per = np.asarray(indice.to_period(frecuencia).astype(str))
    fin_de_periodo = np.r_[per[1:] != per[:-1], True]
    return [i for i in np.flatnonzero(fin_de_periodo) if i >= desde]


def simular(nombre: str, estrategia: Callable, panel: Panel, cfg: Config,
            modo: str = "walk_forward", inicio: Optional[int] = None) -> ResultadoBacktest:
    R, P, fa = panel.rends, panel.precios, panel.fa
    idx, act = R.index, list(R.columns)
    N, T = len(act), len(R)
    rf_d = (1 + cfg.TASA_LIBRE) ** (1 / fa) - 1
    costo = np.array([cfg.costo_unitario(a) for a in act])
    V = cfg.VENTANA_ENTRENAMIENTO

    if modo == "walk_forward":
        d0 = V - 1 if inicio is None else inicio
        decisiones = posiciones_decision(idx, cfg.FRECUENCIA_REBALANCEO, d0)
        if not decisiones:
            raise ValueError("La muestra es más corta que la ventana de entrenamiento.")
        ventana = lambda d: R.iloc[max(0, d - V + 1): d + 1]
    elif modo == "estatico":
        corte = int(T * cfg.PROPORCION_IS) - 1
        decisiones = [corte] + [d for d in posiciones_decision(idx, cfg.FRECUENCIA_REBALANCEO, corte + 1)]
        ventana = lambda d: R.iloc[: corte + 1]
    else:
        raise ValueError(f"Modo desconocido: {modo}")

    retraso = cfg.RETRASO_DIAS
    ejecucion = {d + 1 + retraso: d for d in decisiones if d + 1 + retraso < T}
    e0 = min(ejecucion)
    w = np.zeros(N)
    nav, pico = cfg.CAPITAL, cfg.CAPITAL
    estado: dict = {}
    pendientes: Dict[int, np.ndarray] = {}
    objetivo_fijo = None
    reg_nav, reg_w, reg_r = [], [], []
    obj, rot, cst, dec = {}, {}, {}, []

    for t in range(decisiones[0], T):
        # 1) Ejecutar decisión pendiente (rebalanceo al cierre de t−1)
        if t in pendientes:
            w_obj = pendientes.pop(t)
            turn = 0.5 * (np.abs(w_obj - w).sum() + abs(w_obj.sum() - w.sum()))
            c = float(np.abs(w_obj - w) @ costo)
            nav *= (1 - c)
            w = w_obj.copy()
            rot[idx[t]], cst[idx[t]] = turn, c
        # 2) Rendimiento del día
        if t >= e0:
            reg_w.append(w.copy())
            rp = float(w @ R.values[t] + (1 - w.sum()) * rf_d)
            nav *= (1 + rp)
            w = w * (1 + R.values[t]) / (1 + rp)
            reg_nav.append(nav)
            reg_r.append(rp)
            pico = max(pico, nav)
        # 3) Decisión al cierre de t
        if t in decisiones and (t + 1 + retraso) < T:
            if modo == "estatico" and objetivo_fijo is not None:
                w_obj, info = objetivo_fijo.copy(), {"reestimado": False}
            else:
                ctx = Contexto(fecha=idx[t], R=ventana(t), P=P.loc[: idx[t]], rf=cfg.TASA_LIBRE, fa=fa,
                               w_prev=w.copy(), cfg=cfg, dd_actual=nav / pico - 1, estado=estado)
                w_obj, info = estrategia(ctx)
                w_obj = np.clip(np.nan_to_num(np.asarray(w_obj, dtype=float)), 0, None)
                if modo == "estatico":
                    objetivo_fijo = w_obj.copy()
            pendientes[t + 1 + retraso] = w_obj
            obj[idx[t]] = w_obj
            dec.append({"fecha": idx[t], "pesos": w_obj, **info})

    fechas = idx[e0:]
    nav_s = pd.Series(reg_nav, index=fechas, name=nombre)
    return ResultadoBacktest(
        nombre=nombre,
        nav=pd.concat([pd.Series([cfg.CAPITAL], index=[idx[e0 - 1]]), nav_s]),
        rends=pd.Series(reg_r, index=fechas, name=nombre),
        pesos_objetivo=pd.DataFrame(obj, index=act).T,
        pesos_diarios=pd.DataFrame(reg_w, index=fechas, columns=act),
        rotacion=pd.Series(rot, dtype=float), costos=pd.Series(cst, dtype=float),
        decisiones=dec,
    )


def correr(estrategias: Dict[str, Callable], panel: Panel, cfg: Config,
           modo: str = "walk_forward", verbose: bool = True) -> Dict[str, ResultadoBacktest]:
    salida = {}
    for nombre, f in estrategias.items():
        if verbose:
            print(f"  · {nombre:<34}", end="", flush=True)
        import time
        t0 = time.time()
        salida[nombre] = simular(nombre, f, panel, cfg, modo)
        if verbose:
            print(f"{time.time() - t0:6.1f} s")
    return salida
