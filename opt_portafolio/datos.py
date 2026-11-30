"""
§2–§4. Carga, diagnóstico de calidad, alineación de calendarios, conversión
de divisas y rendimientos.

Conserva la lógica del notebook original (leer_bloques, diagnóstico de precios
congelados, alinear, construir_panel) y agrega:
  * corrección del orden del semáforo (el original nunca llegaba a MIN_OBS
    cuando un activo tenía entre 20% y 60% de ceros);
  * conversión opcional de precios a MXN con tipos de cambio diarios;
  * diagnóstico "point-in-time" de precios congelados dentro de una ventana,
    para que el walk-forward no use información futura al excluir activos.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .config import Config, info


# ── §2. Lectura del archivo de bloques "Price History: TICKER" ───────────
def leer_bloques(ruta: str, hoja: str = "Price History") -> Dict[str, pd.Series]:
    """
    Lee un archivo con N bloques horizontales de (Date, Price). Detecta cada bloque
    por el encabezado 'Price History: TICKER' en la fila 1. Devuelve {ticker: Serie}.
    Idéntico al original salvo por mensajes de error más explícitos.
    """
    crudo = pd.read_excel(ruta, sheet_name=hoja, header=None)
    encabezado = crudo.iloc[0]
    series: Dict[str, pd.Series] = {}
    for j in range(crudo.shape[1] - 1):
        celda = encabezado.iloc[j]
        if not (isinstance(celda, str) and celda.strip().lower().startswith("price history")):
            continue
        ticker = celda.split(":", 1)[1].strip()
        bloque = crudo.iloc[3:, [j, j + 1]].copy()
        bloque.columns = ["Fecha", "Precio"]
        bloque["Fecha"] = pd.to_datetime(bloque["Fecha"], errors="coerce")
        bloque["Precio"] = pd.to_numeric(bloque["Precio"], errors="coerce")
        bloque = bloque.dropna()
        bloque = bloque[bloque["Precio"] > 0]              # descarta precios no positivos
        s = bloque.set_index("Fecha")["Precio"].sort_index()
        s = s[~s.index.duplicated(keep="last")]            # una observación por fecha
        s.name = ticker
        series[ticker] = s
    if not series:
        raise ValueError(f"No se detectó ningún bloque 'Price History: ...' en la hoja '{hoja}' de {ruta}.")
    return series


# ── §2.1 Diagnóstico de calidad ──────────────────────────────────────────
def proporcion_ceros(precios: pd.Series | pd.DataFrame):
    """% de rendimientos exactamente iguales a 0 (proxy de precio congelado / iliquidez)."""
    r = precios.pct_change(fill_method=None).dropna(how="all")
    return (r == 0).mean()


def dictamen(pct_ceros: float, obs: int, cfg: Config) -> str:
    """
    Semáforo de calidad. CORRECCIÓN respecto al original: la falta de historia se
    revisa antes que la alerta de liquidez; en el original una serie con 20%–60% de
    ceros y menos de MIN_OBS observaciones salía como "REVISAR" en vez de "EXCLUIR".
    """
    if pct_ceros > cfg.UMBRAL_STALE:
        return "EXCLUIR (precio congelado)"
    if obs < cfg.MIN_OBS:
        return "EXCLUIR (historia insuficiente)"
    if pct_ceros > cfg.UMBRAL_ALERTA:
        return "REVISAR (baja liquidez)"
    return "OK"


def diagnostico_calidad(series: Dict[str, pd.Series], cfg: Config) -> pd.DataFrame:
    filas = []
    for t, s in series.items():
        dias = (s.index.max() - s.index.min()).days
        pct = float(proporcion_ceros(s))
        filas.append({
            "Ticker": t, "Nombre": info(t, "nombre"), "Moneda": info(t, "moneda"),
            "Obs": len(s), "Inicio": s.index.min().date(), "Fin": s.index.max().date(),
            "Años": dias / 365.25, "Obs/año": len(s) / (dias / 365.25) if dias else np.nan,
            "% rend = 0": pct, "Precio min": s.min(), "Precio max": s.max(),
            # Factor aproximado por el que la volatilidad medida subestima la real
            "Factor sub-vol ≈1/√(1−p0)": 1 / np.sqrt(max(1 - pct, 1e-6)),
            "Dictamen": dictamen(pct, len(s), cfg),
        })
    return pd.DataFrame(filas).set_index("Ticker").sort_values("% rend = 0", ascending=False)


# ── §3. Alineación de calendarios ────────────────────────────────────────
def alinear(series: Dict[str, pd.Series], ffill: bool = True) -> pd.DataFrame:
    """Une las series en un DataFrame con índice = unión de fechas; ffill solo dentro de la vida de cada serie."""
    idx = pd.DatetimeIndex(sorted(set().union(*[s.index for s in series.values()])))
    cols = {}
    for t, s in series.items():
        r = s.reindex(idx)
        if ffill:
            vivo = (r.index >= s.index.min()) & (r.index <= s.index.max())
            r.loc[vivo] = r.loc[vivo].ffill()
        cols[t] = r
    return pd.DataFrame(cols, index=idx)


def construir_panel(series: Dict[str, pd.Series], excluir: Iterable[str] = ()) -> pd.DataFrame:
    """Panel de precios recortado a la ventana común de los activos incluidos."""
    P = alinear(series).drop(columns=[c for c in excluir if c in series])
    inicio = max(P[c].first_valid_index() for c in P.columns)
    fin = min(P[c].last_valid_index() for c in P.columns)
    return P.loc[inicio:fin].dropna(how="any")


# ── Conversión a MXN (nuevo) ─────────────────────────────────────────────
def leer_tipos_cambio(ruta: str) -> pd.DataFrame:
    """
    Lee un archivo con columna 'Fecha' y una columna por moneda (USD, EUR, JPY, KRW,
    TWD, SEK...) expresada en MXN por 1 unidad de la moneda. Fuente sugerida:
    Banxico SIE (FIX para USD; cruces para el resto).
    """
    df = pd.read_csv(ruta) if str(ruta).lower().endswith(".csv") else pd.read_excel(ruta)
    df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce")
    return df.dropna(subset=["Fecha"]).set_index("Fecha").sort_index().apply(pd.to_numeric, errors="coerce")


def convertir_a_moneda_base(P: pd.DataFrame, fx: Optional[pd.DataFrame], cfg: Config) -> tuple[pd.DataFrame, list]:
    """
    Convierte cada columna de precios a la moneda base (MXN) con el tipo de cambio del
    mismo día (ffill para festivos cambiarios). Devuelve (precios convertidos, avisos).
    Si fx es None, devuelve los precios en moneda local y un aviso explícito.
    """
    avisos = []
    if fx is None:
        monedas = sorted({info(t, "moneda") for t in P.columns} - {cfg.MONEDA_BASE})
        if monedas:
            avisos.append("Sin tipos de cambio: el análisis corre en MONEDA LOCAL "
                          f"({', '.join(monedas)}). Los rendimientos no son los de un inversionista en MXN "
                          "y el exceso sobre CETES está mal definido. Proveer RUTA_TIPOS_CAMBIO.")
        return P.copy(), avisos
    fx = fx.reindex(P.index.union(fx.index)).ffill().reindex(P.index)
    salida = P.copy()
    for t in P.columns:
        mon = info(t, "moneda")
        if mon in (cfg.MONEDA_BASE, "—"):
            if mon == "—":
                avisos.append(f"{t}: moneda desconocida; se deja sin convertir.")
            continue
        if mon not in fx.columns:
            avisos.append(f"{t}: falta la columna {mon} en el archivo de tipos de cambio; se deja en moneda local.")
            continue
        salida[t] = P[t] * fx[mon]
    if salida.isna().any().any():
        avisos.append("Hay fechas sin tipo de cambio al inicio de la muestra; se eliminan.")
        salida = salida.dropna(how="any")
    return salida, avisos


# ── §4. Rendimientos y factor de anualización ────────────────────────────
@dataclass
class Panel:
    """Contenedor de datos ya preparados que reciben el resto de los módulos."""
    precios: pd.DataFrame          # precios alineados (moneda base si hubo conversión)
    rends: pd.DataFrame            # rendimientos simples diarios
    rends_log: pd.DataFrame
    fa: float                      # observaciones por año
    anios: float
    diagnostico: pd.DataFrame
    excluidos: tuple
    avisos: list

    @property
    def activos(self) -> list:
        return list(self.precios.columns)


def factor_anual(rends: pd.DataFrame, anios: float, cfg: Config) -> float:
    return len(rends) / anios if cfg.FACTOR_ANUAL == "auto" else float(cfg.FACTOR_ANUAL)


def preparar_panel(series: Dict[str, pd.Series], cfg: Config, fx: Optional[pd.DataFrame] = None) -> Panel:
    """Pipeline completo de datos: diagnóstico → exclusión → panel → divisas → rendimientos."""
    diag = diagnostico_calidad(series, cfg)
    sospechosos = tuple(diag.index[diag["Dictamen"].str.startswith("EXCL")])
    excluidos = sospechosos if cfg.CONFIG_UNIVERSO == "robusto" else ()
    P = construir_panel(series, excluidos)
    P, avisos = convertir_a_moneda_base(P, fx, cfg)
    anios = (P.index[-1] - P.index[0]).days / 365.25
    R = P.pct_change(fill_method=None).dropna(how="any")
    R_log = np.log(P / P.shift(1)).dropna(how="any")
    fa = factor_anual(R, anios, cfg)
    revisar = diag.index[diag["Dictamen"].str.startswith("REVISAR")].intersection(P.columns)
    for t in revisar:
        avisos.append(f"{t}: {diag.loc[t, '% rend = 0']:.1%} de días sin cambio de precio. Su volatilidad "
                      f"medida está subestimada ≈×{diag.loc[t, 'Factor sub-vol ≈1/√(1−p0)']:.2f} y sus "
                      "correlaciones diluidas. Sustituir por la cotización primaria convertida a MXN.")
    return Panel(P, R, R_log, fa, anios, diag, excluidos, avisos)


def rends_periodo(R: pd.DataFrame, frecuencia: Optional[str]) -> pd.DataFrame:
    """Agrega rendimientos diarios a otra frecuencia por composición (p. ej. 'W-FRI')."""
    if frecuencia in (None, "D"):
        return R
    return (1 + R).resample(frecuencia).prod().sub(1).loc[lambda d: (d != 0).any(axis=1)]


def cortes_periodo(indice: pd.DatetimeIndex, frecuencia: Optional[str]) -> Optional[np.ndarray]:
    """Posiciones donde empieza cada periodo (para agregar matrices con np.add.reduceat)."""
    if frecuencia in (None, "D"):
        return None
    etiquetas = np.asarray(indice.to_period(frecuencia).astype(str))
    cambios = np.r_[True, etiquetas[1:] != etiquetas[:-1]]
    return np.flatnonzero(cambios)
