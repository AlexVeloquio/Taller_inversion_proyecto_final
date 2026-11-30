"""
Generador de DATOS SINTÉTICOS para pruebas de software.

⚠ Estos datos NO representan a ningún activo real ni al portafolio del equipo.
Sus parámetros son arbitrarios y sirven solo para verificar que el código corre,
respeta restricciones y no usa información futura. Ningún número obtenido con
ellos debe reportarse como resultado.

Reproduce la ESTRUCTURA del archivo ACCIONES.xlsx: bloques horizontales
'Price History: TICKER' con columnas (Date, Price), calendarios distintos por
activo, una serie con precio congelado y una con historia corta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generar_precios(n_activos: int = 10, anios: float = 5.0, semilla: int = 7) -> dict[str, pd.Series]:
    rng = np.random.default_rng(semilla)
    fechas = pd.bdate_range("2021-01-04", periods=int(252 * anios))
    T = len(fechas)
    # Un factor común + dos "clusters" + ruido t de Student (colas gruesas)
    f_mkt = rng.standard_t(4, T) * 0.008
    f_c1 = rng.standard_t(4, T) * 0.006
    f_c2 = rng.standard_t(4, T) * 0.006
    series = {}
    for i in range(n_activos):
        beta = 0.6 + 0.8 * rng.random()
        carga1 = 0.9 if i < n_activos // 2 else 0.0
        carga2 = 0.0 if i < n_activos // 2 else 0.9
        drift = rng.normal(0.0003, 0.0004)
        idio = rng.standard_t(4, T) * (0.008 + 0.012 * rng.random())
        r = drift + beta * f_mkt + carga1 * f_c1 + carga2 * f_c2 + idio
        p = 100 * np.exp(np.cumsum(np.log1p(np.clip(r, -0.5, 1.0))))
        # Calendarios distintos: cada activo pierde ~3% de los días (festivos propios)
        vivo = rng.random(T) > 0.03
        series[f"SINT{i + 1:02d}"] = pd.Series(p[vivo], index=fechas[vivo])
    # Serie congelada (debe excluirse)
    p = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, T)))
    congelada = np.where(rng.random(T) < 0.8, np.nan, p)
    series["CONGELADA"] = pd.Series(congelada, index=fechas).ffill().bfill()
    # Historia corta (debe excluirse por MIN_OBS)
    series["CORTA"] = pd.Series(80 * np.exp(np.cumsum(rng.normal(0, 0.01, 120))), index=fechas[-120:])
    return series


def escribir_bloques(series: dict[str, pd.Series], ruta: str, hoja: str = "Price History") -> None:
    """Escribe el formato de bloques horizontales (fechas de más reciente a más antigua, como FactSet)."""
    largo = max(len(s) for s in series.values()) + 3
    columnas = []
    for t, s in series.items():
        s = s.sort_index(ascending=False)
        col_f = [f"Price History: {t}", None, "Date"] + list(s.index) + [None] * (largo - 3 - len(s))
        col_p = [None, None, "Price"] + list(s.values) + [None] * (largo - 3 - len(s))
        columnas += [col_f, col_p, [None] * largo]
    df = pd.DataFrame(columnas).T
    df.to_excel(ruta, sheet_name=hoja, header=False, index=False)


if __name__ == "__main__":
    import sys
    destino = sys.argv[1] if len(sys.argv) > 1 else "PRECIOS_SINTETICOS.xlsx"
    escribir_bloques(generar_precios(), destino)
    print(f"Archivo sintético escrito en {destino} (solo para pruebas).")
