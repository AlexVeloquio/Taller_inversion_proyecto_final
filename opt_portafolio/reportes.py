"""
§14 (ampliado). Reportes: Excel con todas las tablas y gráficas PNG.

Paleta institucional navy + dorado. En el Excel, los encabezados van en navy;
los parámetros de entrada (hoja Config) en azul, siguiendo la convención
azul = inputs, negro = cálculos.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd

NAVY, DORADO, GRIS = "#1F2A44", "#C9A227", "#7F8C8D"
PALETA = [NAVY, DORADO, "#4A6FA5", "#8C6D1F", "#2E8B57", "#B03A2E", "#6C5B7B", GRIS, "#17A2B8", "#E67E22"]


def _aplanar_decisiones(res) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decisiones → (tabla escalar por fecha, tabla larga por fecha y activo) para trazabilidad."""
    esc, larga = [], []
    for d in res.decisiones:
        fila = {"Fecha": d["fecha"]}
        activos = d.get("activos")
        for k, v in d.items():
            if k in ("fecha", "activos"):
                continue
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    fila[f"{k}.{k2}"] = float(v2) if np.isscalar(v2) else str(v2)
            elif isinstance(v, np.ndarray) and activos is not None and v.shape == (len(activos),):
                for a, x in zip(activos, v):
                    larga.append({"Fecha": d["fecha"], "Activo": a, "Campo": k, "Valor": float(x)})
            elif np.isscalar(v) or v is None:
                fila[k] = v
        esc.append(fila)
    return pd.DataFrame(esc), pd.DataFrame(larga)


def exportar_excel(ruta: str, hojas: Dict[str, pd.DataFrame]) -> None:
    import re
    from openpyxl.styles import Font, PatternFill, Alignment
    with pd.ExcelWriter(ruta, engine="openpyxl") as xl:
        for nombre, df in hojas.items():
            if df is None or len(df) == 0:
                continue
            nombre = re.sub(r"[\[\]:*?/\\·]", " ", nombre)[:31].strip()
            df.to_excel(xl, sheet_name=nombre)
            ws = xl.sheets[nombre]
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor=NAVY.strip("#"))
                c.alignment = Alignment(wrap_text=True, vertical="center")
            ws.freeze_panes = "B2"
            for col in ws.columns:
                ancho = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, ancho + 2), 45)
        if "Config" in xl.sheets:
            for fila in xl.sheets["Config"].iter_rows(min_row=2, min_col=2, max_col=2):
                for c in fila:
                    c.font = Font(color="1F4E9E")          # azul = input


def graficas(res: Dict, carpeta: str, principal: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, FuncFormatter

    os.makedirs(carpeta, exist_ok=True)
    rutas = []
    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})

    # 1) Valor del portafolio y drawdown
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for i, (n, r) in enumerate(res.items()):
        lw = 2.4 if n == principal else 1.3
        a1.plot(r.nav.index, r.nav.values, lw=lw, color=PALETA[i % len(PALETA)], label=n)
        dd = r.nav / r.nav.cummax() - 1
        a2.plot(dd.index, dd.values, lw=lw * 0.8, color=PALETA[i % len(PALETA)])
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:,.0f}"))
    a1.set_title("Fuera de muestra (walk-forward, neto de costos): valor del portafolio", fontweight="bold", color=NAVY)
    a1.legend(fontsize=8, ncol=2)
    a2.yaxis.set_major_formatter(PercentFormatter(1.0))
    a2.set_title("Drawdown", color=NAVY)
    fig.tight_layout()
    rutas.append(os.path.join(carpeta, "01_valor_y_drawdown.png"))
    fig.savefig(rutas[-1]); plt.close(fig)

    # 2) Pesos y exposición del modelo principal
    if principal in res:
        r = res[principal]
        W = r.pesos_diarios
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.stackplot(W.index, W.T.values, labels=W.columns, colors=[PALETA[i % len(PALETA)] for i in range(W.shape[1])], alpha=0.9)
        ax.plot(W.index, W.sum(axis=1), color="black", lw=1.2, ls="--", label="Exposición total")
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_title(f"{principal}: pesos diarios (el hueco hasta 100% está en CETES)", fontweight="bold", color=NAVY)
        ax.legend(fontsize=7, ncol=4, loc="upper left")
        fig.tight_layout()
        rutas.append(os.path.join(carpeta, "02_pesos_modelo_mejorado.png"))
        fig.savefig(rutas[-1]); plt.close(fig)

        # 3) Qué tope limitó la exposición en cada rebalanceo
        esc, _ = _aplanar_decisiones(r)
        if "limite" in esc:
            cuenta = esc["limite"].astype(str).str.replace("_post", "").value_counts()
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh(cuenta.index, cuenta.values, color=DORADO, edgecolor=NAVY)
            ax.set_title("Restricción que fijó la exposición (número de rebalanceos)", color=NAVY, fontweight="bold")
            fig.tight_layout()
            rutas.append(os.path.join(carpeta, "03_restriccion_activa.png"))
            fig.savefig(rutas[-1]); plt.close(fig)
    return rutas
