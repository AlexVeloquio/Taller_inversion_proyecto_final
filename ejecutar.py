"""
Punto de entrada. Sigue el mismo orden de secciones que el notebook original
(§1 … §14) y agrega las etapas nuevas (§K Kelly, §WF walk-forward, §V validación).

Uso:
    python ejecutar.py --precios ACCIONES.xlsx
    python ejecutar.py --precios ACCIONES.xlsx --fx TIPOS_CAMBIO.xlsx --salida resultados
    python ejecutar.py --precios ACCIONES.xlsx --rapido            # prueba rápida
    python ejecutar.py --precios ACCIONES.xlsx --completo          # + ablación y sensibilidad
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd

from opt_portafolio import estimadores as E
from opt_portafolio import kelly as K
from opt_portafolio import metricas as M
from opt_portafolio import original as ORIG
from opt_portafolio import reportes as REP
from opt_portafolio import validacion as V
from opt_portafolio.backtest import correr
from opt_portafolio.config import Config
from opt_portafolio.datos import leer_bloques, leer_tipos_cambio, preparar_panel
from opt_portafolio.estrategias import ESTRATEGIAS, mejorado

warnings.filterwarnings("ignore", category=RuntimeWarning)
PRINCIPAL = "Mejorado (Fitness v2 + Kelly)"


def main():
    ap = argparse.ArgumentParser(description="Optimizador Fitness + Kelly (walk-forward)")
    ap.add_argument("--precios", default="ACCIONES.xlsx")
    ap.add_argument("--fx", default=None, help="Excel/CSV con Fecha y MXN por unidad de cada moneda")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--rapido", action="store_true", help="menos muestras y bootstrap (para probar)")
    ap.add_argument("--completo", action="store_true", help="incluye ablación y sensibilidad")
    args = ap.parse_args()

    # §1 Configuración
    cfg = Config(RUTA_ACCIONES=args.precios, RUTA_TIPOS_CAMBIO=args.fx)
    if args.rapido:
        cfg = cfg.con(N_MUESTRAS=800, N_SEMILLAS_SLSQP=2, MAXITER_SLSQP=80, N_BOOTSTRAP=200)
    os.makedirs(args.salida, exist_ok=True)
    t0 = time.time()
    print(f"§1  rf = {cfg.TASA_LIBRE:.2%} (CETES 28d) | pesos {cfg.W_MIN:.0%}–{cfg.W_MAX:.0%} | "
          f"½ Kelly = {cfg.KELLY_FRACCION} | vol objetivo {cfg.VOL_OBJETIVO:.0%} | CVaR máx {cfg.CVAR_MAX:.1%}")

    # §2–§4 Datos
    series = leer_bloques(cfg.RUTA_ACCIONES, cfg.HOJA)
    fx = leer_tipos_cambio(cfg.RUTA_TIPOS_CAMBIO) if cfg.RUTA_TIPOS_CAMBIO else None
    panel = preparar_panel(series, cfg, fx)
    print(f"§2  {len(series)} series | excluidas: {list(panel.excluidos) or 'ninguna'}")
    print(f"§3  {len(panel.activos)} activos | {panel.precios.index[0]:%Y-%m-%d} → {panel.precios.index[-1]:%Y-%m-%d} "
          f"| {len(panel.rends)} rendimientos | {panel.fa:.1f} obs/año")
    for a in panel.avisos:
        print(f"    ⚠ {a}")

    # §6–§9 Modelo original in-sample (réplica) y conciliación contra el PDF
    met = ORIG.metricas_por_activo(panel, cfg)
    ports = ORIG.portafolios_originales(panel, cfg)
    comparativo = pd.DataFrame([ORIG.resumen_portafolio(w, panel, cfg, n) for n, w in ports.items()]).set_index("Portafolio")
    pesos_orig = pd.DataFrame(ports, index=panel.activos)
    S_m = E.covarianza_muestral(panel.rends, panel.fa, cfg.DDOF)
    extras = {"Observaciones": len(panel.rends), "Factor anual": panel.fa,
              "Vol equiponderado": float(np.sqrt(ports["Equiponderado"] @ S_m @ ports["Equiponderado"])),
              "Vol mínima varianza": float(np.sqrt(ports["Mínima Varianza"] @ S_m @ ports["Mínima Varianza"])),
              "Fitness máximo": comparativo.loc["Máximo Fitness", "Fitness"]}
    concil = V.reconciliar_con_pdf(met, extras)
    n_ok = (concil["Estado"] == "OK").sum()
    print(f"§R  Conciliación contra el PDF: {n_ok}/{len(concil)} celdas OK")

    # §K Kelly in-sample (diagnóstico: por qué no se usa Kelly completo)
    mu_ar = met["Media aritm. anual"].values - cfg.TASA_LIBRE
    tab_k = K.tabla_kelly(panel.activos, mu_ar, S_m, panel.anios, cfg.KELLY_FRACCION)
    w_k = K.kelly_multivariado(mu_ar, S_m)
    tab_k["Kelly multivariado sin restricciones"] = w_k
    w_fit = ports["Máximo Fitness"]
    f_p = K.exposicion_kelly(w_fit, mu_ar, S_m, 1.0)
    print(f"§K  Kelly multivariado in-sample: exposición neta {w_k.sum():.2f}x, bruta {np.abs(w_k).sum():.2f}x | "
          f"Kelly del Máx. Fitness original: {f_p:.2f}x")

    # §WF Walk-forward
    print("§WF Walk-forward (re-estimación mensual, ventana móvil, costos con IVA):")
    res = correr(ESTRATEGIAS, panel, cfg, "walk_forward")
    tabla = V.tabla_metricas(res, panel, cfg)
    boot = {n: V.bootstrap_vs(res[n].rends, res["1/N (Equiponderado)"].rends, panel, cfg)
            for n in res if n != "1/N (Equiponderado)"}
    tabla_boot = pd.DataFrame(boot).T
    print("§IS/OOS División estática 75/25:")
    res_est = correr(ESTRATEGIAS, panel, cfg, "estatico")
    tabla_est = V.tabla_metricas(res_est, panel, cfg)

    # §V Validación adicional
    print("§V  Prueba de no anticipación del modelo mejorado:", end=" ")
    na = V.verificar_no_anticipacion(mejorado, panel, cfg)
    print("OK" if na["sin look-ahead"] else f"FALLA (dif {na['diferencia máxima']:.2e})")
    todas = dict(res)
    tabla_abl = tabla_sens = None
    if args.completo:
        print("§V  Ablación (un componente apagado a la vez):")
        abl = V.ablacion(mejorado, panel, cfg)
        tabla_abl = V.tabla_metricas({**abl, "1/N (Equiponderado)": res["1/N (Equiponderado)"]}, panel, cfg)
        print("§V  Sensibilidad (un parámetro a la vez):")
        sen = V.alinear_periodo(V.sensibilidad(mejorado, panel, cfg))
        tabla_sens = V.tabla_metricas(sen, panel, cfg)
        todas.update({f"abl · {k}": v for k, v in abl.items()})
        todas.update({f"sens · {k}": v for k, v in sen.items()})
    todas = V.alinear_periodo(todas)
    dsr = V.dsr_de_pruebas(todas, PRINCIPAL, panel, cfg)
    print(f"§V  Deflated Sharpe del modelo mejorado con {dsr['N pruebas']} pruebas: {dsr['DSR']:.3f}")

    # §14 Exportación
    esc, larga = REP._aplanar_decisiones(res[PRINCIPAL])
    hojas = {
        "Config": pd.Series({k: str(v) for k, v in cfg.como_dict().items()}, name="Valor").to_frame(),
        "Diagnostico datos": panel.diagnostico,
        "Avisos": pd.DataFrame({"Aviso": panel.avisos}),
        "Original metricas activo": met,
        "Original pesos IS": pesos_orig,
        "Original comparativo IS": comparativo,
        "Conciliacion PDF": concil.set_index("Concepto"),
        "Kelly diagnostico IS": tab_k,
        "WF metricas OOS": tabla,
        "WF bootstrap vs 1N": tabla_boot.astype(str),
        "IS-OOS 75-25 metricas": tabla_est,
        "Mejorado decisiones": esc.set_index("Fecha") if len(esc) else esc,
        "Mejorado detalle activo": larga.pivot_table(index=["Fecha", "Activo"], columns="Campo", values="Valor") if len(larga) else larga,
        "No anticipacion": pd.Series(na).astype(str).to_frame("Valor"),
        "Deflated Sharpe": pd.Series(dsr).to_frame("Valor"),
    }
    for n, r in res.items():
        hojas[f"Pesos WF {n[:20]}"] = r.pesos_objetivo
    hojas["NAV WF"] = pd.DataFrame({n: r.nav for n, r in res.items()})
    if tabla_abl is not None:
        hojas["Ablacion"] = tabla_abl
        hojas["Sensibilidad"] = tabla_sens
    ruta_xlsx = os.path.join(args.salida, "Resultados_Optimizador_Fitness_Kelly.xlsx")
    REP.exportar_excel(ruta_xlsx, hojas)
    rutas = REP.graficas(res, os.path.join(args.salida, "graficas"), PRINCIPAL)
    print(f"§14 Excel: {ruta_xlsx} | {len(rutas)} gráficas | {time.time() - t0:.0f} s")

    # Resumen ejecutivo
    cols = ["CAGR", "Volatilidad", "Sharpe (externo)", "Sortino", "Max Drawdown", "Calmar",
            "CVaR 95% 1d", "Exposición media", "Rotación anual", "IR vs 1/N"]
    print("\n" + "=" * 100)
    print(" FUERA DE MUESTRA (walk-forward, neto de costos)")
    print("=" * 100)
    with pd.option_context("display.float_format", "{:,.3f}".format, "display.width", 200):
        print(tabla[[c for c in cols if c in tabla.columns]])
    print("\n Regla de oro: el modelo solo se justifica si supera a 1/N fuera de muestra, neto de costos,")
    print(" con P(ΔSharpe>0) alta en el bootstrap y un Deflated Sharpe razonable.")


if __name__ == "__main__":
    main()
