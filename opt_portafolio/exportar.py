"""
§X. Exportación del modelo a un artefacto que pueda consumir una aplicación web.

El problema que resuelve este módulo
------------------------------------
La optimización necesita `scipy`, `scikit-learn` y ~1 minuto de CPU. Un
Cloudflare Worker no tiene nada de eso: corre JavaScript en el borde, con
milisegundos de presupuesto. Pretender ejecutar el modelo ahí dentro no es
viable, y ejecutarlo en un servidor con Python para cada visitante de una demo
es caro y lento.

La separación correcta es:

    aquí (Python, una vez)          →   artefacto JSON   →   allá (Worker, por visita)
    indicadores, ML, Kelly,             pesos por perfil     aritmética de portafolio:
    SLSQP, walk-forward                 Σ, μ, rendimientos   σ=√(wᵢΣw), proyecciones,
                                        históricos, métricas simulación, interpolación

Todo lo que es *decisión del modelo* se precalcula con todo el rigor del
notebook. Todo lo que es *aritmética sobre esa decisión* se hace en el borde,
donde es exacta y gratis. El artefacto incluye la matriz de covarianza y los
rendimientos históricos, así que el Worker puede evaluar CUALQUIER vector de
pesos que el usuario arme, no sólo los precalculados: la interfaz queda
interactiva de verdad sin volver a llamar a Python.

Lo que el artefacto NO contiene: el modelo de scikit-learn serializado. Un
`.joblib` no se puede evaluar en JavaScript, y las predicciones que importan
(las del último rebalanceo) ya vienen calculadas. El modelo entrenado se guarda
por separado, para auditoría y para la API de Python.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from . import estimadores as E
from . import indicadores as I
from . import kelly as K
from . import metricas as M
from .config import Config, info
from .datos import Panel
from .estrategias import Contexto
from .fitness import ParamsFitness, componentes_fitness_v1, componentes_fitness_v2

VERSION_ARTEFACTO = "1.0.0"

# ─────────────────────────────────────────────────────────────────────────────
#  Perfiles de riesgo
# ─────────────────────────────────────────────────────────────────────────────
#  Cada perfil es un MANDATO distinto, no un modelo distinto: cambian la
#  volatilidad objetivo y la fracción de Kelly (el apetito de riesgo), y se deja
#  que el mismo proceso de optimización resuelva la composición. Así la escalera
#  de perfiles es coherente: todos optimizan lo mismo sujeto a límites distintos.

PERFILES = [
    dict(id="conservador", nombre="Conservador", vol_objetivo=0.10, kelly=0.25,
         cvar_max=0.020, w_max=0.20,
         descripcion="Prioriza no perder. Mantiene una parte importante en CETES y "
                     "limita cada posición al 20%.",
         perfil_inversionista="Horizonte corto o tolerancia baja a ver el capital en rojo."),
    dict(id="moderado", nombre="Moderado", vol_objetivo=0.15, kelly=0.40,
         cvar_max=0.028, w_max=0.22,
         descripcion="Busca crecer por encima de la tasa libre de riesgo aceptando "
                     "caídas moderadas en el camino.",
         perfil_inversionista="Horizonte de 3 a 5 años y tolerancia a caídas de un dígito alto."),
    dict(id="balanceado", nombre="Balanceado", vol_objetivo=0.20, kelly=0.50,
         cvar_max=0.035, w_max=0.25,
         descripcion="La configuración base del modelo: medio Kelly y 20% de "
                     "volatilidad objetivo, el punto donde el crecimiento esperado "
                     "ya es alto y el riesgo de ruina sigue siendo bajo.",
         perfil_inversionista="Horizonte de 5 años o más, acepta caídas de 15–20%."),
    dict(id="crecimiento", nombre="Crecimiento", vol_objetivo=0.28, kelly=0.65,
         cvar_max=0.045, w_max=0.28,
         descripcion="Invierte casi todo el capital y concentra más en los activos "
                     "con mejor relación entre ventaja estimada y riesgo.",
         perfil_inversionista="Horizonte largo, entiende que puede ver caídas de 25–30%."),
    dict(id="agresivo", nombre="Agresivo", vol_objetivo=0.38, kelly=0.85,
         cvar_max=0.060, w_max=0.35,
         descripcion="Se acerca al Kelly completo. Maximiza el crecimiento esperado "
                     "a largo plazo a costa de una trayectoria mucho más violenta.",
         perfil_inversionista="Sólo con horizonte muy largo y capital que no se va a "
                              "necesitar. Con Kelly cerca de 1 la probabilidad de ver "
                              "el capital a la mitad en algún momento es alta."),
]


def _config_perfil(cfg: Config, perfil: dict) -> Config:
    """Traduce un perfil a una configuración del modelo."""
    return cfg.con(VOL_OBJETIVO=perfil["vol_objetivo"],
                   KELLY_FRACCION=perfil["kelly"],
                   KELLY_FRACCION_REDUCIDA=perfil["kelly"] / 2,
                   CVAR_MAX=perfil["cvar_max"],
                   W_MAX=perfil["w_max"])


# ─────────────────────────────────────────────────────────────────────────────
#  Utilidades de serialización
# ─────────────────────────────────────────────────────────────────────────────

def _n(x, dec: int = 6):
    """Número seguro para JSON: NaN e infinitos se vuelven None, no 'NaN' (que no es JSON válido)."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else round(v, dec)


def _lista(a, dec: int = 6):
    return [_n(v, dec) for v in np.asarray(a, dtype=float).ravel()]


def _matriz(A, dec: int = 8):
    return [_lista(fila, dec) for fila in np.asarray(A, dtype=float)]


def _fechas(idx) -> list:
    return [pd.Timestamp(f).strftime("%Y-%m-%d") for f in idx]


# ─────────────────────────────────────────────────────────────────────────────
#  Bloques del artefacto
# ─────────────────────────────────────────────────────────────────────────────

def bloque_activos(panel: Panel, cfg: Config, ind: Dict[str, pd.DataFrame],
                   mu_exceso: np.ndarray, S: np.ndarray) -> list:
    """Ficha completa de cada activo: identidad, desempeño histórico y riesgo."""
    R, fa = panel.rends, panel.fa
    rf = cfg.TASA_LIBRE
    comp = componentes_fitness_v1(R.values, rf, fa)
    vol = M.volatilidad(R.values, fa, cfg.DDOF)
    var_, cvar_ = M.var_cvar(R.values, cfg.NIVEL_VAR)
    ultimos = I.ultimos_valores(ind)
    f_kelly = K.kelly_continuo(mu_exceso, np.diag(S))

    salida = []
    for i, t in enumerate(panel.activos):
        salida.append({
            "ticker": t,
            "nombre": info(t, "nombre"),
            "pais": info(t, "pais"),
            "sector": info(t, "sector"),
            "industria": info(t, "industria"),
            "moneda": info(t, "moneda"),
            "precio": _n(panel.precios[t].iloc[-1], 4),
            "cagr": _n(comp["CAGR"][i]),
            "vol": _n(vol[i]),
            "sharpe": _n((comp["CAGR"][i] - rf) / vol[i]),
            "sortino": _n(comp["Sortino"][i]),
            "calmar": _n(comp["Calmar"][i]),
            "omega": _n(comp["Omega"][i]),
            "fitness": _n(comp["Fitness"][i]),
            "max_dd": _n(comp["Max Drawdown"][i]),
            "var95": _n(var_[i]),
            "cvar95": _n(cvar_[i]),
            "mu_exceso": _n(mu_exceso[i]),
            "kelly_f": _n(f_kelly[i], 4),
            "indicadores": {k: _n(ultimos.loc[t, k], 5) for k in ultimos.columns},
        })
    return salida


def bloque_perfiles(panel: Panel, cfg: Config, estrategia_factory, fecha=None,
                    verbose: bool = True) -> list:
    """
    Resuelve el portafolio de cada perfil de riesgo en la última fecha disponible.

    `estrategia_factory(cfg_perfil)` debe devolver una función `ctx -> (w, info)`.
    Se usa la misma maquinaria que el backtest, con la ventana de entrenamiento
    terminando en `fecha`, así que los pesos exportados son exactamente los que el
    modelo recomendaría hoy.
    """
    R, P, fa = panel.rends, panel.precios, panel.fa
    fecha = pd.Timestamp(fecha) if fecha is not None else R.index[-1]
    V = cfg.VENTANA_ENTRENAMIENTO
    pos = R.index.get_indexer([fecha], method="pad")[0]
    ventana = R.iloc[max(0, pos - V + 1): pos + 1]

    salida = []
    for perfil in PERFILES:
        cfg_p = _config_perfil(cfg, perfil)
        ctx = Contexto(fecha=R.index[pos], R=ventana, P=P.loc[:R.index[pos]],
                       rf=cfg_p.TASA_LIBRE, fa=fa, w_prev=np.zeros(R.shape[1]),
                       cfg=cfg_p, dd_actual=0.0, estado={})
        w, inf = estrategia_factory(cfg_p)(ctx)
        w = np.clip(np.nan_to_num(np.asarray(w, dtype=float)), 0, None)
        S_p, _ = E.covarianza(ventana, fa, cfg_p.FRECUENCIA_COV, cfg_p.OBJETIVO_SHRINK)

        # Métricas de la mezcla sobre la historia completa, con pesos constantes y
        # el remanente en CETES: es la lectura honesta de "cómo se habría comportado".
        rf_d = (1 + cfg_p.TASA_LIBRE) ** (1 / fa) - 1
        rp = R.values @ w + (1 - w.sum()) * rf_d
        f1 = componentes_fitness_v1(rp, cfg_p.TASA_LIBRE, fa)
        var_, cvar_ = M.var_cvar(rp, cfg_p.NIVEL_VAR)

        salida.append({
            **{k: perfil[k] for k in ("id", "nombre", "descripcion", "perfil_inversionista")},
            "vol_objetivo": _n(perfil["vol_objetivo"], 4),
            "kelly_fraccion": _n(perfil["kelly"], 4),
            "cvar_max": _n(perfil["cvar_max"], 4),
            "w_max": _n(perfil["w_max"], 4),
            "pesos": _lista(w),
            "exposicion": _n(w.sum()),
            "efectivo": _n(1 - w.sum()),
            "restriccion_activa": str(inf.get("limite", "—")),
            "metricas": {
                "rend_esperado": _n(float(w @ np.asarray(inf.get("mu_exceso", np.zeros(len(w))))) + cfg_p.TASA_LIBRE),
                "vol_ex_ante": _n(float(np.sqrt(max(w @ S_p @ w, 0.0)))),
                "cagr_historico": _n(f1["CAGR"][0]),
                "vol_historica": _n(M.volatilidad(rp, fa, cfg_p.DDOF)[0]),
                "sortino": _n(f1["Sortino"][0]),
                "calmar": _n(f1["Calmar"][0]),
                "omega": _n(f1["Omega"][0]),
                "fitness": _n(f1["Fitness"][0]),
                "max_dd": _n(f1["Max Drawdown"][0]),
                "var95": _n(var_[0]),
                "cvar95": _n(cvar_[0]),
                "hhi": _n(M.hhi(w), 4),
                "n_efectivo": _n(M.n_efectivo(w), 3),
                "dr": _n(M.ratio_diversificacion(w, S_p), 3) if w.sum() > 0 else None,
            },
        })
        if verbose:
            print(f"    {perfil['nombre']:<14} exposición {w.sum():.1%}  "
                  f"vol ex-ante {np.sqrt(max(w @ S_p @ w, 0)):.1%}  "
                  f"restricción: {inf.get('limite', '—')}", flush=True)
    return salida


def bloque_frontera(panel: Panel, cfg: Config, S: np.ndarray, mu: np.ndarray,
                    n: int = 40) -> list:
    """
    Frontera eficiente media-varianza con las cotas del mandato.

    Va al artefacto para que la interfaz pueda dibujar la curva y situar sobre
    ella el portafolio del usuario. Es media-varianza clásica: el portafolio del
    modelo no tiene por qué caer encima, porque optimiza Fitness, no varianza.
    """
    from . import optimizador as O
    N = len(mu)
    lo = np.zeros(N)
    hi = np.full(N, cfg.W_MAX)
    if hi.sum() < 1.0:
        hi = np.full(N, max(cfg.W_MAX, 1.0 / N + 1e-9))

    w_mv = O.min_varianza(S, lo, hi, 1.0, 12, np.random.default_rng(cfg.SEMILLA))
    w_mr = O.max_rendimiento(mu, lo, hi, 1.0)
    objetivos = np.linspace(float(w_mv @ mu), float(w_mr @ mu), n)

    from scipy.optimize import minimize
    salida, w0 = [], w_mv.copy()
    for obj in objetivos:
        r = minimize(lambda w: w @ S @ w, w0, jac=lambda w: 2 * S @ w, method="SLSQP",
                     bounds=list(zip(lo, hi)),
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0},
                                  {"type": "eq", "fun": lambda w, o=obj: w @ mu - o}],
                     options={"maxiter": 400, "ftol": 1e-12})
        if r.success:
            w = np.clip(r.x, lo, hi)
            w = w / w.sum()
            salida.append({"ret": _n(float(w @ mu)), "vol": _n(float(np.sqrt(max(w @ S @ w, 0)))),
                           "pesos": _lista(w, 5)})
            w0 = r.x
    return salida


def bloque_backtest(resultados: Dict[str, object], tabla: pd.DataFrame,
                    capital: float) -> dict:
    """Curvas de valor y métricas fuera de muestra de cada estrategia, normalizadas a base 100."""
    if not resultados:
        return {}
    primero = next(iter(resultados.values()))
    idx = primero.nav.index
    series = {}
    for nombre, r in resultados.items():
        nav = r.nav.reindex(idx).ffill()
        series[nombre] = _lista(nav / capital * 100, 4)
    metricas = {}
    for nombre in resultados:
        if nombre in tabla.index:
            metricas[nombre] = {k: _n(v) for k, v in tabla.loc[nombre].items()
                                if isinstance(v, (int, float, np.floating))}
    return {"fechas": _fechas(idx), "series": series, "metricas": metricas,
            "base": 100.0, "nota": "Walk-forward, neto de costos de operación."}


def bloque_ml(senales, panel_ml: pd.DataFrame, cfg_ml) -> dict:
    """Diagnóstico del modelo: IC, importancia de variables, régimen y terciles."""
    from . import ml as MLmod
    modelo = senales.modelo
    resumen = modelo.resumen_ic(panel_ml) if modelo else {}
    ic_serie = modelo.ic_por_fecha(panel_ml) if modelo else pd.Series(dtype=float)

    imps = [h.importancias for h in (modelo.historial if modelo else []) if h.importancias is not None]
    importancias = []
    if imps:
        media = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
        total = media.sum()
        importancias = [{"variable": k,
                         "familia": I.CATALOGO.get(k, ("—", "—"))[0],
                         "descripcion": I.CATALOGO.get(k, ("—", k))[1],
                         "peso": _n(v / total if total else 0, 5)}
                        for k, v in media.items()]

    terciles = MLmod.resumen_terciles(MLmod.analisis_terciles(senales)) if modelo else {}
    return {
        "modelo": cfg_ml.MODELO,
        "horizonte_dias": cfg_ml.HORIZONTE,
        "n_variables": len(modelo.variables) if modelo else 0,
        "variables": list(modelo.variables) if modelo else [],
        "ic": {k: _n(v) if isinstance(v, (int, float, np.floating)) else v
               for k, v in resumen.items()},
        "ic_serie": [{"fecha": f.strftime("%Y-%m-%d"), "ic": _n(v, 4)}
                     for f, v in ic_serie.items()],
        "ic_usado": [{"fecha": pd.Timestamp(f).strftime("%Y-%m-%d"), "ic": _n(v, 4)}
                     for f, v in sorted(senales.ic.items())],
        "importancias": importancias,
        "terciles": {k: _n(v) if isinstance(v, (int, float, np.floating)) else v
                     for k, v in terciles.items()},
        "regimen": ({k: _n(v) if isinstance(v, (int, float, np.floating)) else v
                     for k, v in senales.regimen.resumen(senales.panel_regimen).items()}
                    if senales.regimen else {}),
        "prob_caida": [{"fecha": pd.Timestamp(f).strftime("%Y-%m-%d"), "p": _n(v, 4),
                        "multiplicador": _n(senales.mult_regimen.get(f), 4)}
                       for f, v in sorted(senales.prob_caida.items()) if np.isfinite(v or np.nan)],
        "senal_actual": ([{"ticker": t, "z": _n(v, 4)}
                          for t, v in sorted(senales.z[max(senales.z)].items(),
                                             key=lambda kv: -kv[1])]
                         if senales.z else []),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Artefacto completo
# ─────────────────────────────────────────────────────────────────────────────

def construir_artefacto(panel: Panel, cfg: Config, cfg_ml, ind: Dict[str, pd.DataFrame],
                        senales, estrategia_factory, resultados: Dict[str, object],
                        tabla: pd.DataFrame, extras: Optional[dict] = None,
                        verbose: bool = True) -> dict:
    """Arma el diccionario completo que se serializa a `modelo_portafolio.json`."""
    R, fa = panel.rends, panel.fa
    V = cfg.VENTANA_ENTRENAMIENTO
    ventana = R.iloc[-V:]
    S, delta = E.covarianza(ventana, fa, cfg.FRECUENCIA_COV, cfg.OBJETIVO_SHRINK)
    anios = len(ventana) / fa
    mu_d = E.mu_exceso(ventana, panel.precios, S, fa, cfg, anios)
    mu_ex = mu_d["mu_exceso"]

    # La μ que ve la interfaz incluye la inclinación del ML de la última fecha:
    # es la recomendación vigente, no un promedio histórico.
    if senales is not None and senales.z:
        ultima = max(senales.z)
        z_ml = senales.senal(ultima, panel.activos)
        ic = senales.ic_en(ultima)
        mu_ex = mu_d["prior"] + E.inclinacion_grinold(
            pd.Series(z_ml, index=panel.activos), np.sqrt(np.diag(S)), ic)

    if verbose:
        print("  · perfiles de riesgo:", flush=True)
    perfiles = bloque_perfiles(panel, cfg, estrategia_factory, verbose=verbose)

    corr = pd.DataFrame(S, index=panel.activos, columns=panel.activos)
    sd = np.sqrt(np.diag(S))
    corr = (S / np.outer(sd, sd))

    art = {
        "meta": {
            "version_artefacto": VERSION_ARTEFACTO,
            "generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "moneda": cfg.MONEDA,
            "capital_base": cfg.CAPITAL,
            "tasa_libre": _n(cfg.TASA_LIBRE, 6),
            "tasa_libre_fuente": "CETES 28 días",
            "fecha_inicio": panel.precios.index[0].strftime("%Y-%m-%d"),
            "fecha_fin": panel.precios.index[-1].strftime("%Y-%m-%d"),
            "n_observaciones": int(len(R)),
            "factor_anual": _n(fa, 3),
            "anios": _n(panel.anios, 3),
            "n_activos": len(panel.activos),
            "excluidos": list(panel.excluidos),
            "avisos": list(panel.avisos),
            "delta_shrinkage": _n(delta, 4),
            "ventana_entrenamiento": V,
            "w_min": _n(cfg.W_MIN, 4),
            "nivel_var": _n(cfg.NIVEL_VAR, 3),
            "costo_operacion": _n(cfg.costo_unitario(panel.activos[0]), 6),
            "limitaciones": [
                "Los precios están en moneda local (EUR, JPY, KRW, SEK, TWD): no "
                "incluyen el efecto del tipo de cambio para un inversionista en MXN.",
                "Son precios simples, sin dividendos: los activos con dividendo alto "
                "quedan subestimados.",
                "El rendimiento esperado parte de un prior de Sharpe constante, no de "
                "medias históricas; el componente predictivo del ML no es "
                "estadísticamente significativo con la muestra disponible.",
                "Resultados pasados no garantizan resultados futuros. Este es un "
                "ejercicio académico, no una recomendación de inversión.",
            ],
        },
        "activos": bloque_activos(panel, cfg, ind, mu_ex, S),
        "tickers": list(panel.activos),
        "sigma": _matriz(S),
        "correlacion": _matriz(corr, 4),
        "mu_exceso": _lista(mu_ex),
        "vol_activos": _lista(sd),
        "rendimientos": {
            "fechas": _fechas(R.index),
            "matriz": _matriz(R.values, 6),
            "nota": "Rendimientos simples diarios, orden cronológico, columnas = tickers.",
        },
        "perfiles": perfiles,
        "frontera": bloque_frontera(panel, cfg, S, mu_ex),
        "backtest": bloque_backtest(resultados, tabla, cfg.CAPITAL),
        "ml": bloque_ml(senales, senales.panel, cfg_ml) if senales is not None else {},
        "indicadores": {
            "catalogo": [{"clave": k, "familia": v[0], "descripcion": v[1]}
                         for k, v in I.CATALOGO.items()],
            "n": len(I.CATALOGO),
        },
        "grupos": [{"nombre": n, "tickers": [t for t in ts if t in panel.activos],
                    "tope": _n(tope, 4)}
                   for n, (ts, tope) in cfg.GRUPOS.items()],
    }
    if extras:
        art["extras"] = extras
    return art


def guardar_artefacto(art: dict, ruta: str, compacto: bool = True) -> dict:
    """Escribe el JSON y devuelve un pequeño resumen de tamaño."""
    texto = json.dumps(art, ensure_ascii=False, separators=(",", ":") if compacto else None,
                       indent=None if compacto else 2, allow_nan=False)
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(texto)
    return {"ruta": ruta, "kb": round(len(texto.encode("utf-8")) / 1024, 1),
            "claves": list(art.keys())}


def guardar_modelo_ml(senales, ruta: str) -> dict:
    """
    Serializa el último modelo entrenado y el historial de IC con joblib.

    Sirve para la API de Python (que sí puede volver a predecir) y para auditoría.
    No se usa en el Worker: un modelo de scikit-learn no corre en JavaScript.
    """
    import joblib
    modelo = senales.modelo
    paquete = {
        "version": VERSION_ARTEFACTO,
        "guardado_utc": datetime.now(timezone.utc).isoformat(),
        "config_ml": modelo.cfg,
        "variables": modelo.variables,
        "estimador": modelo._ultimo_ajuste,
        "ic_por_fecha": modelo.ic_por_fecha(senales.panel),
        "ic_point_in_time": pd.Series(senales.ic),
        "historial": [{"fecha": h.fecha, "n_muestras": h.n_muestras, "modelo": h.modelo,
                       "alpha_ridge": h.alpha_ridge} for h in modelo.historial],
    }
    joblib.dump(paquete, ruta, compress=3)
    import os
    return {"ruta": ruta, "kb": round(os.path.getsize(ruta) / 1024, 1)}
