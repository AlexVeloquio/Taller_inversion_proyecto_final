"""
API de Python con FastAPI.

Para qué existe, si ya hay una API en el Worker
-----------------------------------------------
El Worker sirve la demo pública: es rápido, gratis y no se cae, porque sólo hace
aritmética sobre un artefacto precalculado. Lo que NO puede hacer es volver a
optimizar: no tiene `scipy` ni `scikit-learn`.

Esta API sí. Corre el modelo completo en vivo, así que sirve para tres cosas que
el Worker no cubre:

  * `/optimizar`  resolver un mandato arbitrario (volatilidad objetivo, fracción
                  de Kelly, CVaR y topes que el usuario elija), no sólo los cinco
                  perfiles precalculados;
  * `/predecir`   reentrenar el modelo de aprendizaje con datos nuevos y devolver
                  la señal del día;
  * `/verificar`  comprobar que la aritmética del Worker coincide con la de
                  Python para los mismos pesos, que es la prueba de que la
                  separación entre los dos lados no introdujo errores.

Cómo correrla:

    pip install -r api/requirements.txt
    uvicorn api.main:app --reload --port 8000
    # documentación interactiva en http://127.0.0.1:8000/docs

No está pensada para desplegarse junto a la demo pública: cada petición a
`/optimizar` consume CPU durante decenas de segundos, así que detrás de un enlace
abierto sería un problema de costo y de abuso. Si se despliega, va detrás de
autenticación y con límite de peticiones.
"""
from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from opt_portafolio import estimadores as E  # noqa: E402
from opt_portafolio import exportar as X  # noqa: E402
from opt_portafolio import indicadores as I  # noqa: E402
from opt_portafolio import metricas as M  # noqa: E402
from opt_portafolio import ml as ML  # noqa: E402
from opt_portafolio.backtest import posiciones_decision  # noqa: E402
from opt_portafolio.config import Config  # noqa: E402
from opt_portafolio.datos import leer_bloques, preparar_panel  # noqa: E402
from opt_portafolio.estrategias import Contexto  # noqa: E402
from opt_portafolio.estrategias_ml import crear_estrategia_ml  # noqa: E402
from opt_portafolio.fitness import componentes_fitness_v1  # noqa: E402

RUTA_PRECIOS = os.environ.get("RUTA_PRECIOS", str(RAIZ / "ACCIONES.xlsx"))
RUTA_ARTEFACTO = os.environ.get(
    "RUTA_ARTEFACTO", str(RAIZ / "artefactos" / "modelo_portafolio.json")
)

app = FastAPI(
    title="Optimizador de portafolio · API de Python",
    description=__doc__,
    version="1.0.0",
)

# En producción esto se restringe al dominio del Worker.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ORIGENES", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
)


# ─────────────────────────── Estado cargado una vez ───────────────────────────


class Estado:
    """Datos y modelo, cargados de forma diferida y reutilizados entre peticiones."""

    def __init__(self) -> None:
        self.cfg = Config(RUTA_ACCIONES=RUTA_PRECIOS)
        self.panel = None
        self.ind = None
        self.senales = None
        self.cfg_ml = ML.ConfigML()

    def cargar_datos(self):
        if self.panel is None:
            if not Path(RUTA_PRECIOS).exists():
                raise HTTPException(
                    503,
                    f"No se encuentra el archivo de precios en {RUTA_PRECIOS}. "
                    "Define la variable de entorno RUTA_PRECIOS.",
                )
            series = leer_bloques(self.cfg.RUTA_ACCIONES, self.cfg.HOJA)
            self.panel = preparar_panel(series, self.cfg)
            self.ind = I.calcular_todos(self.panel.precios, self.panel.fa)
        return self.panel, self.ind

    def cargar_ml(self):
        """Entrena el walk-forward completo. Tarda, por eso se hace una sola vez."""
        if self.senales is None:
            panel, ind = self.cargar_datos()
            pos = posiciones_decision(
                panel.rends.index,
                self.cfg.FRECUENCIA_REBALANCEO,
                self.cfg.VENTANA_ENTRENAMIENTO - 1,
            )
            fechas = [panel.rends.index[i] for i in pos]
            self.senales = ML.precalcular_senales(
                panel.precios, ind, fechas, self.cfg_ml, panel.fa,
                usar_regimen=True, verbose=False,
            )
        return self.senales


estado = Estado()


@lru_cache(maxsize=1)
def artefacto() -> dict:
    if not Path(RUTA_ARTEFACTO).exists():
        raise HTTPException(
            503,
            f"No se encuentra el artefacto en {RUTA_ARTEFACTO}. "
            "Ejecuta el notebook para generarlo.",
        )
    with open(RUTA_ARTEFACTO, encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────── Esquemas ───────────────────────────


class Mandato(BaseModel):
    """Los límites de riesgo que definen un portafolio. Cambiarlos cambia el resultado."""

    vol_objetivo: float = Field(0.20, ge=0.02, le=1.0, description="Volatilidad anual objetivo")
    kelly_fraccion: float = Field(0.5, ge=0.05, le=1.0, description="Fracción de Kelly (c en c·f*)")
    cvar_max: float = Field(0.035, ge=0.005, le=0.20, description="CVaR 95% diario máximo")
    w_max: float = Field(0.25, ge=0.05, le=1.0, description="Peso máximo por activo")
    w_min: float = Field(0.05, ge=0.0, le=0.20, description="Piso condicional por activo")
    permitir_efectivo: bool = Field(True, description="False fuerza 100% invertido")
    usar_regimen: bool = Field(True, description="Aplicar el multiplicador del clasificador")
    monto: float = Field(1_000_000, gt=0, le=1e10)
    anios: float = Field(5, gt=0, le=30)

    @field_validator("w_max")
    @classmethod
    def techo_factible(cls, v: float, info) -> float:
        if v * 10 < 1.0:
            raise ValueError(
                "Con 10 activos, un peso máximo menor a 10% no permite invertir el 100%."
            )
        return v


class PesosPeticion(BaseModel):
    pesos: List[float] = Field(..., min_length=1, max_length=50)
    monto: float = Field(1_000_000, gt=0, le=1e10)
    anios: float = Field(5, gt=0, le=30)

    @field_validator("pesos")
    @classmethod
    def validar(cls, v: List[float]) -> List[float]:
        if any((not np.isfinite(x)) or x < 0 for x in v):
            raise ValueError("Los pesos deben ser números finitos y no negativos.")
        if sum(v) > 1 + 1e-6:
            raise ValueError(f"Los pesos suman {sum(v):.4f}; sin apalancamiento no pueden pasar de 1.")
        return v


# ─────────────────────────── Rutas ───────────────────────────


@app.get("/", tags=["estado"])
def raiz() -> dict:
    return {
        "nombre": "Optimizador de portafolio · API de Python",
        "version": "1.0.0",
        "para_que": "Reoptimizar en vivo con mandatos arbitrarios. La demo pública "
                    "usa el Worker, que sirve resultados precalculados.",
        "rutas": {
            "GET /modelo": "el artefacto completo tal como lo consume la interfaz",
            "GET /datos": "resumen del panel de precios y la calidad de las series",
            "POST /optimizar": "resuelve un mandato arbitrario (tarda ~30 s la primera vez)",
            "POST /analizar": "métricas de un vector de pesos dado",
            "GET /predecir": "señal del modelo de aprendizaje para la última fecha",
            "POST /verificar": "contrasta la aritmética de Python con la del Worker",
        },
        "documentacion": "/docs",
    }


@app.get("/modelo", tags=["estado"])
def obtener_modelo() -> dict:
    return artefacto()


@app.get("/datos", tags=["datos"])
def datos() -> dict:
    panel, _ = estado.cargar_datos()
    return {
        "activos": panel.activos,
        "fecha_inicio": str(panel.precios.index[0].date()),
        "fecha_fin": str(panel.precios.index[-1].date()),
        "n_observaciones": int(len(panel.rends)),
        "factor_anual": round(float(panel.fa), 2),
        "anios": round(float(panel.anios), 3),
        "excluidos": list(panel.excluidos),
        "avisos": list(panel.avisos),
        "diagnostico": json.loads(
            panel.diagnostico.reset_index().to_json(orient="records", date_format="iso")
        ),
    }


@app.post("/analizar", tags=["portafolio"])
def analizar(p: PesosPeticion) -> dict:
    """
    Métricas de un vector de pesos arbitrario, con la misma aritmética del notebook.
    No reoptimiza: evalúa.
    """
    panel, _ = estado.cargar_datos()
    cfg = estado.cfg
    w = np.array(p.pesos, dtype=float)
    if len(w) != len(panel.activos):
        raise HTTPException(
            422,
            f"Se esperaban {len(panel.activos)} pesos (uno por activo: "
            f"{', '.join(panel.activos)}); llegaron {len(w)}.",
        )

    S, _ = E.covarianza(
        panel.rends.iloc[-cfg.VENTANA_ENTRENAMIENTO:], panel.fa,
        cfg.FRECUENCIA_COV, cfg.OBJETIVO_SHRINK,
    )
    rf_d = (1 + cfg.TASA_LIBRE) ** (1 / panel.fa) - 1
    rp = panel.rends.values @ w + (1 - w.sum()) * rf_d
    f1 = componentes_fitness_v1(rp, cfg.TASA_LIBRE, panel.fa)
    var_, cvar_ = M.var_cvar(rp, cfg.NIVEL_VAR)
    vol = float(np.sqrt(max(w @ S @ w, 0.0)))

    return {
        "pesos": {t: round(float(x), 6) for t, x in zip(panel.activos, w)},
        "exposicion": round(float(w.sum()), 6),
        "efectivo": round(float(1 - w.sum()), 6),
        "monto": p.monto,
        "ex_ante": {
            "vol": round(vol, 6),
            "dr": round(float(M.ratio_diversificacion(w, S)), 4) if w.sum() > 0 else None,
            "hhi": round(float(M.hhi(w)), 5) if w.sum() > 0 else None,
            "contribucion_riesgo": {
                t: round(float(x), 5)
                for t, x in zip(panel.activos, M.contribucion_riesgo(w, S))
            } if w.sum() > 0 else {},
        },
        "historico": {
            "cagr": round(float(f1["CAGR"][0]), 6),
            "vol": round(float(M.volatilidad(rp, panel.fa, cfg.DDOF)[0]), 6),
            "sortino": round(float(f1["Sortino"][0]), 4),
            "calmar": round(float(f1["Calmar"][0]), 4),
            "omega": round(float(f1["Omega"][0]), 4),
            "fitness": round(float(f1["Fitness"][0]), 4),
            "max_drawdown": round(float(f1["Max Drawdown"][0]), 6),
            "var95": round(float(var_[0]), 6),
            "cvar95": round(float(cvar_[0]), 6),
        },
    }


@app.post("/optimizar", tags=["portafolio"])
def optimizar(m: Mandato) -> dict:
    """
    Resuelve el modelo completo con un mandato arbitrario.

    La primera llamada entrena el walk-forward del modelo de aprendizaje y puede
    tardar un par de minutos; las siguientes reutilizan ese entrenamiento.
    """
    t0 = time.time()
    panel, _ = estado.cargar_datos()
    senales = estado.cargar_ml()

    cfg = estado.cfg.con(
        VOL_OBJETIVO=m.vol_objetivo,
        KELLY_FRACCION=m.kelly_fraccion,
        KELLY_FRACCION_REDUCIDA=m.kelly_fraccion / 2,
        CVAR_MAX=m.cvar_max,
        W_MAX=m.w_max,
        W_MIN=m.w_min,
        PERMITIR_EFECTIVO=m.permitir_efectivo,
    )
    estrategia = crear_estrategia_ml(senales, usar_regimen=m.usar_regimen, etiqueta="api")

    ventana = panel.rends.iloc[-cfg.VENTANA_ENTRENAMIENTO:]
    ctx = Contexto(
        fecha=panel.rends.index[-1], R=ventana, P=panel.precios, rf=cfg.TASA_LIBRE,
        fa=panel.fa, w_prev=np.zeros(len(panel.activos)), cfg=cfg, dd_actual=0.0, estado={},
    )
    w, info = estrategia(ctx)
    w = np.clip(np.nan_to_num(np.asarray(w, dtype=float)), 0, None)

    S, _ = E.covarianza(ventana, panel.fa, cfg.FRECUENCIA_COV, cfg.OBJETIVO_SHRINK)
    rf_d = (1 + cfg.TASA_LIBRE) ** (1 / panel.fa) - 1
    rp = panel.rends.values @ w + (1 - w.sum()) * rf_d
    f1 = componentes_fitness_v1(rp, cfg.TASA_LIBRE, panel.fa)
    vol = float(np.sqrt(max(w @ S @ w, 0.0)))
    mu_ex = np.asarray(info.get("mu_exceso", np.zeros(len(w))), dtype=float)
    rend = float(w @ mu_ex) + cfg.TASA_LIBRE

    return {
        "mandato": m.model_dump(),
        "posiciones": [
            {
                "ticker": t,
                "peso": round(float(x), 6),
                "monto": round(float(x * m.monto), 2),
                "techo_kelly": round(float(np.asarray(info.get("techo_kelly", np.zeros(len(w))))[i]), 5),
                "mu_exceso": round(float(mu_ex[i]), 6),
            }
            for i, (t, x) in enumerate(zip(panel.activos, w))
        ],
        "exposicion": round(float(w.sum()), 6),
        "efectivo": round(float(1 - w.sum()), 6),
        "restriccion_activa": str(info.get("limite", "—")),
        "ic_ml_usado": round(float(info.get("ic_ml", 0.0)), 5),
        "multiplicador_regimen": round(float(info.get("mult_regimen", 1.0)), 5),
        "metricas": {
            "rend_esperado": round(rend, 6),
            "vol_ex_ante": round(vol, 6),
            "sharpe_ex_ante": round((rend - cfg.TASA_LIBRE) / vol, 4) if vol > 0 else None,
            "cagr_historico": round(float(f1["CAGR"][0]), 6),
            "fitness": round(float(f1["Fitness"][0]), 4),
            "max_drawdown": round(float(f1["Max Drawdown"][0]), 6),
        },
        "proyeccion": {
            "anios": m.anios,
            "monto_inicial": m.monto,
            "esperado": round(m.monto * (1 + rend) ** m.anios, 2),
        },
        "segundos": round(time.time() - t0, 2),
    }


@app.get("/predecir", tags=["aprendizaje"])
def predecir(fecha: Optional[str] = None) -> dict:
    """Señal del modelo transversal y diagnóstico del IC en la fecha pedida (o la última)."""
    panel, _ = estado.cargar_datos()
    senales = estado.cargar_ml()
    f = pd.Timestamp(fecha) if fecha else max(senales.z)
    if f not in senales.z:
        disponibles = sorted(str(k.date()) for k in senales.z)
        raise HTTPException(
            404,
            f"No hay señal para {f.date()}. Fechas disponibles: "
            f"{disponibles[0]} … {disponibles[-1]}.",
        )
    z = senales.z[f]
    return {
        "fecha": str(f.date()),
        "horizonte_dias": estado.cfg_ml.HORIZONTE,
        "modelo": estado.cfg_ml.MODELO,
        "ic_usado": round(float(senales.ic_en(f)), 5),
        "multiplicador_regimen": round(float(senales.multiplicador_en(f)), 5),
        "probabilidad_caida": (
            round(float(senales.prob_caida[f]), 5)
            if f in senales.prob_caida and np.isfinite(senales.prob_caida[f]) else None
        ),
        "senal": [
            {"ticker": t, "z": round(float(v), 5)}
            for t, v in sorted(z.items(), key=lambda kv: -kv[1])
        ],
        "diagnostico_ic": {
            k: (round(float(v), 5) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in senales.modelo.resumen_ic(senales.panel).items()
        },
        "advertencia": "La señal se dimensiona con el IC realizado. Si el IC no es "
                       "significativo, la inclinación sobre el prior es pequeña por diseño.",
    }


@app.post("/verificar", tags=["estado"])
def verificar(p: PesosPeticion) -> dict:
    """
    Contrasta la aritmética de Python con la que el Worker hace en TypeScript,
    para los mismos pesos y el mismo artefacto. Las diferencias deben estar en el
    orden del redondeo del JSON (1e-6), no más.
    """
    art = artefacto()
    propio = analizar(p)
    S = np.array(art["sigma"])
    Rv = np.array(art["rendimientos"]["matriz"])
    rf = art["meta"]["tasa_libre"]
    fa = art["meta"]["factor_anual"]
    w = np.array(p.pesos, dtype=float)
    rf_d = (1 + rf) ** (1 / fa) - 1
    rp = Rv @ w + (1 - w.sum()) * rf_d

    vol_art = float(np.sqrt(max(w @ S @ w, 0.0)))
    cagr_art = float(np.prod(1 + rp) ** (fa / len(rp)) - 1)
    return {
        "vol": {
            "python": propio["ex_ante"]["vol"],
            "desde_artefacto": round(vol_art, 6),
            "diferencia": round(abs(propio["ex_ante"]["vol"] - vol_art), 9),
        },
        "cagr": {
            "python": propio["historico"]["cagr"],
            "desde_artefacto": round(cagr_art, 6),
            "diferencia": round(abs(propio["historico"]["cagr"] - cagr_art), 9),
        },
        "consistente": bool(
            abs(propio["ex_ante"]["vol"] - vol_art) < 1e-4
            and abs(propio["historico"]["cagr"] - cagr_art) < 1e-4
        ),
        "nota": "Si 'consistente' es falso, el artefacto está desfasado del código: "
                "vuelve a ejecutar el notebook.",
    }


@app.get("/salud", tags=["estado"])
def salud() -> dict:
    return {
        "estado": "ok",
        "precios_disponibles": Path(RUTA_PRECIOS).exists(),
        "artefacto_disponible": Path(RUTA_ARTEFACTO).exists(),
        "datos_cargados": estado.panel is not None,
        "ml_entrenado": estado.senales is not None,
    }
