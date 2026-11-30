"""
§ML-E. La estrategia nueva: Fitness v2 + Kelly + señal de aprendizaje automático.

Qué cambia respecto a `estrategias.mejorado`
--------------------------------------------
Sólo dos cosas, y las dos entran por los ganchos documentados de `mejorado`:

1. El rendimiento esperado. En vez de inclinar el prior con el z-score del
   momentum 12-1, se inclina con la señal del modelo transversal, y el tamaño de
   la inclinación lo fija el IC *realizado* del propio modelo, medido fuera de
   muestra y conocido en esa fecha:

       μ̂_i − rf = σ_i · (SR_prior + IC_t · z_ML,i)

   `IC_t` no es un supuesto: es la correlación de Spearman promedio que el modelo
   ha logrado hasta esa fecha, encogida hacia cero por tamaño de muestra y
   acotada a IC_MAX. Si el modelo no demuestra habilidad, IC_t → 0, la
   inclinación desaparece y la estrategia converge al prior neutral. Esa
   degradación elegante es el punto central del diseño: un modelo malo no puede
   hacer daño grande.

2. La exposición. Se multiplica por el factor de régimen del clasificador, que
   vale 1 cuando la probabilidad de caída está en su nivel normal y baja hasta
   REGIMEN_PISO_EXPO cuando es claramente peor. El régimen nunca toca la
   composición; sólo cuánto se invierte.

Lo que NO cambia: las restricciones de mandato (pisos, techos, grupos, CVaR, vol
objetivo), los techos de Kelly por activo, la penalización de rotación, el motor
de backtest y los costos. La comparación contra las demás estrategias es por
tanto limpia: la única diferencia es de dónde sale la inclinación de μ.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from . import estimadores as E
from .estrategias import Contexto, mejorado
from .ml import SenalesML


def _ajuste_mu(senales: SenalesML, usar_momentum: bool = False,
               ic_fijo: Optional[float] = None) -> Callable:
    """
    Gancho que sustituye la inclinación de momentum por la del modelo ML.

    `usar_momentum=True` deja ambas señales: la del modelo y la del momentum,
    cada una con su propio IC (el del momentum es el supuesto del config). Sirve
    para la ablación "¿aporta el ML algo más allá del momentum?".
    `ic_fijo` fuerza un IC concreto en vez del realizado (sólo para sensibilidad).
    """
    def gancho(ctx: Contexto, ins: dict) -> dict:
        vol = np.sqrt(np.diag(ins["S"]))
        z_ml = senales.senal(ctx.fecha, ctx.activos)
        ic = senales.ic_en(ctx.fecha) if ic_fijo is None else float(ic_fijo)

        alpha_ml = E.inclinacion_grinold(pd.Series(z_ml, index=ctx.activos), vol, ic)
        alpha_mom = ins["alpha"] if usar_momentum else np.zeros_like(alpha_ml)

        salida = dict(ins)
        salida["alpha_ml"] = alpha_ml
        salida["alpha_momentum"] = alpha_mom
        salida["z_ml"] = z_ml
        salida["ic_ml"] = ic
        salida["alpha"] = alpha_ml + alpha_mom
        salida["mu_exceso"] = ins["prior"] + salida["alpha"]
        return salida
    return gancho


def _ajuste_expo(senales: SenalesML) -> Callable:
    """Gancho de exposición: el multiplicador de régimen de la fecha."""
    def gancho(ctx: Contexto) -> float:
        return senales.multiplicador_en(ctx.fecha)
    return gancho


def crear_estrategia_ml(senales: SenalesML, usar_regimen: bool = True,
                        usar_momentum: bool = False, ic_fijo: Optional[float] = None,
                        etiqueta: str = "ML") -> Callable:
    """
    Construye la función de estrategia que consume el backtest.

    Se devuelve una clausura (y no una estrategia con estado global) para que las
    señales precalculadas viajen con la estrategia y el backtest siga llamando
    `estrategia(ctx)` sin saber nada del modelo.
    """
    ajustes: Dict[str, object] = {"mu": _ajuste_mu(senales, usar_momentum, ic_fijo),
                                  "etiqueta": etiqueta}
    if usar_regimen:
        ajustes["mult_expo"] = _ajuste_expo(senales)

    def estrategia(ctx: Contexto):
        w, info = mejorado(ctx, ajustes)
        info["senal_ml"] = senales.senal(ctx.fecha, ctx.activos)
        info["ic_ml"] = senales.ic_en(ctx.fecha)
        if usar_regimen:
            info["prob_caida_ml"] = float(senales.prob_caida.get(ctx.fecha, np.nan))
            info["mult_regimen"] = senales.multiplicador_en(ctx.fecha)
        return w, info

    estrategia.__name__ = f"ml_{etiqueta}"
    return estrategia


def catalogo_ml(senales: SenalesML) -> Dict[str, Callable]:
    """
    Las variantes de la estrategia ML que se comparan en el notebook.

    Cada una es una *prueba* en el sentido del Deflated Sharpe: se cuentan todas
    al evaluar la significancia del resultado final, no sólo la ganadora.
    """
    return {
        "ML · Fitness + Kelly + régimen": crear_estrategia_ml(
            senales, usar_regimen=True, usar_momentum=False, etiqueta="completo"),
        "ML · sin régimen": crear_estrategia_ml(
            senales, usar_regimen=False, usar_momentum=False, etiqueta="sin_regimen"),
        "ML + momentum (ambas señales)": crear_estrategia_ml(
            senales, usar_regimen=True, usar_momentum=True, etiqueta="con_momentum"),
    }
