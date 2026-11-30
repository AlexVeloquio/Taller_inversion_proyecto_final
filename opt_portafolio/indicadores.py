"""
§I. Librería de indicadores técnicos y de riesgo, todos *point-in-time*.

Regla única de este módulo, y la que hace que el backtest sea honesto:

    indicador(t) sólo puede depender de precios con fecha ≤ t.

Por eso aquí NO se usa `.shift(-k)`, ni `.rolling(...).mean()` centrado, ni
nada que mire hacia adelante. Cada función devuelve una serie o un DataFrame
alineado al mismo índice de entrada, donde el valor en la fila t es el que un
operador habría podido calcular al cierre de t.

Límite de los datos disponibles
-------------------------------
`ACCIONES.xlsx` sólo trae **fecha y precio de cierre**: no hay máximo, mínimo
ni volumen. Eso descarta de entrada los indicadores que los necesitan
(ATR verdadero, Parkinson, Garman-Klass, OBV, VWAP, Money Flow, Chaikin).
Donde existe una aproximación razonable sólo con cierres, se usa y se dice
explícitamente en el docstring:

  * ATR  → media móvil de |rendimiento| (true range sin gaps intradía);
  * Estocástico y Williams %R → con máximos y mínimos *de cierres*;
  * ADX  → direccionalidad construida con diferencias de cierre.

Un indicador aproximado no es el mismo indicador. Se usan como *features* de
un modelo que se valida fuera de muestra, no como señales de libro.

Convención de nombres: todas las funciones reciben una `pd.Series` de precios
(o un `pd.DataFrame` de precios por activo) y devuelven el mismo tipo.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
#  Utilidades internas
# ─────────────────────────────────────────────────────────────────────────────

_EPS = 1e-12


def _por_columna(funcion, X, *args, **kwargs):
    """Aplica una función de Series a cada columna si X es DataFrame."""
    if isinstance(X, pd.DataFrame):
        return X.apply(lambda s: funcion(s, *args, **kwargs))
    return funcion(X, *args, **kwargs)


def rendimientos(P, log: bool = False):
    """Rendimientos simples (o logarítmicos) sin rellenar huecos."""
    if log:
        return np.log(P / P.shift(1))
    return P.pct_change(fill_method=None)


# ═════════════════════════════════════════════════════════════════════════════
#  1. TENDENCIA
# ═════════════════════════════════════════════════════════════════════════════

def sma(P, ventana: int):
    """Media móvil simple de los últimos `ventana` cierres (incluye t)."""
    return P.rolling(ventana, min_periods=ventana).mean()


def ema(P, span: int):
    """Media móvil exponencial. `adjust=False` la vuelve recursiva, como en los sistemas de trading."""
    return P.ewm(span=span, adjust=False, min_periods=span).mean()


def razon_sma(P, corta: int = 21, larga: int = 63):
    """SMA(corta)/SMA(larga) − 1. Positivo = tendencia de corto plazo por encima de la de largo."""
    return sma(P, corta) / sma(P, larga) - 1


def cruce_dorado(P, corta: int = 50, larga: int = 200):
    """Distancia relativa entre la SMA de 50 y la de 200 ('golden cross' cuando pasa de negativa a positiva)."""
    return sma(P, corta) / sma(P, larga) - 1


def macd(P, rapida: int = 12, lenta: int = 26, senal: int = 9) -> Dict[str, pd.Series]:
    """
    MACD clásico, normalizado por el precio para que sea comparable entre activos
    que cotizan en escalas muy distintas (KRW ~250,000 vs EUR ~20).
    Devuelve línea, señal e histograma, los tres en unidades de precio relativo.
    """
    linea = (ema(P, rapida) - ema(P, lenta)) / P
    sen = linea.ewm(span=senal, adjust=False, min_periods=senal).mean()
    return {"macd": linea, "macd_senal": sen, "macd_hist": linea - sen}


def pendiente_regresion(P, ventana: int = 63, anualizar: float = 252.0) -> Dict[str, pd.Series]:
    """
    Regresión de log-precio contra el tiempo en una ventana móvil.
    `pendiente` es la tasa de crecimiento anualizada implícita y `r2` dice qué tan
    limpia es la tendencia (1 = recta perfecta, 0 = ruido). Un activo con pendiente
    alta y R² bajo subió, pero de forma errática.
    """
    def _una(s: pd.Series):
        y = np.log(s.to_numpy(dtype=float))
        n = len(y)
        pend = np.full(n, np.nan)
        r2 = np.full(n, np.nan)
        if n < ventana:
            return pd.DataFrame({"pendiente": pend, "r2": r2}, index=s.index)
        x = np.arange(ventana, dtype=float)
        x_c = x - x.mean()
        sxx = (x_c ** 2).sum()
        # Ventanas deslizantes sin bucle de Python sobre cada punto
        vistas = np.lib.stride_tricks.sliding_window_view(y, ventana)
        validas = np.isfinite(vistas).all(axis=1)
        ym = vistas.mean(axis=1, keepdims=True)
        y_c = vistas - ym
        b = (y_c * x_c).sum(axis=1) / sxx
        sse = ((y_c - b[:, None] * x_c) ** 2).sum(axis=1)
        sst = (y_c ** 2).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2_v = np.where(sst > _EPS, 1 - sse / sst, np.nan)
        pend[ventana - 1:] = np.where(validas, b * anualizar, np.nan)
        r2[ventana - 1:] = np.where(validas, r2_v, np.nan)
        return pd.DataFrame({"pendiente": pend, "r2": r2}, index=s.index)

    if isinstance(P, pd.DataFrame):
        res = {c: _una(P[c]) for c in P.columns}
        return {"pendiente": pd.DataFrame({c: v["pendiente"] for c, v in res.items()}),
                "r2": pd.DataFrame({c: v["r2"] for c, v in res.items()})}
    d = _una(P)
    return {"pendiente": d["pendiente"], "r2": d["r2"]}


def aroon(P, ventana: int = 63):
    """
    Oscilador de Aroon con cierres: mide hace cuántos días ocurrió el máximo y el
    mínimo de la ventana. +100 = el máximo es hoy; −100 = el mínimo es hoy.
    """
    def _arg(s, cual):
        f = (lambda a: float(np.argmax(a))) if cual == "max" else (lambda a: float(np.argmin(a)))
        return s.rolling(ventana, min_periods=ventana).apply(f, raw=True)
    pos_max = _por_columna(_arg, P, "max")
    pos_min = _por_columna(_arg, P, "min")
    up = 100 * (pos_max + 1) / ventana
    down = 100 * (pos_min + 1) / ventana
    return up - down


def adx_cierres(P, ventana: int = 14):
    """
    Aproximación del ADX usando sólo cierres: en vez de los movimientos
    direccionales +DM/−DM construidos con máximos y mínimos intradía, se usan las
    subidas y bajadas de cierre a cierre. Mide la FUERZA de la tendencia (no su
    dirección): valores altos = tendencia marcada, en cualquier sentido.
    """
    d = P.diff()
    arriba = d.clip(lower=0)
    abajo = (-d).clip(lower=0)
    tr = d.abs().rolling(ventana, min_periods=ventana).mean()
    di_pos = 100 * arriba.rolling(ventana, min_periods=ventana).mean() / tr.replace(0, np.nan)
    di_neg = 100 * abajo.rolling(ventana, min_periods=ventana).mean() / tr.replace(0, np.nan)
    dx = 100 * (di_pos - di_neg).abs() / (di_pos + di_neg).replace(0, np.nan)
    return dx.rolling(ventana, min_periods=ventana).mean()


# ═════════════════════════════════════════════════════════════════════════════
#  2. MOMENTUM
# ═════════════════════════════════════════════════════════════════════════════

def roc(P, ventana: int = 21):
    """Rate of change: P_t / P_{t−ventana} − 1."""
    return P.pct_change(ventana, fill_method=None)


def momentum_12_1(P, ventana: int = 252, salto: int = 21, ajuste_vol: bool = True,
                  fa: float = 252.0):
    """
    Momentum 12-1 de Jegadeesh y Titman, en versión móvil: rendimiento de los
    últimos 12 meses **saltándose el último mes**. El salto evita la reversión de
    corto plazo, que es un efecto distinto y de signo contrario.
    Si `ajuste_vol`, se divide entre la volatilidad de la ventana para que el
    momentum de un activo tranquilo y el de uno volátil sean comparables.
    """
    mom = P.shift(salto) / P.shift(ventana) - 1
    if ajuste_vol:
        vol = volatilidad_realizada(P, ventana, fa)
        mom = mom / vol.replace(0, np.nan)
    return mom


def rsi(P, ventana: int = 14):
    """
    RSI de Wilder (suavizado exponencial con α = 1/ventana, no media simple).
    Oscila en [0, 100]: por encima de 70 se lee sobrecompra, por debajo de 30
    sobreventa. Como *feature* lo que importa es su valor continuo.
    """
    d = P.diff()
    ganancia = d.clip(lower=0).ewm(alpha=1 / ventana, adjust=False, min_periods=ventana).mean()
    perdida = (-d).clip(lower=0).ewm(alpha=1 / ventana, adjust=False, min_periods=ventana).mean()
    rs = ganancia / perdida.replace(0, np.nan)
    salida = 100 - 100 / (1 + rs)
    return salida.where(perdida > 0, 100.0).where(ganancia > 0, salida)


def estocastico(P, ventana: int = 14, suavizado: int = 3):
    """
    %K estocástico calculado con máximos y mínimos **de cierres** (no hay intradía):
    posición del cierre actual dentro de su rango reciente, en [0, 100].
    """
    bajo = P.rolling(ventana, min_periods=ventana).min()
    alto = P.rolling(ventana, min_periods=ventana).max()
    k = 100 * (P - bajo) / (alto - bajo).replace(0, np.nan)
    return k.rolling(suavizado, min_periods=suavizado).mean()


def williams_r(P, ventana: int = 14):
    """Williams %R con cierres: el estocástico espejeado, en [−100, 0]."""
    return estocastico(P, ventana, 1) - 100


def bollinger(P, ventana: int = 21, k: float = 2.0) -> Dict[str, pd.Series]:
    """
    Bandas de Bollinger. Dos *features* salen de aquí:
      * `pct_b`: dónde está el precio dentro de las bandas (0 = banda baja, 1 = alta);
      * `ancho`: amplitud de las bandas en proporción a la media, un medidor de
        volatilidad que se contrae antes de los movimientos grandes (*squeeze*).
    """
    m = sma(P, ventana)
    sd = P.rolling(ventana, min_periods=ventana).std(ddof=1)
    sup, inf = m + k * sd, m - k * sd
    return {"bb_pct_b": (P - inf) / (sup - inf).replace(0, np.nan),
            "bb_ancho": (sup - inf) / m.replace(0, np.nan),
            "bb_sup": sup, "bb_inf": inf, "bb_media": m}


def z_precio(P, ventana: int = 21):
    """Cuántas desviaciones estándar está el precio por encima de su media móvil."""
    m = sma(P, ventana)
    sd = P.rolling(ventana, min_periods=ventana).std(ddof=1)
    return (P - m) / sd.replace(0, np.nan)


def distancia_maximo(P, ventana: int = 252):
    """P/máx(ventana) − 1 ≤ 0. Qué tan lejos está el precio de su techo del año."""
    return P / P.rolling(ventana, min_periods=ventana).max() - 1


def distancia_minimo(P, ventana: int = 252):
    """P/mín(ventana) − 1 ≥ 0. Qué tanto subió desde el piso del año."""
    return P / P.rolling(ventana, min_periods=ventana).min() - 1


# ═════════════════════════════════════════════════════════════════════════════
#  3. VOLATILIDAD Y RIESGO
# ═════════════════════════════════════════════════════════════════════════════

def volatilidad_realizada(P, ventana: int = 63, fa: float = 252.0, ddof: int = 1):
    """Desviación estándar anualizada de los rendimientos diarios de la ventana."""
    return rendimientos(P).rolling(ventana, min_periods=ventana).std(ddof=ddof) * np.sqrt(fa)


def volatilidad_ewma(P, lam: float = 0.94, fa: float = 252.0):
    """
    Volatilidad EWMA de RiskMetrics: σ²_t = λσ²_{t−1} + (1−λ)r²_{t−1}.
    Reacciona más rápido que la ventana móvil porque la volatilidad llega en rachas.
    """
    r = rendimientos(P)
    var = r.pow(2).ewm(alpha=1 - lam, adjust=False, min_periods=21).mean()
    return np.sqrt(var * fa)


def razon_volatilidad(P, corta: int = 21, larga: int = 252, fa: float = 252.0):
    """
    Vol(corta)/Vol(larga). Por encima de 1 el activo está en un régimen más agitado
    que el suyo habitual: es el mejor indicador de cambio de régimen que se puede
    construir sin datos macro.
    """
    return volatilidad_realizada(P, corta, fa) / volatilidad_realizada(P, larga, fa).replace(0, np.nan)


def atr_cierres(P, ventana: int = 14):
    """
    Aproximación del ATR: media móvil de |rendimiento| diario. Sin máximos ni
    mínimos intradía no hay *true range*, así que esto subestima el rango real;
    sirve como escala de movimiento típico, no como el ATR de Wilder.
    """
    return rendimientos(P).abs().rolling(ventana, min_periods=ventana).mean()


def desviacion_baja(P, ventana: int = 63, fa: float = 252.0, umbral: float = 0.0):
    """Raíz del segundo momento parcial inferior: sólo castiga lo que cae por debajo del umbral."""
    r = rendimientos(P)
    neg = (r - umbral).clip(upper=0) ** 2
    return np.sqrt(neg.rolling(ventana, min_periods=ventana).mean() * fa)


def drawdown_actual(P, ventana: int = 252):
    """Caída vigente respecto al máximo de la ventana. 0 = en máximos; −0.3 = 30% abajo."""
    return P / P.rolling(ventana, min_periods=ventana).max() - 1


def ulcer(P, ventana: int = 63):
    """
    Índice de Ulcer (Martin): raíz del promedio de los drawdowns al cuadrado dentro
    de la ventana. A diferencia del drawdown máximo, castiga también la *duración*
    de las caídas, no sólo su profundidad.
    """
    def _una(s):
        pico = s.rolling(ventana, min_periods=ventana).max()
        dd = (s / pico - 1) ** 2
        return np.sqrt(dd.rolling(ventana, min_periods=ventana).mean())
    return _por_columna(_una, P)


def sesgo(P, ventana: int = 63):
    """Asimetría de los rendimientos. Negativa = las sorpresas tienden a ser a la baja."""
    return rendimientos(P).rolling(ventana, min_periods=ventana).skew()


def curtosis(P, ventana: int = 63):
    """Curtosis en exceso: cuánto más gruesas son las colas que en una normal."""
    return rendimientos(P).rolling(ventana, min_periods=ventana).kurt()


def var_historico(P, ventana: int = 63, nivel: float = 0.95):
    """VaR histórico a un día, como PÉRDIDA positiva."""
    q = 1 - nivel
    return -rendimientos(P).rolling(ventana, min_periods=ventana).quantile(q)


def cvar_historico(P, ventana: int = 63, nivel: float = 0.95):
    """
    CVaR (Expected Shortfall): pérdida media de la cola que excede el VaR.
    Es la medida coherente de riesgo de cola, y la que usa el mandato del fondo.
    """
    q = 1 - nivel

    def _una(s):
        r = rendimientos(s)

        def _es(a):
            corte = np.quantile(a, q)
            cola = a[a <= corte]
            return -cola.mean() if len(cola) else np.nan
        return r.rolling(ventana, min_periods=ventana).apply(_es, raw=True)
    return _por_columna(_una, P)


def razon_colas(P, ventana: int = 252):
    """
    |percentil 95| / |percentil 5|. Por encima de 1 las ganancias extremas superan a
    las pérdidas extremas: una asimetría favorable que la volatilidad no distingue.
    """
    r = rendimientos(P)
    arriba = r.rolling(ventana, min_periods=ventana).quantile(0.95).abs()
    abajo = r.rolling(ventana, min_periods=ventana).quantile(0.05).abs()
    return arriba / abajo.replace(0, np.nan)


def hurst(P, ventana: int = 126):
    """
    Exponente de Hurst por rango reescalado (R/S) sobre log-rendimientos.
    H > 0.5 = serie con persistencia (las tendencias se extienden);
    H < 0.5 = reversión a la media; H ≈ 0.5 = camino aleatorio.
    Se calcula sobre la ventana con agregación en bloques de 2^k.
    """
    def _h(a: np.ndarray) -> float:
        a = a[np.isfinite(a)]
        n = len(a)
        if n < 32:
            return np.nan
        tamanos = [t for t in (8, 16, 32, 64, 128) if t <= n // 2]
        if len(tamanos) < 2:
            return np.nan
        xs, ys = [], []
        for t in tamanos:
            n_bloques = n // t
            rs = []
            for b in range(n_bloques):
                seg = a[b * t:(b + 1) * t]
                desv = np.cumsum(seg - seg.mean())
                rango = desv.max() - desv.min()
                s = seg.std(ddof=1)
                if s > _EPS and rango > 0:
                    rs.append(rango / s)
            if rs:
                xs.append(np.log(t))
                ys.append(np.log(np.mean(rs)))
        if len(xs) < 2:
            return np.nan
        return float(np.polyfit(xs, ys, 1)[0])

    def _una(s):
        return rendimientos(s, log=True).rolling(ventana, min_periods=ventana).apply(_h, raw=True)
    return _por_columna(_una, P)


# ═════════════════════════════════════════════════════════════════════════════
#  4. INDICADORES RELATIVOS (requieren el universo completo)
# ═════════════════════════════════════════════════════════════════════════════

def indice_equiponderado(P: pd.DataFrame) -> pd.Series:
    """
    Índice de referencia interno: portafolio equiponderado rebalanceado a diario.
    No es el mercado (sería MSCI ACWI en MXN), pero es el único referente que se
    puede construir con los datos a mano, y es exactamente el benchmark 1/N contra
    el que el modelo tiene que justificarse.
    """
    r = rendimientos(P).fillna(0.0).mean(axis=1)
    return (1 + r).cumprod()


def beta_movil(P: pd.DataFrame, ventana: int = 126, referencia: pd.Series | None = None) -> pd.DataFrame:
    """β de cada activo contra el índice equiponderado, en ventana móvil."""
    r = rendimientos(P)
    rm = rendimientos(referencia if referencia is not None else indice_equiponderado(P))
    var_m = rm.rolling(ventana, min_periods=ventana).var(ddof=1)
    return r.apply(lambda s: s.rolling(ventana, min_periods=ventana).cov(rm, ddof=1)) \
            .div(var_m.replace(0, np.nan), axis=0)


def correlacion_universo(P: pd.DataFrame, ventana: int = 63, referencia: pd.Series | None = None) -> pd.DataFrame:
    """
    Correlación de cada activo con el índice equiponderado. Baja correlación = más
    valor como diversificador, aunque su rendimiento individual sea mediocre.
    """
    r = rendimientos(P)
    rm = rendimientos(referencia if referencia is not None else indice_equiponderado(P))
    return r.apply(lambda s: s.rolling(ventana, min_periods=ventana).corr(rm))


def vol_idiosincratica(P: pd.DataFrame, ventana: int = 126, fa: float = 252.0,
                       referencia: pd.Series | None = None) -> pd.DataFrame:
    """
    Volatilidad del residual de la regresión contra el índice: el riesgo propio del
    activo, el que la diversificación sí puede eliminar. Se obtiene de la identidad
    σ²_total = β²σ²_mercado + σ²_residual.
    """
    r = rendimientos(P)
    rm = rendimientos(referencia if referencia is not None else indice_equiponderado(P))
    b = beta_movil(P, ventana, referencia)
    vol_m = rm.rolling(ventana, min_periods=ventana).std(ddof=1) * np.sqrt(fa)
    vol_t = r.rolling(ventana, min_periods=ventana).std(ddof=1) * np.sqrt(fa)
    sistem = b.pow(2).mul(vol_m.pow(2), axis=0)
    return np.sqrt((vol_t.pow(2) - sistem).clip(lower=0))


def fuerza_relativa(P: pd.DataFrame, ventana: int = 63, referencia: pd.Series | None = None) -> pd.DataFrame:
    """Rendimiento del activo menos rendimiento del índice en la ventana (alpha simple de momentum relativo)."""
    ref = referencia if referencia is not None else indice_equiponderado(P)
    return roc(P, ventana).sub(ref.pct_change(ventana, fill_method=None), axis=0)


# ═════════════════════════════════════════════════════════════════════════════
#  5. CATÁLOGO: todos los indicadores de un activo en un solo DataFrame
# ═════════════════════════════════════════════════════════════════════════════

#  Nombre legible de cada indicador, para las tablas del notebook y la interfaz.
CATALOGO = {
    "roc_21":        ("Momentum", "Rendimiento 1 mes"),
    "roc_63":        ("Momentum", "Rendimiento 3 meses"),
    "roc_126":       ("Momentum", "Rendimiento 6 meses"),
    "roc_252":       ("Momentum", "Rendimiento 12 meses"),
    "mom_12_1":      ("Momentum", "Momentum 12-1 ajustado por volatilidad"),
    "rsi_14":        ("Momentum", "RSI de Wilder (14)"),
    "estocastico_14": ("Momentum", "Estocástico %K (14, con cierres)"),
    "williams_14":   ("Momentum", "Williams %R (14, con cierres)"),
    "sma_21_63":     ("Tendencia", "SMA 21 / SMA 63 − 1"),
    "sma_50_200":    ("Tendencia", "SMA 50 / SMA 200 − 1 (cruce dorado)"),
    "macd_hist":     ("Tendencia", "Histograma MACD (12,26,9) / precio"),
    "pendiente_63":  ("Tendencia", "Pendiente anualizada de log-precio (63)"),
    "r2_63":         ("Tendencia", "R² de la tendencia (63): limpieza"),
    "aroon_63":      ("Tendencia", "Oscilador de Aroon (63)"),
    "adx_14":        ("Tendencia", "ADX aproximado con cierres (14)"),
    "hurst_126":     ("Tendencia", "Exponente de Hurst (126)"),
    "dist_max_252":  ("Posición", "Distancia al máximo de 52 semanas"),
    "dist_min_252":  ("Posición", "Distancia al mínimo de 52 semanas"),
    "bb_pct_b":      ("Posición", "%b de Bollinger (21, 2σ)"),
    "z_precio_21":   ("Posición", "Z-score del precio vs SMA 21"),
    "vol_21":        ("Volatilidad", "Volatilidad realizada 1 mes"),
    "vol_63":        ("Volatilidad", "Volatilidad realizada 3 meses"),
    "vol_252":       ("Volatilidad", "Volatilidad realizada 12 meses"),
    "vol_ewma":      ("Volatilidad", "Volatilidad EWMA (λ=0.94)"),
    "razon_vol":     ("Volatilidad", "Vol 21 / Vol 252 (régimen)"),
    "bb_ancho":      ("Volatilidad", "Ancho de bandas de Bollinger"),
    "atr_14":        ("Volatilidad", "ATR aproximado (|rend| medio, 14)"),
    "dd_actual":     ("Riesgo", "Drawdown vigente (252)"),
    "ulcer_63":      ("Riesgo", "Índice de Ulcer (63)"),
    "desv_baja_63":  ("Riesgo", "Desviación a la baja (63)"),
    "var_63":        ("Riesgo", "VaR histórico 95% (63)"),
    "cvar_63":       ("Riesgo", "CVaR 95% (63)"),
    "sesgo_63":      ("Riesgo", "Sesgo de rendimientos (63)"),
    "curtosis_63":   ("Riesgo", "Curtosis en exceso (63)"),
    "razon_colas":   ("Riesgo", "Razón de colas p95/p5 (252)"),
    "beta_126":      ("Relativo", "Beta vs índice equiponderado (126)"),
    "corr_63":       ("Relativo", "Correlación con el universo (63)"),
    "vol_idio_126":  ("Relativo", "Volatilidad idiosincrática (126)"),
    "fuerza_rel_63": ("Relativo", "Fuerza relativa vs universo (63)"),
}


def calcular_todos(P: pd.DataFrame, fa: float = 252.0) -> Dict[str, pd.DataFrame]:
    """
    Calcula los 39 indicadores del catálogo para todos los activos a la vez.

    Devuelve {nombre_indicador: DataFrame(fecha × activo)}. Todo es point-in-time:
    la fila t de cualquier indicador sólo usa precios con fecha ≤ t.
    """
    if not isinstance(P, pd.DataFrame):
        raise TypeError("calcular_todos espera un DataFrame de precios (fecha × activo).")

    ref = indice_equiponderado(P)
    bb = bollinger(P, 21, 2.0)
    reg = pendiente_regresion(P, 63, fa)
    mac = macd(P, 12, 26, 9)

    ind: Dict[str, pd.DataFrame] = {
        # Momentum
        "roc_21": roc(P, 21),
        "roc_63": roc(P, 63),
        "roc_126": roc(P, 126),
        "roc_252": roc(P, 252),
        "mom_12_1": momentum_12_1(P, 252, 21, True, fa),
        "rsi_14": rsi(P, 14),
        "estocastico_14": estocastico(P, 14, 3),
        "williams_14": williams_r(P, 14),
        # Tendencia
        "sma_21_63": razon_sma(P, 21, 63),
        "sma_50_200": cruce_dorado(P, 50, 200),
        "macd_hist": mac["macd_hist"],
        "pendiente_63": reg["pendiente"],
        "r2_63": reg["r2"],
        "aroon_63": aroon(P, 63),
        "adx_14": adx_cierres(P, 14),
        "hurst_126": hurst(P, 126),
        # Posición
        "dist_max_252": distancia_maximo(P, 252),
        "dist_min_252": distancia_minimo(P, 252),
        "bb_pct_b": bb["bb_pct_b"],
        "z_precio_21": z_precio(P, 21),
        # Volatilidad
        "vol_21": volatilidad_realizada(P, 21, fa),
        "vol_63": volatilidad_realizada(P, 63, fa),
        "vol_252": volatilidad_realizada(P, 252, fa),
        "vol_ewma": volatilidad_ewma(P, 0.94, fa),
        "razon_vol": razon_volatilidad(P, 21, 252, fa),
        "bb_ancho": bb["bb_ancho"],
        "atr_14": atr_cierres(P, 14),
        # Riesgo
        "dd_actual": drawdown_actual(P, 252),
        "ulcer_63": ulcer(P, 63),
        "desv_baja_63": desviacion_baja(P, 63, fa),
        "var_63": var_historico(P, 63, 0.95),
        "cvar_63": cvar_historico(P, 63, 0.95),
        "sesgo_63": sesgo(P, 63),
        "curtosis_63": curtosis(P, 63),
        "razon_colas": razon_colas(P, 252),
        # Relativos
        "beta_126": beta_movil(P, 126, ref),
        "corr_63": correlacion_universo(P, 63, ref),
        "vol_idio_126": vol_idiosincratica(P, 126, fa, ref),
        "fuerza_rel_63": fuerza_relativa(P, 63, ref),
    }
    faltan = set(CATALOGO) - set(ind)
    if faltan:
        raise RuntimeError(f"Indicadores del catálogo sin calcular: {sorted(faltan)}")
    return ind


def tabla_catalogo() -> pd.DataFrame:
    """El catálogo como tabla (familia, descripción), para documentar en el notebook."""
    return (pd.DataFrame([{"Indicador": k, "Familia": v[0], "Descripción": v[1]}
                          for k, v in CATALOGO.items()])
            .set_index("Indicador").sort_values(["Familia", "Indicador"]))


def ultimos_valores(ind: Dict[str, pd.DataFrame], fecha=None) -> pd.DataFrame:
    """Corte transversal de todos los indicadores en una fecha (activos × indicadores)."""
    salida = {}
    for nombre, df in ind.items():
        serie = df.loc[:fecha].iloc[-1] if fecha is not None else df.iloc[-1]
        salida[nombre] = serie
    return pd.DataFrame(salida)
