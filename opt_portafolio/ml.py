"""
§ML. Capa de aprendizaje automático.

Dos modelos, con propósitos distintos:

  1. MODELO TRANSVERSAL DE RENDIMIENTO (`ModeloTransversal`)
     Pregunta: de estos 10 activos, ¿cuáles van a rendir MEJOR QUE EL PROMEDIO
     en los próximos 21 días hábiles?
     Es un problema *relativo*, no de nivel: el objetivo está centrado en cada
     fecha (y_i − media de y en esa fecha). Esto importa porque lo que el
     optimizador necesita no es "¿subirá la bolsa?" sino "¿a quién sobrepondero?",
     y porque centrar por fecha elimina de un golpe el factor de mercado común,
     que es lo que domina los rendimientos y lo que ningún modelo con 10 activos
     y 5 años de historia puede predecir.

  2. MODELO DE RÉGIMEN (`ModeloRegimen`)
     Pregunta: ¿cuál es la probabilidad de que el universo completo caiga en los
     próximos 21 días? Es un clasificador sobre indicadores agregados (amplitud,
     correlación media, régimen de volatilidad). Su salida escala la exposición,
     nunca la composición.

Cómo entra el ML al portafolio, y por qué así
---------------------------------------------
NO se usa la predicción como si fuera el rendimiento esperado. Eso sería tomar
un R² de 0.02 y tratarlo como una certeza. Se usa la regla de Grinold y Kahn:

    α_i = IC · σ_i · z_i

donde `z_i` es la predicción estandarizada transversalmente e `IC` es la
*correlación de información realizada*, medida fuera de muestra. El tamaño de la
apuesta queda proporcional a la habilidad demostrada del modelo: si el IC es
0.03, la inclinación es pequeña; si el modelo no sirve, el IC tiende a 0 y la
estrategia colapsa al prior, que es el comportamiento correcto.

El IC se estima de forma *point-in-time*: en cada rebalanceo sólo se usa el
historial de predicciones ya evaluadas a esa fecha, con encogimiento hacia 0
(regla de la raíz de T) para que las primeras fechas, con poca evidencia, no
produzcan apuestas grandes.

Prevención de fuga de información (lo que hace que la validación valga)
-----------------------------------------------------------------------
El objetivo a 21 días se traslapa entre observaciones consecutivas. Si se
entrena con muestras cuyo objetivo todavía no se ha realizado, el modelo ve el
futuro. Aquí, para entrenar en la fecha t sólo se admiten muestras con

    fecha + HORIZONTE ≤ t                       (purga)

Es decir: en t se entrena con observaciones cuyo resultado ya se conoce al
cierre de t. El escalamiento de variables también se ajusta sólo con esos datos.
`verificar_no_anticipacion_ml()` comprueba la propiedad alterando el futuro y
exigiendo que las predicciones pasadas no cambien.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from . import indicadores as I

# ─────────────────────────────────────────────────────────────────────────────
#  Configuración de la capa ML
# ─────────────────────────────────────────────────────────────────────────────

#  Subconjunto de indicadores que entran como variables explicativas.
#  Se excluyen los redundantes (vol_21 y vol_252 están resumidos en razon_vol;
#  williams_14 es el estocástico espejeado) para no inflar la dimensión.
VARIABLES = [
    # Momentum
    "roc_21", "roc_63", "roc_126", "mom_12_1", "rsi_14", "estocastico_14",
    # Tendencia
    "sma_21_63", "sma_50_200", "macd_hist", "pendiente_63", "r2_63", "aroon_63",
    "adx_14", "hurst_126",
    # Posición
    "dist_max_252", "dist_min_252", "bb_pct_b", "z_precio_21",
    # Volatilidad
    "vol_63", "vol_ewma", "razon_vol", "bb_ancho",
    # Riesgo
    "dd_actual", "ulcer_63", "desv_baja_63", "cvar_63", "sesgo_63", "curtosis_63",
    "razon_colas",
    # Relativos
    "beta_126", "corr_63", "vol_idio_126", "fuerza_rel_63",
]


@dataclass(frozen=True)
class ConfigML:
    HORIZONTE: int = 21              # días hábiles del objetivo (≈1 mes)
    MIN_MUESTRAS: int = 400          # mínimo de filas para entrenar; por debajo, señal = 0
    VENTANA_ML: Optional[int] = None  # None = ventana expansiva; un entero = ventana móvil (días)
    Z_MAX: float = 3.0               # recorte de las variables y de la señal, en desviaciones
    MODELO: str = "ensamble"         # "ridge" | "arbol" | "bosque" | "ensamble"
    RIDGE_ALPHAS: tuple = (0.1, 1.0, 10.0, 100.0, 1000.0)
    ARBOL_MAX_DEPTH: int = 3         # árboles deliberadamente poco profundos
    ARBOL_N_ITER: int = 120
    ARBOL_LR: float = 0.03
    BOSQUE_N: int = 300
    BOSQUE_MAX_DEPTH: int = 4
    IC_MAX: float = 0.10             # tope al IC estimado: ninguna apuesta se dimensiona con IC > 0.10
    IC_MIN_FECHAS: int = 12          # fechas evaluadas antes de permitir IC > 0
    SEMILLA: int = 42
    # Modelo de régimen
    REGIMEN_HORIZONTE: int = 21
    REGIMEN_PISO_EXPO: float = 0.60  # multiplicador mínimo de exposición que puede imponer el régimen


# ─────────────────────────────────────────────────────────────────────────────
#  Construcción del panel de aprendizaje
# ─────────────────────────────────────────────────────────────────────────────

def zscore_transversal(df: pd.DataFrame, z_max: float = 3.0) -> pd.DataFrame:
    """
    Estandariza cada fila (una fecha) entre activos usando mediana y desviación
    absoluta mediana (MAD), no media y desviación estándar: con 10 activos un
    valor extremo mueve la media lo suficiente para contaminar a los otros nueve.
    La MAD se escala por 1.4826 para que coincida con σ en una normal.
    """
    med = df.median(axis=1)
    mad = (df.sub(med, axis=0)).abs().median(axis=1) * 1.4826
    sd = df.std(axis=1, ddof=0)
    escala = mad.where(mad > 1e-12, sd).replace(0, np.nan)
    return df.sub(med, axis=0).div(escala, axis=0).clip(-z_max, z_max)


def construir_panel_ml(precios: pd.DataFrame, indicadores: Dict[str, pd.DataFrame],
                       cfg_ml: ConfigML, variables: Sequence[str] = VARIABLES) -> pd.DataFrame:
    """
    Panel largo con índice (fecha, activo) y columnas:
        <variables estandarizadas transversalmente>, 'y', 'y_bruto', 'fecha_resuelve'

    'y' es el rendimiento relativo a HORIZONTE días: el rendimiento del activo
    menos el promedio transversal de esa fecha. 'fecha_resuelve' es la fecha en
    que ese objetivo queda observado, y es la columna que permite purgar.
    """
    faltan = [v for v in variables if v not in indicadores]
    if faltan:
        raise KeyError(f"Variables no presentes en los indicadores: {faltan}")

    h = cfg_ml.HORIZONTE
    X = {v: zscore_transversal(indicadores[v], cfg_ml.Z_MAX) for v in variables}

    # Objetivo: rendimiento futuro a h días. shift(-h) mira al futuro A PROPÓSITO:
    # es la variable a predecir. La purga es la que impide usarlo antes de tiempo.
    fwd = precios.shift(-h) / precios - 1
    y = fwd.sub(fwd.mean(axis=1), axis=0)          # relativo al promedio de la fecha

    idx = precios.index
    resuelve = pd.Series(idx, index=idx).shift(-h)  # fecha en que se observa el objetivo

    piezas = []
    for v in variables:
        piezas.append(X[v].stack(future_stack=True).rename(v))
    panel = pd.concat(piezas, axis=1)
    panel["y"] = y.stack(future_stack=True)
    panel["y_bruto"] = fwd.stack(future_stack=True)
    panel.index.names = ["fecha", "activo"]
    panel["fecha_resuelve"] = panel.index.get_level_values("fecha").map(resuelve)

    # Se conservan las filas con todas las variables; 'y' puede faltar al final de
    # la muestra (los últimos h días no tienen futuro observado todavía).
    return panel.dropna(subset=list(variables))


# ─────────────────────────────────────────────────────────────────────────────
#  Modelos
# ─────────────────────────────────────────────────────────────────────────────

def _construir_estimadores(cfg_ml: ConfigML) -> Dict[str, object]:
    """Catálogo de modelos. Todos con regularización fuerte: el ruido domina la señal."""
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        # Lineal regularizado. Es la referencia obligada: si un modelo no-lineal no
        # le gana, el no-lineal sólo está memorizando.
        "ridge": Pipeline([("esc", StandardScaler()),
                           ("mod", Ridge(alpha=100.0, random_state=None))]),
        # Árboles con gradiente, poco profundos y con tasa de aprendizaje baja.
        "arbol": HistGradientBoostingRegressor(
            max_depth=cfg_ml.ARBOL_MAX_DEPTH, max_iter=cfg_ml.ARBOL_N_ITER,
            learning_rate=cfg_ml.ARBOL_LR, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False,
            random_state=cfg_ml.SEMILLA),
        # Bosque: promedia muchos árboles decorrelacionados; muy robusto al ruido.
        "bosque": RandomForestRegressor(
            n_estimators=cfg_ml.BOSQUE_N, max_depth=cfg_ml.BOSQUE_MAX_DEPTH,
            min_samples_leaf=30, max_features=0.5, n_jobs=-1,
            random_state=cfg_ml.SEMILLA),
    }


def _alpha_ridge_por_validacion(Xtr: np.ndarray, ytr: np.ndarray, alphas, semilla: int) -> float:
    """
    Elige α de Ridge con validación temporal: los últimos 25% de las filas (que ya
    están ordenadas por fecha) hacen de validación. No se usa KFold aleatorio
    porque mezclaría fechas y volvería a introducir traslape.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    n = len(ytr)
    corte = int(n * 0.75)
    if corte < 50 or n - corte < 25:
        return float(np.median(alphas))
    esc = StandardScaler().fit(Xtr[:corte])
    A, B = esc.transform(Xtr[:corte]), esc.transform(Xtr[corte:])
    mejor, mejor_err = float(np.median(alphas)), np.inf
    for a in alphas:
        m = Ridge(alpha=a).fit(A, ytr[:corte])
        err = float(np.mean((m.predict(B) - ytr[corte:]) ** 2))
        if err < mejor_err:
            mejor, mejor_err = float(a), err
    return mejor


@dataclass
class ResultadoEntrenamiento:
    """Lo que queda de un entrenamiento en una fecha: útil para auditar la decisión."""
    fecha: pd.Timestamp
    n_muestras: int
    modelo: str
    alpha_ridge: Optional[float] = None
    importancias: Optional[pd.Series] = None


class ModeloTransversal:
    """
    Modelo de rendimiento relativo a 21 días, entrenado de nuevo en cada rebalanceo
    con purga estricta. El objeto guarda el historial de predicciones para poder
    medir el IC fuera de muestra tal como se habría conocido en cada momento.
    """

    def __init__(self, cfg_ml: ConfigML, variables: Sequence[str] = VARIABLES):
        self.cfg = cfg_ml
        self.variables = list(variables)
        self.historial: List[ResultadoEntrenamiento] = []
        self.predicciones: Dict[pd.Timestamp, pd.Series] = {}
        self._ultimo_ajuste = None
        self._ic_cache: Dict[pd.Timestamp, float] = {}   # IC ya calculado por fecha
        self._resuelve: Optional[pd.Series] = None       # fecha → fecha en que se observa

    # ── entrenamiento y predicción en una fecha ──────────────────────────
    def _datos_entrenamiento(self, panel: pd.DataFrame, fecha: pd.Timestamp):
        """Muestras cuyo objetivo ya se observó al cierre de `fecha` (purga)."""
        resuelto = panel["fecha_resuelve"].notna() & (panel["fecha_resuelve"] <= fecha)
        tr = panel[resuelto & panel["y"].notna()]
        if self.cfg.VENTANA_ML is not None and len(tr):
            fechas = tr.index.get_level_values("fecha")
            limite = fechas.max() - pd.Timedelta(days=int(self.cfg.VENTANA_ML * 365 / 252))
            tr = tr[fechas >= limite]
        return tr

    def ajustar_y_predecir(self, panel: pd.DataFrame, fecha: pd.Timestamp) -> pd.Series:
        """
        Entrena con todo lo resuelto hasta `fecha` y predice el corte transversal de
        `fecha`. Devuelve la señal estandarizada z (media 0, desviación 1 entre
        activos). Si no hay datos suficientes devuelve ceros: sin evidencia, sin apuesta.
        """
        tr = self._datos_entrenamiento(panel, fecha)
        try:
            hoy = panel.xs(fecha, level="fecha")
        except KeyError:
            return pd.Series(dtype=float)
        activos = hoy.index

        if len(tr) < self.cfg.MIN_MUESTRAS:
            self.historial.append(ResultadoEntrenamiento(fecha, len(tr), "sin_datos"))
            z = pd.Series(0.0, index=activos)
            self.predicciones[fecha] = z
            return z

        Xtr = tr[self.variables].to_numpy(dtype=float)
        ytr = tr["y"].to_numpy(dtype=float)
        Xhoy = hoy[self.variables].to_numpy(dtype=float)

        estim = _construir_estimadores(self.cfg)
        nombre = self.cfg.MODELO
        alpha = None
        predicciones = {}

        if nombre in ("ridge", "ensamble"):
            alpha = _alpha_ridge_por_validacion(Xtr, ytr, self.cfg.RIDGE_ALPHAS, self.cfg.SEMILLA)
            est = estim["ridge"]
            est.set_params(mod__alpha=alpha)
            est.fit(Xtr, ytr)
            predicciones["ridge"] = est.predict(Xhoy)
            self._ultimo_ajuste = est
        if nombre in ("arbol", "ensamble"):
            est = estim["arbol"].fit(Xtr, ytr)
            predicciones["arbol"] = est.predict(Xhoy)
            if nombre == "arbol":
                self._ultimo_ajuste = est
        if nombre in ("bosque", "ensamble"):
            est = estim["bosque"].fit(Xtr, ytr)
            predicciones["bosque"] = est.predict(Xhoy)
            if nombre == "bosque":
                self._ultimo_ajuste = est
        if not predicciones:
            raise ValueError(f"MODELO desconocido: {nombre}")

        # Ensamble: promedio de los rangos transversales. Promediar rangos y no
        # niveles evita que el modelo con la escala más amplia domine la mezcla.
        if len(predicciones) > 1:
            rangos = [stats.rankdata(p) for p in predicciones.values()]
            cruda = np.mean(rangos, axis=0)
        else:
            cruda = next(iter(predicciones.values()))

        imp = self._importancias(estim, nombre, Xtr, ytr)
        self.historial.append(ResultadoEntrenamiento(fecha, len(tr), nombre, alpha, imp))

        z = self._estandarizar(pd.Series(cruda, index=activos))
        self.predicciones[fecha] = z
        return z

    def _estandarizar(self, s: pd.Series) -> pd.Series:
        sd = s.std(ddof=0)
        if not np.isfinite(sd) or sd < 1e-12:
            return pd.Series(0.0, index=s.index)
        return ((s - s.mean()) / sd).clip(-self.cfg.Z_MAX, self.cfg.Z_MAX)

    def _importancias(self, estim, nombre, Xtr, ytr) -> Optional[pd.Series]:
        """Importancia de variables: coeficientes estandarizados (ridge) o impureza (bosque)."""
        try:
            if nombre in ("ridge", "ensamble"):
                coef = estim["ridge"]["mod"].coef_
                return pd.Series(np.abs(coef), index=self.variables)
            if nombre == "bosque":
                return pd.Series(estim["bosque"].feature_importances_, index=self.variables)
        except Exception:
            return None
        return None

    # ── IC realizado, point-in-time ──────────────────────────────────────
    def ic_por_fecha(self, panel: pd.DataFrame) -> pd.Series:
        """
        IC de Spearman entre la señal de cada fecha y el rendimiento relativo que
        efectivamente ocurrió. Spearman y no Pearson: lo que se usa es el ORDEN de
        los activos, y el orden es robusto a un solo activo con un movimiento extremo.
        """
        for fecha, z in self.predicciones.items():
            if fecha in self._ic_cache or z.empty or z.abs().sum() == 0:
                continue
            try:
                real = panel.xs(fecha, level="fecha")["y"]
            except KeyError:
                continue
            comun = z.index.intersection(real.dropna().index)
            if len(comun) >= 4:
                ic, _ = stats.spearmanr(z.loc[comun], real.loc[comun])
                if np.isfinite(ic):
                    self._ic_cache[fecha] = float(ic)
        return pd.Series(self._ic_cache, dtype=float).sort_index()

    def ic_disponible_en(self, panel: pd.DataFrame, fecha: pd.Timestamp) -> float:
        """
        IC que el comité podría haber estimado AL CIERRE DE `fecha`: sólo con
        predicciones cuyo resultado ya se observó. Se encoge hacia 0 con
        √(n/(n+n0)) para que 12 fechas no pesen como 100, y se acota a [0, IC_MAX]:
        un IC negativo se trata como "no hay señal", no como "apuesta al revés".
        """
        ic_series = self.ic_por_fecha(panel)
        if ic_series.empty:
            return 0.0
        if self._resuelve is None:
            self._resuelve = panel.groupby(level="fecha")["fecha_resuelve"].first()
        resuelto = self._resuelve
        validas = [f for f in ic_series.index
                   if f in resuelto.index and pd.notna(resuelto[f]) and resuelto[f] <= fecha]
        if len(validas) < self.cfg.IC_MIN_FECHAS:
            return 0.0
        muestra = ic_series.loc[validas]
        n = len(muestra)
        encogido = float(muestra.mean()) * np.sqrt(n / (n + self.cfg.IC_MIN_FECHAS))
        return float(np.clip(encogido, 0.0, self.cfg.IC_MAX))

    def resumen_ic(self, panel: pd.DataFrame) -> dict:
        """Diagnóstico del modelo: IC medio, su error estándar, t, tasa de acierto de signo."""
        ic = self.ic_por_fecha(panel)
        if ic.empty:
            return {"n_fechas": 0, "IC medio": np.nan, "IC t": np.nan,
                    "IC > 0": np.nan, "IR del IC": np.nan}
        n = len(ic)
        t = ic.mean() / (ic.std(ddof=1) / np.sqrt(n)) if ic.std(ddof=1) > 0 else np.nan
        return {"n_fechas": n, "IC medio": float(ic.mean()), "IC mediano": float(ic.median()),
                "IC desv. est.": float(ic.std(ddof=1)), "IC t": float(t),
                "IC > 0": float((ic > 0).mean()),
                "IR del IC": float(ic.mean() / ic.std(ddof=1)) if ic.std(ddof=1) > 0 else np.nan}


# ─────────────────────────────────────────────────────────────────────────────
#  Modelo de régimen
# ─────────────────────────────────────────────────────────────────────────────

def variables_regimen(precios: pd.DataFrame, indicadores: Dict[str, pd.DataFrame],
                      fa: float = 252.0) -> pd.DataFrame:
    """
    Variables agregadas del universo (una serie por fecha, no por activo):

      amplitud        % de activos por encima de su SMA de 200 días
      corr_media      correlación promedio con el índice: cuando sube, la
                      diversificación deja de funcionar, justo en las caídas
      razon_vol       régimen de volatilidad del índice
      dd_indice       drawdown vigente del índice
      rsi_medio       RSI promedio del universo
      disp_momentum   dispersión transversal del momentum: mide si hay
                      diferenciación entre activos o todo se mueve junto
      sesgo_indice    asimetría de los rendimientos del índice
    """
    ref = I.indice_equiponderado(precios)
    sma200 = precios.rolling(200, min_periods=200).mean()
    return pd.DataFrame({
        "amplitud": (precios > sma200).mean(axis=1).where(sma200.notna().all(axis=1)),
        "corr_media": indicadores["corr_63"].mean(axis=1),
        "razon_vol": I.razon_volatilidad(ref, 21, 252, fa),
        "dd_indice": I.drawdown_actual(ref, 252),
        "rsi_medio": indicadores["rsi_14"].mean(axis=1) / 100.0,
        "disp_momentum": indicadores["roc_63"].std(axis=1, ddof=0),
        "sesgo_indice": I.sesgo(ref, 63),
    }).dropna()


class ModeloRegimen:
    """
    Clasificador de la probabilidad de que el índice equiponderado caiga en los
    próximos 21 días. Regresión logística regularizada: con 7 variables y pocas
    observaciones independientes, un modelo más flexible sólo memoriza.

    La salida NO decide la composición. Escala la exposición:
        multiplicador = 1 − (p − p_base)⁺ / (1 − p_base),  acotado por abajo
    de modo que una probabilidad de caída igual a la incondicional no cambia nada,
    y sólo una señal claramente peor que lo normal reduce el riesgo.
    """

    def __init__(self, cfg_ml: ConfigML):
        self.cfg = cfg_ml
        self.predicciones: Dict[pd.Timestamp, float] = {}
        self.base: Dict[pd.Timestamp, float] = {}

    def _modelo(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        return Pipeline([("esc", StandardScaler()),
                         ("mod", LogisticRegression(C=0.3, max_iter=2000,
                                                    random_state=self.cfg.SEMILLA))])

    def preparar(self, precios: pd.DataFrame, indicadores: Dict[str, pd.DataFrame],
                 fa: float = 252.0) -> pd.DataFrame:
        """Panel de variables + etiqueta (1 = el índice cae en los próximos 21 días)."""
        V = variables_regimen(precios, indicadores, fa)
        ref = I.indice_equiponderado(precios)
        h = self.cfg.REGIMEN_HORIZONTE
        fwd = (ref.shift(-h) / ref - 1).reindex(V.index)
        V = V.copy()
        V["y"] = (fwd < 0).astype(float).where(fwd.notna())
        V["fecha_resuelve"] = pd.Series(V.index, index=V.index).shift(-h)
        return V

    def probabilidad(self, panel_reg: pd.DataFrame, fecha: pd.Timestamp) -> float:
        """Probabilidad de caída estimada en `fecha`, entrenando sólo con lo resuelto."""
        cols = [c for c in panel_reg.columns if c not in ("y", "fecha_resuelve")]
        tr = panel_reg[panel_reg["fecha_resuelve"].notna()
                       & (panel_reg["fecha_resuelve"] <= fecha)
                       & panel_reg["y"].notna()]
        if fecha not in panel_reg.index or len(tr) < 250 or tr["y"].nunique() < 2:
            self.predicciones[fecha] = np.nan
            return np.nan
        mod = self._modelo().fit(tr[cols].to_numpy(float), tr["y"].to_numpy(float))
        p = float(mod.predict_proba(panel_reg.loc[[fecha], cols].to_numpy(float))[0, 1])
        self.predicciones[fecha] = p
        self.base[fecha] = float(tr["y"].mean())
        return p

    def multiplicador(self, panel_reg: pd.DataFrame, fecha: pd.Timestamp) -> float:
        """Factor en [REGIMEN_PISO_EXPO, 1] por el que se multiplica la exposición."""
        p = self.probabilidad(panel_reg, fecha)
        if not np.isfinite(p):
            return 1.0
        p0 = self.base.get(fecha, 0.5)
        if p <= p0:
            return 1.0
        exceso = (p - p0) / max(1 - p0, 1e-6)
        return float(np.clip(1 - exceso, self.cfg.REGIMEN_PISO_EXPO, 1.0))

    def resumen(self, panel_reg: pd.DataFrame) -> dict:
        """AUC y tasa de acierto de las probabilidades fuera de muestra."""
        from sklearn.metrics import roc_auc_score
        p = pd.Series(self.predicciones).dropna()
        if p.empty:
            return {"n": 0, "AUC": np.nan, "Acierto": np.nan}
        y = panel_reg["y"].reindex(p.index).dropna()
        comun = p.index.intersection(y.index)
        if len(comun) < 10 or y.loc[comun].nunique() < 2:
            return {"n": len(comun), "AUC": np.nan, "Acierto": np.nan}
        auc = roc_auc_score(y.loc[comun], p.loc[comun])
        acierto = ((p.loc[comun] > 0.5).astype(float) == y.loc[comun]).mean()
        return {"n": int(len(comun)), "AUC": float(auc), "Acierto": float(acierto),
                "P(caída) media": float(p.mean()), "Tasa base de caída": float(y.loc[comun].mean())}


# ─────────────────────────────────────────────────────────────────────────────
#  Caché de señales para el backtest
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SenalesML:
    """
    Señales ML precalculadas para cada fecha de rebalanceo.

    Precalcular es lo correcto y además lo más rápido: la señal de la fecha t sólo
    depende de datos ≤ t, así que calcularlas todas de una vez da exactamente lo
    mismo que calcularlas dentro del bucle del backtest, sin repetir entrenamientos.
    """
    z: Dict[pd.Timestamp, pd.Series] = field(default_factory=dict)
    ic: Dict[pd.Timestamp, float] = field(default_factory=dict)
    mult_regimen: Dict[pd.Timestamp, float] = field(default_factory=dict)
    prob_caida: Dict[pd.Timestamp, float] = field(default_factory=dict)
    modelo: Optional[ModeloTransversal] = None
    regimen: Optional[ModeloRegimen] = None
    panel: Optional[pd.DataFrame] = None
    panel_regimen: Optional[pd.DataFrame] = None

    def senal(self, fecha: pd.Timestamp, activos: Sequence[str]) -> np.ndarray:
        s = self.z.get(fecha)
        if s is None:
            return np.zeros(len(activos))
        return s.reindex(activos).fillna(0.0).to_numpy(float)

    def ic_en(self, fecha: pd.Timestamp) -> float:
        return float(self.ic.get(fecha, 0.0))

    def multiplicador_en(self, fecha: pd.Timestamp) -> float:
        return float(self.mult_regimen.get(fecha, 1.0))


def precalcular_senales(precios: pd.DataFrame, indicadores: Dict[str, pd.DataFrame],
                        fechas: Sequence[pd.Timestamp], cfg_ml: ConfigML,
                        fa: float = 252.0, usar_regimen: bool = True,
                        verbose: bool = True) -> SenalesML:
    """
    Entrena y predice en cada fecha de rebalanceo, en orden cronológico.

    Devuelve un `SenalesML` con, por fecha: la señal z, el IC estimable en ese
    momento y el multiplicador de régimen. Todo point-in-time.
    """
    panel = construir_panel_ml(precios, indicadores, cfg_ml)
    modelo = ModeloTransversal(cfg_ml)
    reg = ModeloRegimen(cfg_ml)
    panel_reg = reg.preparar(precios, indicadores, fa) if usar_regimen else None

    out = SenalesML(modelo=modelo, regimen=reg if usar_regimen else None,
                    panel=panel, panel_regimen=panel_reg)
    fechas = list(pd.DatetimeIndex(sorted(fechas)))
    for i, f in enumerate(fechas):
        # El IC se estima ANTES de añadir la predicción de hoy (cuyo resultado se
        # desconoce), con el historial de predicciones ya resueltas.
        out.ic[f] = modelo.ic_disponible_en(panel, f)
        out.z[f] = modelo.ajustar_y_predecir(panel, f)
        if usar_regimen:
            out.mult_regimen[f] = reg.multiplicador(panel_reg, f)
            out.prob_caida[f] = reg.predicciones.get(f, np.nan)
        if verbose and (i + 1) % 6 == 0:
            print(f"    {i + 1}/{len(fechas)} fechas · IC estimado {out.ic[f]:+.3f}", flush=True)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Verificación de no anticipación
# ─────────────────────────────────────────────────────────────────────────────

def verificar_no_anticipacion_ml(precios: pd.DataFrame, cfg_ml: ConfigML,
                                 fa: float = 252.0, corte: float = 0.7,
                                 semilla: int = 7) -> dict:
    """
    Prueba de fuga de información de la capa ML.

    Se alteran al azar TODOS los precios posteriores a una fecha de corte y se
    vuelven a calcular las señales. Las señales anteriores al corte deben ser
    idénticas hasta precisión numérica. Si cambian, algo en la cadena
    (indicadores, estandarización, purga o entrenamiento) está mirando al futuro.
    """
    k = int(len(precios) * corte)
    fecha_corte = precios.index[k]
    rng = np.random.default_rng(semilla)

    P2 = precios.copy()
    r = precios.pct_change(fill_method=None)
    r2 = r.copy()
    bloque = r2.iloc[k + 1:]
    r2.iloc[k + 1:] = bloque.to_numpy() * rng.uniform(-3, 3, bloque.shape)
    base = P2.iloc[k].to_numpy(float)
    P2.iloc[k + 1:] = base * np.cumprod(1 + np.clip(r2.iloc[k + 1:].to_numpy(float), -0.9, None), axis=0)

    fechas = [f for f in precios.index[::21] if f <= fecha_corte][-6:]
    a = precalcular_senales(precios, I.calcular_todos(precios, fa), fechas, cfg_ml, fa,
                            usar_regimen=False, verbose=False)
    b = precalcular_senales(P2, I.calcular_todos(P2, fa), fechas, cfg_ml, fa,
                            usar_regimen=False, verbose=False)
    difs = [float((a.z[f] - b.z[f]).abs().max()) for f in fechas
            if f in a.z and f in b.z and not a.z[f].empty]
    dif_ic = [abs(a.ic[f] - b.ic[f]) for f in fechas if f in a.ic and f in b.ic]
    peor = max(difs + dif_ic) if (difs or dif_ic) else 0.0
    return {"fechas comparadas": len(fechas), "fecha de corte": fecha_corte.date(),
            "diferencia máxima en señal": max(difs) if difs else 0.0,
            "diferencia máxima en IC": max(dif_ic) if dif_ic else 0.0,
            "sin look-ahead": bool(peor < 1e-10)}


# ─────────────────────────────────────────────────────────────────────────────
#  Diagnóstico: ¿la señal separa ganadores de perdedores?
# ─────────────────────────────────────────────────────────────────────────────

def analisis_terciles(senales: SenalesML) -> pd.DataFrame:
    """
    Reparte los activos de cada fecha en tres grupos según la señal y mide el
    rendimiento relativo medio que obtuvo cada grupo. Con 10 activos no hay
    deciles, pero el diferencial alto-menos-bajo es la prueba económica directa
    de que la señal ordena: debe ser positivo y monótono.
    """
    filas = []
    panel = senales.panel
    for fecha, z in senales.z.items():
        if z.empty or z.abs().sum() == 0:
            continue
        try:
            real = panel.xs(fecha, level="fecha")["y"].dropna()
        except KeyError:
            continue
        comun = z.index.intersection(real.index)
        if len(comun) < 6:
            continue
        s = z.loc[comun].sort_values()
        n = len(s)
        k = max(1, n // 3)
        filas.append({
            "fecha": fecha,
            "Bajo": real.loc[s.index[:k]].mean(),
            "Medio": real.loc[s.index[k:n - k]].mean() if n - 2 * k > 0 else np.nan,
            "Alto": real.loc[s.index[-k:]].mean(),
        })
    if not filas:
        return pd.DataFrame()
    d = pd.DataFrame(filas).set_index("fecha")
    d["Alto − Bajo"] = d["Alto"] - d["Bajo"]
    return d


def resumen_terciles(terciles: pd.DataFrame) -> dict:
    if terciles.empty:
        return {}
    d = terciles["Alto − Bajo"].dropna()
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else np.nan
    return {"Rend. medio tercil Bajo": float(terciles["Bajo"].mean()),
            "Rend. medio tercil Medio": float(terciles["Medio"].mean()),
            "Rend. medio tercil Alto": float(terciles["Alto"].mean()),
            "Diferencial Alto − Bajo": float(d.mean()),
            "t del diferencial": float(t),
            "% fechas con diferencial > 0": float((d > 0).mean()),
            "n fechas": int(len(d))}
