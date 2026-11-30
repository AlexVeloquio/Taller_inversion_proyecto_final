"""
Pruebas de los módulos nuevos: indicadores, panel de aprendizaje y estrategia.

La prueba que más importa de este archivo es `test_sin_anticipacion_*`: comprueba
que alterar el futuro no cambia el pasado. Si esa falla, todos los resultados del
notebook son inválidos aunque el resto pase.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from opt_portafolio import indicadores as I
from opt_portafolio import ml as ML
from opt_portafolio.config import Config
from opt_portafolio.datos import Panel


# ─────────────────────────── Datos sintéticos ───────────────────────────


@pytest.fixture(scope="module")
def precios() -> pd.DataFrame:
    """Seis activos con tendencias y volatilidades distintas, 900 días hábiles."""
    rng = np.random.default_rng(11)
    fechas = pd.bdate_range("2021-01-04", periods=900)
    nombres = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    derivas = np.array([0.0006, 0.0004, 0.0002, 0.0000, -0.0002, 0.0003])
    vols = np.array([0.010, 0.014, 0.018, 0.012, 0.022, 0.016])
    # Un factor común más ruido propio: así hay correlación y también dispersión.
    comun = rng.normal(0, 0.008, len(fechas))
    r = derivas + vols * rng.normal(0, 1, (len(fechas), len(nombres))) + comun[:, None] * 0.6
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=fechas, columns=nombres)


@pytest.fixture(scope="module")
def indicadores(precios):
    return I.calcular_todos(precios, 252.0)


# ─────────────────────────── Indicadores ───────────────────────────


def test_catalogo_completo(indicadores):
    assert set(indicadores) == set(I.CATALOGO)
    assert len(indicadores) == 39


def test_indicadores_mismo_indice(precios, indicadores):
    for nombre, df in indicadores.items():
        assert df.shape == precios.shape, nombre
        assert (df.index == precios.index).all(), nombre


def test_rsi_en_rango(indicadores):
    v = indicadores["rsi_14"].to_numpy()
    v = v[np.isfinite(v)]
    assert v.min() >= -1e-9 and v.max() <= 100 + 1e-9


def test_estocastico_en_rango(indicadores):
    v = indicadores["estocastico_14"].to_numpy()
    v = v[np.isfinite(v)]
    assert v.min() >= -1e-9 and v.max() <= 100 + 1e-9


def test_drawdown_no_positivo(indicadores):
    v = indicadores["dd_actual"].to_numpy()
    assert np.nanmax(v) <= 1e-12


def test_r2_en_rango(indicadores):
    v = indicadores["r2_63"].to_numpy()
    v = v[np.isfinite(v)]
    assert v.min() >= -1e-9 and v.max() <= 1 + 1e-9


def test_volatilidades_positivas(indicadores):
    for k in ("vol_21", "vol_63", "vol_252", "vol_ewma", "desv_baja_63", "ulcer_63"):
        v = indicadores[k].to_numpy()
        assert np.nanmin(v) >= -1e-12, k


def test_pendiente_detecta_tendencia(precios):
    """Una serie que crece de forma exacta debe dar R² = 1 y la pendiente correcta."""
    n = 300
    tasa = 0.0004
    s = pd.Series(100 * np.exp(tasa * np.arange(n)), index=pd.bdate_range("2022-01-03", periods=n))
    reg = I.pendiente_regresion(s, 63, 252.0)
    assert reg["r2"].iloc[-1] == pytest.approx(1.0, abs=1e-9)
    assert reg["pendiente"].iloc[-1] == pytest.approx(tasa * 252, rel=1e-6)


def test_indicadores_son_point_in_time(precios):
    """
    La propiedad que sostiene todo: alterar el futuro no puede cambiar el pasado.
    Se recortan las series en k y se comprueba que los valores hasta k coinciden
    con los de la serie completa.
    """
    k = 600
    completo = I.calcular_todos(precios, 252.0)
    recortado = I.calcular_todos(precios.iloc[: k + 1], 252.0)
    for nombre in I.CATALOGO:
        a = completo[nombre].iloc[: k + 1].to_numpy(dtype=float)
        b = recortado[nombre].to_numpy(dtype=float)
        ambos = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[ambos], b[ambos], atol=1e-10), f"{nombre} mira al futuro"
        assert (np.isfinite(a) == np.isfinite(b)).all(), f"{nombre} difiere en faltantes"


# ─────────────────────────── Panel de aprendizaje ───────────────────────────


def test_zscore_transversal_centrado():
    df = pd.DataFrame(np.array([[1.0, 2, 3, 4, 100]]), columns=list("abcde"))
    z = ML.zscore_transversal(df, 3.0)
    # La mediana debe quedar en cero y el atípico recortado, no arrastrar al resto.
    assert z.iloc[0].median() == pytest.approx(0.0, abs=1e-9)
    assert z.iloc[0].max() <= 3.0 + 1e-9


def test_panel_ml_objetivo_relativo(precios, indicadores):
    cfg = ML.ConfigML(HORIZONTE=21)
    panel = ML.construir_panel_ml(precios, indicadores, cfg)
    assert set(ML.VARIABLES).issubset(panel.columns)
    # El objetivo está centrado por fecha: suma cero en cada corte transversal.
    por_fecha = panel["y"].dropna().groupby(level="fecha").sum()
    assert np.abs(por_fecha).max() < 1e-9


def test_fecha_resuelve_correcta(precios, indicadores):
    cfg = ML.ConfigML(HORIZONTE=21)
    panel = ML.construir_panel_ml(precios, indicadores, cfg)
    fechas = panel.index.get_level_values("fecha").unique()
    f = fechas[len(fechas) // 2]
    resuelve = panel.xs(f, level="fecha")["fecha_resuelve"].iloc[0]
    pos_f = list(precios.index).index(f)
    assert resuelve == precios.index[pos_f + 21]


def test_purga_excluye_objetivos_no_observados(precios, indicadores):
    """En la fecha t no puede entrenarse con muestras cuyo objetivo aún no ocurre."""
    cfg = ML.ConfigML(HORIZONTE=21)
    panel = ML.construir_panel_ml(precios, indicadores, cfg)
    modelo = ML.ModeloTransversal(cfg)
    fechas = panel.index.get_level_values("fecha").unique()
    t = fechas[int(len(fechas) * 0.8)]
    tr = modelo._datos_entrenamiento(panel, t)
    assert len(tr) > 0
    assert (tr["fecha_resuelve"] <= t).all()
    assert tr.index.get_level_values("fecha").max() <= t


def test_senal_estandarizada(precios, indicadores):
    cfg = ML.ConfigML(HORIZONTE=21, MODELO="ridge", MIN_MUESTRAS=200)
    panel = ML.construir_panel_ml(precios, indicadores, cfg)
    modelo = ML.ModeloTransversal(cfg)
    fechas = panel.index.get_level_values("fecha").unique()
    z = modelo.ajustar_y_predecir(panel, fechas[int(len(fechas) * 0.8)])
    assert len(z) == precios.shape[1]
    assert abs(float(z.mean())) < 1e-9
    assert z.abs().max() <= cfg.Z_MAX + 1e-9


def test_ic_sin_evidencia_es_cero(precios, indicadores):
    """Antes de IC_MIN_FECHAS resultados observados, el IC usado debe ser 0."""
    cfg = ML.ConfigML(HORIZONTE=21, MODELO="ridge", MIN_MUESTRAS=200, IC_MIN_FECHAS=12)
    panel = ML.construir_panel_ml(precios, indicadores, cfg)
    modelo = ML.ModeloTransversal(cfg)
    fechas = list(panel.index.get_level_values("fecha").unique())
    inicio = int(len(fechas) * 0.55)
    for f in fechas[inicio : inicio + 5 * 21 : 21]:
        modelo.ajustar_y_predecir(panel, f)
    assert modelo.ic_disponible_en(panel, fechas[inicio + 5 * 21]) == 0.0


def test_ic_acotado(precios, indicadores):
    cfg = ML.ConfigML(HORIZONTE=21, MODELO="ridge", MIN_MUESTRAS=200, IC_MAX=0.08)
    panel = ML.construir_panel_ml(precios, indicadores, cfg)
    modelo = ML.ModeloTransversal(cfg)
    fechas = list(panel.index.get_level_values("fecha").unique())
    for f in fechas[int(len(fechas) * 0.45) :: 21]:
        modelo.ajustar_y_predecir(panel, f)
    for f in fechas[int(len(fechas) * 0.6) :: 21]:
        ic = modelo.ic_disponible_en(panel, f)
        assert 0.0 <= ic <= cfg.IC_MAX + 1e-12


# ─────────────────── La prueba central: sin anticipación ───────────────────


def test_sin_anticipacion_capa_ml(precios):
    cfg = ML.ConfigML(HORIZONTE=21, MODELO="ridge", MIN_MUESTRAS=200)
    r = ML.verificar_no_anticipacion_ml(precios, cfg, fa=252.0, corte=0.7, semilla=3)
    assert r["sin look-ahead"], (
        f"Fuga de información: señal {r['diferencia máxima en señal']:.2e}, "
        f"IC {r['diferencia máxima en IC']:.2e}"
    )


# ─────────────────────────── Estrategia ───────────────────────────


def test_estrategia_ml_respeta_cotas(precios, indicadores):
    from opt_portafolio.estrategias import Contexto
    from opt_portafolio.estrategias_ml import crear_estrategia_ml

    cfg = Config(W_MIN=0.05, W_MAX=0.25, VENTANA_ENTRENAMIENTO=400)
    cfg_ml = ML.ConfigML(HORIZONTE=21, MODELO="ridge", MIN_MUESTRAS=200)
    R = precios.pct_change(fill_method=None).dropna()
    fechas = [R.index[-1]]
    sen = ML.precalcular_senales(precios, indicadores, fechas, cfg_ml, 252.0,
                                 usar_regimen=False, verbose=False)
    estrategia = crear_estrategia_ml(sen, usar_regimen=False, etiqueta="prueba")
    ctx = Contexto(fecha=R.index[-1], R=R.iloc[-cfg.VENTANA_ENTRENAMIENTO:], P=precios,
                   rf=cfg.TASA_LIBRE, fa=252.0, w_prev=np.zeros(precios.shape[1]),
                   cfg=cfg, dd_actual=0.0, estado={})
    w, info = estrategia(ctx)
    w = np.asarray(w, dtype=float)

    assert np.isfinite(w).all()
    assert (w >= -1e-9).all(), "el mandato no permite ventas en corto"
    assert w.sum() <= 1 + 1e-6, "no hay apalancamiento"
    assert (w <= cfg.W_MAX + 1e-6).all(), "se violó el techo por activo"
    assert "ic_ml" in info and 0.0 <= info["ic_ml"] <= cfg_ml.IC_MAX + 1e-12


def test_ic_cero_equivale_al_prior(precios, indicadores):
    """
    La propiedad de degradación elegante: con IC = 0 la estrategia con ML debe
    dar exactamente lo mismo que el modelo sin señal direccional.
    """
    from opt_portafolio.estrategias import Contexto
    from opt_portafolio.estrategias_ml import crear_estrategia_ml

    cfg = Config(VENTANA_ENTRENAMIENTO=400, IC_MOMENTUM=0.0)
    cfg_ml = ML.ConfigML(HORIZONTE=21, MODELO="ridge", MIN_MUESTRAS=200)
    R = precios.pct_change(fill_method=None).dropna()
    sen = ML.precalcular_senales(precios, indicadores, [R.index[-1]], cfg_ml, 252.0,
                                 usar_regimen=False, verbose=False)

    def correr(ic):
        e = crear_estrategia_ml(sen, usar_regimen=False, ic_fijo=ic, etiqueta="p")
        ctx = Contexto(fecha=R.index[-1], R=R.iloc[-cfg.VENTANA_ENTRENAMIENTO:], P=precios,
                       rf=cfg.TASA_LIBRE, fa=252.0, w_prev=np.zeros(precios.shape[1]),
                       cfg=cfg, dd_actual=0.0, estado={})
        return np.asarray(e(ctx)[0], dtype=float)

    from opt_portafolio.estrategias import mejorado
    ctx = Contexto(fecha=R.index[-1], R=R.iloc[-cfg.VENTANA_ENTRENAMIENTO:], P=precios,
                   rf=cfg.TASA_LIBRE, fa=252.0, w_prev=np.zeros(precios.shape[1]),
                   cfg=cfg, dd_actual=0.0, estado={})
    base = np.asarray(mejorado(ctx)[0], dtype=float)
    assert np.allclose(correr(0.0), base, atol=1e-9)


def test_multiplicador_regimen_en_rango():
    cfg = ML.ConfigML(REGIMEN_PISO_EXPO=0.6)
    reg = ML.ModeloRegimen(cfg)
    reg.base[pd.Timestamp("2024-01-02")] = 0.4
    reg.predicciones[pd.Timestamp("2024-01-02")] = 0.9
    panel = pd.DataFrame(index=[pd.Timestamp("2024-01-02")])
    # Con p muy por encima de la base, el recorte se topa en el piso.
    reg.probabilidad = lambda *a, **k: 0.9  # type: ignore[method-assign]
    m = reg.multiplicador(panel, pd.Timestamp("2024-01-02"))
    assert cfg.REGIMEN_PISO_EXPO - 1e-9 <= m <= 1.0 + 1e-9
