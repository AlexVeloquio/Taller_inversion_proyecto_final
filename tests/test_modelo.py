"""
Pruebas unitarias. Correr con:  python -m pytest -q tests/

Usan DATOS SINTÉTICOS (tests/datos_sinteticos.py): verifican mecánica, no desempeño.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datos_sinteticos import escribir_bloques, generar_precios  # noqa: E402
from opt_portafolio import estimadores as E  # noqa: E402
from opt_portafolio import kelly as K  # noqa: E402
from opt_portafolio import metricas as M  # noqa: E402
from opt_portafolio import optimizador as O  # noqa: E402
from opt_portafolio.backtest import simular  # noqa: E402
from opt_portafolio.config import Config  # noqa: E402
from opt_portafolio.datos import cortes_periodo, leer_bloques, preparar_panel  # noqa: E402
from opt_portafolio.estrategias import ESTRATEGIAS, mejorado, original_max_fitness  # noqa: E402
from opt_portafolio.fitness import ParamsFitness, componentes_fitness_v1, componentes_fitness_v2  # noqa: E402
from opt_portafolio.validacion import verificar_no_anticipacion  # noqa: E402

CFG_RAPIDA = Config(N_MUESTRAS=400, N_SEMILLAS_SLSQP=1, MAXITER_SLSQP=40, VENTANA_ENTRENAMIENTO=378,
                    GRUPOS={"G": (["SINT01", "SINT02", "SINT03"], 0.40)})


@pytest.fixture(scope="module")
def panel():
    with tempfile.TemporaryDirectory() as d:
        ruta = os.path.join(d, "sint.xlsx")
        escribir_bloques(generar_precios(), ruta)
        series = leer_bloques(ruta)
    return preparar_panel(series, CFG_RAPIDA)


# ── Datos ────────────────────────────────────────────────────────────────
def test_parser_y_exclusiones(panel):
    assert "CONGELADA" in panel.excluidos and "CORTA" in panel.excluidos
    assert panel.rends.shape[1] == 10
    assert not panel.rends.isna().any().any()
    d = panel.diagnostico
    assert d.loc["CORTA", "Dictamen"].startswith("EXCLUIR (historia")


# ── Métricas ─────────────────────────────────────────────────────────────
def test_cagr_usa_la_longitud_de_la_serie():
    r = np.full(504, 0.001)
    fa = 252.0
    assert np.isclose(M.cagr(r, fa)[0], 1.001 ** 252 - 1)
    assert np.isclose(M.cagr(r[:252], fa)[0], 1.001 ** 252 - 1)   # el original fallaba aquí


def test_drawdown_y_ulcer():
    r = np.array([0.10, -0.20, 0.05, 0.10])
    v = np.cumprod(1 + np.r_[0, r])
    dd = v / np.maximum.accumulate(v) - 1
    assert np.isclose(M.max_drawdown(r)[0], dd.min())
    assert np.isclose(M.ulcer_index(r)[0], np.sqrt(np.mean(dd[1:] ** 2)))


def test_cvar_es_mayor_o_igual_que_var():
    r = np.random.default_rng(0).standard_t(3, (2000, 5)) * 0.01
    var_, cvar_ = M.var_cvar(r, 0.95)
    assert np.all(cvar_ >= var_)


def test_ratio_diversificacion():
    S = np.diag([0.04, 0.09])
    w = np.array([0.5, 0.5])
    assert M.ratio_diversificacion(w, S) > 1
    assert np.isclose(M.ratio_diversificacion(np.array([1.0, 0.0]), S), 1.0)


# ── Fitness ──────────────────────────────────────────────────────────────
def test_fitness_v2_reproduce_v1(panel):
    """Con los parámetros originales la v2 debe dar exactamente el Fitness del notebook."""
    R = panel.rends.values
    v1 = componentes_fitness_v1(R, 0.0, panel.fa)["Fitness"]
    v2 = componentes_fitness_v2(R, 0.0, panel.fa, ParamsFitness.original())["Fitness"]
    assert np.allclose(v1, v2, equal_nan=True)


def test_fitness_signo_negativo():
    r = np.random.default_rng(1).normal(-0.001, 0.01, (600, 1))
    assert componentes_fitness_v1(r, 0.0, 252)["Fitness"][0] < 0


def test_omega_semanal(panel):
    cortes = cortes_periodo(panel.rends.index, "W-FRI")
    assert cortes[0] == 0 and np.all(np.diff(cortes) > 0)
    agregado = M.agregar(panel.rends.values[:, :1], cortes)
    total_d = np.prod(1 + panel.rends.values[:, 0])
    assert np.isclose(np.prod(1 + agregado[:, 0]), total_d)


# ── Estimadores ──────────────────────────────────────────────────────────
def test_ledoit_wolf_identidad_coincide_con_sklearn(panel):
    sk = pytest.importorskip("sklearn.covariance")
    X = panel.rends.values[:300]
    S, d = E.ledoit_wolf(X, "identidad")
    ref = sk.LedoitWolf().fit(X)
    assert np.allclose(S, ref.covariance_, rtol=1e-6)
    assert np.isclose(d, ref.shrinkage_, atol=1e-8)


def test_ledoit_wolf_correlacion_constante(panel):
    S, d = E.ledoit_wolf(panel.rends.values[:300], "correlacion_constante")
    assert 0 <= d <= 1
    assert np.linalg.eigvalsh(S).min() > 0


def test_prior_equilibrio_da_la_prima_al_1N():
    S = np.array([[0.04, 0.01], [0.01, 0.09]])
    pi = E.prior_equilibrio(S, 0.05)
    assert np.isclose(np.full(2, 0.5) @ pi, 0.05)


def test_momentum_sin_datos_futuros(panel):
    P = panel.precios
    a = E.momentum_12_1(P.iloc[:400])
    P2 = P.copy()
    P2.iloc[400:] *= 3.0
    b = E.momentum_12_1(P2.iloc[:400])
    assert np.allclose(a.values, b.values)


# ── Kelly ────────────────────────────────────────────────────────────────
def test_kelly_formulas():
    assert np.isclose(K.kelly_continuo(0.08, 0.15 ** 2), 0.08 / 0.0225)      # ejemplo de la clase: 3.56
    assert np.isclose(K.kelly_binario(0.6, 1.0), 0.2)
    assert np.isclose(K.prob_caida(0.5, 1.0), 0.5)
    assert np.isclose(K.prob_caida(0.5, 0.5), 0.125)
    assert np.isclose(K.crecimiento_relativo(0.5), 0.75)


def test_kelly_multivariado_maximiza_crecimiento():
    S = np.array([[0.04, 0.01], [0.01, 0.09]])
    ex = np.array([0.05, 0.06])
    w = K.kelly_multivariado(ex, S)
    g = K.crecimiento_log(w, ex, S)
    for d in np.random.default_rng(0).normal(0, 0.05, (50, 2)):
        assert K.crecimiento_log(w + d, ex, S) <= g + 1e-12


def test_topes_kelly_no_negativos():
    S = np.diag([0.04, 0.09, 0.16])
    hi = K.topes_kelly(np.array([0.02, -0.01, 0.10]), S, 0.5, 0.25)
    assert hi[1] == 0 and np.all(hi <= 0.25) and np.all(hi >= 0)


# ── Optimizador ──────────────────────────────────────────────────────────
def test_proyeccion_respeta_cotas():
    rng = np.random.default_rng(3)
    lo, hi = np.full(10, 0.05), np.full(10, 0.25)
    for _ in range(100):
        w = O.proyectar(rng.normal(0.1, 0.3, 10), lo, hi, 1.0)
        assert np.isclose(w.sum(), 1.0) and np.all(w >= lo - 1e-12) and np.all(w <= hi + 1e-12)


def test_muestreo_vectorizado_factible():
    lo = np.array([0.0, 0.05, 0.05, 0.0])
    hi = np.array([0.1, 0.4, 0.4, 0.3])
    W = O.muestrear(lo, hi, 0.8, 500, np.random.default_rng(0))
    assert np.allclose(W.sum(axis=1), 0.8)
    assert (W >= lo - 1e-12).all() and (W <= hi + 1e-12).all()


# ── Estrategias y backtest ───────────────────────────────────────────────
def test_mejorado_respeta_restricciones(panel):
    res = simular("m", mejorado, panel, CFG_RAPIDA)
    W = res.pesos_objetivo
    assert (W.values >= -1e-10).all()
    assert (W.sum(axis=1) <= 1 + 1e-9).all()
    for d in res.decisiones:
        w, e = d["pesos"], d["exposicion"]
        if e > 0:
            assert (w <= np.maximum(d["techo_kelly"], 0) + 1e-8).all()          # techo de Kelly
            g = np.array([a in ["SINT01", "SINT02", "SINT03"] for a in d["activos"]])
            assert w[g].sum() <= 0.40 * e + 1e-6 or "aviso_cvar" in d          # tope de grupo


def test_cien_por_ciento_invertido(panel):
    res = simular("m100", ESTRATEGIAS["Mejorado · 100% invertido"], panel, CFG_RAPIDA)
    assert np.allclose(res.pesos_objetivo.sum(axis=1), 1.0, atol=1e-6)


def test_original_max_fitness_cotas(panel):
    res = simular("o", original_max_fitness, panel, CFG_RAPIDA)
    W = res.pesos_objetivo.values
    assert np.allclose(W.sum(axis=1), 1.0) and (W >= 0.05 - 1e-9).all() and (W <= 0.25 + 1e-9).all()


def test_sin_look_ahead(panel):
    out = verificar_no_anticipacion(mejorado, panel, CFG_RAPIDA, corte=0.75)
    assert out["decisiones comparadas"] > 0 and out["sin look-ahead"]


def test_reproducible(panel):
    a = simular("a", mejorado, panel, CFG_RAPIDA)
    b = simular("b", mejorado, panel, CFG_RAPIDA)
    assert np.allclose(a.pesos_objetivo.values, b.pesos_objetivo.values)


def test_costos_reducen_el_valor(panel):
    caro = CFG_RAPIDA.con(COMISION=0.01)
    a = simular("a", ESTRATEGIAS["1/N (Equiponderado)"], panel, CFG_RAPIDA)
    b = simular("b", ESTRATEGIAS["1/N (Equiponderado)"], panel, caro)
    assert b.nav.iloc[-1] < a.nav.iloc[-1]
