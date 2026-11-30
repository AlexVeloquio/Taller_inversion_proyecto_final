"""
§1. Configuración y parámetros del modelo.

Todos los supuestos viven aquí, igual que en la celda §1 del notebook original.
Los nombres en MAYÚSCULAS se conservan a propósito para que quien conoce el
notebook encuentre cada parámetro con el mismo nombre.

Tres tipos de parámetro, que se calibran de forma distinta:
  [MANDATO]  Apetito de riesgo y restricciones del fondo (CVaR máximo, volatilidad
             objetivo, límites por activo y por grupo, regla de corte). Los fija el
             comité de inversión. NO se optimizan contra el backtest.
  [MODELO]   Parámetros de estimación y de la función Fitness (IC, fracción de Kelly,
             exponentes, penalización de rotación, ventanas). Se calibran con el
             análisis de sensibilidad walk-forward y se reportan con el número de
             variantes probadas (Deflated Sharpe).
  [DATO]     Supuestos de mercado que se actualizan con la fuente oficial
             (tasa de CETES, costos del intermediario).

Uso:
    from opt_portafolio.config import Config
    cfg = Config()                                   # valores base
    cfg2 = cfg.con(KELLY_FRACCION=0.25)              # copia con un cambio
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace, asdict
from typing import Optional


# Metadatos de los activos (copiados de la celda §2 del notebook original).
META = {
    "IGLNN-MX":  dict(nombre="iShares Physical Gold ETC", pais="México (SIC)", moneda="MXN",
                      sector="Alternativo", industria="Oro"),
    "SIVE-SE":   dict(nombre="Sivers Semiconductors AB", pais="Suecia", moneda="SEK",
                      sector="Tecnología", industria="Semiconductores / Fotónica"),
    "RHM-DE":    dict(nombre="Rheinmetall AG", pais="Alemania", moneda="EUR",
                      sector="Defensa", industria="Aeroespacial y Defensa"),
    "005930-KR": dict(nombre="Samsung Electronics", pais="Corea del Sur", moneda="KRW",
                      sector="Tecnología", industria="Electrónica / Memoria"),
    "SAP-DE":    dict(nombre="SAP SE", pais="Alemania", moneda="EUR",
                      sector="Tecnología", industria="Software empresarial"),
    "ASMLN-MX":  dict(nombre="ASML Holding NV", pais="México (SIC)", moneda="MXN",
                      sector="Tecnología", industria="Equipo de semiconductores"),
    "9984-JP":   dict(nombre="SoftBank Group Corp.", pais="Japón", moneda="JPY",
                      sector="Tecnología", industria="Holding de inversión"),
    "6861-JP":   dict(nombre="Keyence Corporation", pais="Japón", moneda="JPY",
                      sector="Industrial", industria="Automatización y sensores"),
    "6506-JP":   dict(nombre="Yaskawa Electric", pais="Japón", moneda="JPY",
                      sector="Industrial", industria="Robótica / Motion control"),
    "6954-JP":   dict(nombre="FANUC Corporation", pais="Japón", moneda="JPY",
                      sector="Industrial", industria="Robótica industrial"),
    "2330-TW":   dict(nombre="TSMC", pais="Taiwán", moneda="TWD",
                      sector="Tecnología", industria="Fundición de semiconductores"),
    "ISLNN-MX":  dict(nombre="iShares Silver ETC", pais="México (SIC)", moneda="MXN",
                      sector="Alternativo", industria="Plata"),
}


def info(ticker: str, campo: str) -> str:
    """Devuelve un metadato del activo; '—' si el ticker es desconocido (igual que el original)."""
    return META.get(ticker, {}).get(campo, "—")


@dataclass(frozen=True)
class Config:
    # ── Datos ────────────────────────────────────────────────────────────
    RUTA_ACCIONES: str = "ACCIONES.xlsx"
    HOJA: str = "Price History"
    RUTA_TIPOS_CAMBIO: Optional[str] = None   # [DATO] Excel/CSV: Fecha + una columna por moneda (MXN por unidad)
    MONEDA_BASE: str = "MXN"
    CONFIG_UNIVERSO: str = "robusto"          # "robusto" excluye series congeladas; "completo" conserva todo
    UMBRAL_STALE: float = 0.60                # % de días con rendimiento 0 a partir del cual se excluye
    UMBRAL_ALERTA: float = 0.20               # % a partir del cual se marca baja liquidez
    MIN_OBS: int = 250

    # ── Supuestos financieros ───────────────────────────────────────────
    CAPITAL: float = 1_000_000.0
    MONEDA: str = "MXN"
    # [DATO] CETES 28 días, subasta del 17-nov-2026 = 6.19%. Actualizar con Banxico antes de cada corrida.
    TASA_LIBRE: float = 0.0619
    TASA_LIBRE_ORIGINAL: float = 0.0          # la que usa el modelo original (se conserva para replicarlo)
    W_MIN: float = 0.05                       # [MANDATO] piso por activo (en el mejorado es condicional)
    W_MAX: float = 0.25                       # [MANDATO] techo por activo
    NIVEL_VAR: float = 0.95
    DDOF: int = 1
    FACTOR_ANUAL: object = "auto"             # "auto" = observaciones reales por año; o un número
    DIAS_EXCEL: int = 252

    # ── Estimación de μ y Σ (modelo mejorado) ───────────────────────────
    VENTANA_ENTRENAMIENTO: int = 504          # [MODELO] observaciones diarias (~2 años) por rebalanceo
    FRECUENCIA_COV: str = "W-FRI"             # [MODELO] "W-FRI" mitiga cierres asíncronos; "D" = diaria
    OBJETIVO_SHRINK: str = "correlacion_constante"   # o "identidad" o "ninguno"
    # Prior de μ − rf:
    #   "sharpe_constante": π_i = SHARPE_PRIOR · σ_i  (neutral; por omisión)
    #   "equilibrio":       π = δ Σ w_1/N con prima PRIMA_RIESGO (Black-Litterman con 1/N como
    #                       "mercado"; sesgado si el universo no es el mercado: ver documento)
    #   "bayes_stein":      medias históricas winsorizadas encogidas (Jorion 1986)
    MU_PRIOR: str = "sharpe_constante"
    SHARPE_PRIOR: float = 0.20                # [MODELO] Sharpe esperado por acción individual
    PRIMA_RIESGO: float = 0.05                # [MODELO] solo para MU_PRIOR="equilibrio"
    WINSOR_DIARIO: float = 0.01               # recorte de colas para medias históricas robustas

    # ── Alpha 1: Momentum 12-1 ajustado por volatilidad ─────────────────
    MOM_VENTANA: int = 252
    MOM_SALTO: int = 21
    MOM_AJUSTE_VOL: bool = True
    IC_MOMENTUM: float = 0.03                 # [MODELO] IC supuesto; 0 apaga la alpha (ablación)
    Z_MAX: float = 3.0

    # ── Kelly ───────────────────────────────────────────────────────────
    KELLY_FRACCION: float = 0.5               # [MODELO] c en c·f*; ½ Kelly por omisión
    KELLY_FRACCION_REDUCIDA: float = 0.25     # se usa cuando se activa la regla de corte
    USAR_TOPE_KELLY_ACTIVO: bool = True       # w_i ≤ c·f*_i
    USAR_EXPOSICION_KELLY: bool = True        # Σw ≤ c·f*_portafolio
    PERMITIR_EFECTIVO: bool = True            # [MANDATO] el remanente va a CETES; si False, Σw = 1
    EXPOSICION_MIN: float = 0.0               # [MANDATO] exposición mínima a renta variable

    # ── Alpha 2: Volatilidad objetivo (EWMA) ────────────────────────────
    USAR_VOL_OBJETIVO: bool = True
    VOL_OBJETIVO: float = 0.20                # [MANDATO] volatilidad anual objetivo del portafolio
    EWMA_LAMBDA: float = 0.94                 # RiskMetrics diario

    # ── Alpha 3: CVaR (Expected Shortfall) ──────────────────────────────
    USAR_CVAR: bool = True
    CVAR_MAX: float = 0.035                   # [MANDATO] CVaR 95% a 1 día máximo (pérdida, positivo)

    # ── Regla de corte (UnRule, Finding Alphas cap. 3) ──────────────────
    REGLA_CORTE: bool = True
    DD_CORTE: float = 0.20                    # [MANDATO] si el drawdown realizado supera esto → Kelly reducido
    DD_REARME: float = 0.10                   # se regresa a la fracción normal cuando el DD vuelve a este nivel

    # ── Límites por grupo (concentración temática) ──────────────────────
    GRUPOS: dict = field(default_factory=lambda: {
        "Automatización JP": (["6861-JP", "6506-JP", "6954-JP"], 0.25),
        "Semis / IA": (["SIVE-SE", "005930-KR", "ASMLN-MX", "9984-JP", "2330-TW"], 0.50),
    })

    # ── Fitness v2 (alphas 4 y 5: Ulcer/Martin y ratio de diversificación) ──
    EXP_SORTINO: float = 1 / 3
    EXP_CALMAR: float = 1 / 6
    EXP_MARTIN: float = 1 / 6                 # Ulcer Performance Index: usa toda la trayectoria de caídas
    EXP_OMEGA: float = 1 / 3
    EXP_DIVERSIFICACION: float = 0.25         # multiplicador DR^a; 0 lo apaga
    OMEGA_FRECUENCIA: Optional[str] = "W-FRI" # None = diaria (como el original)
    RATIO_TOPE: float = 10.0                  # evita que un componente explote en ventanas cortas

    # ── Optimizador ─────────────────────────────────────────────────────
    N_MUESTRAS: int = 3000
    N_SEMILLAS_SLSQP: int = 4
    MAXITER_SLSQP: int = 150
    PENALIZACION_ROTACION: float = 0.10       # [MODELO] κ: puntos de log-Fitness por unidad de rotación
    SEMILLA: int = 42

    # ── Backtest ────────────────────────────────────────────────────────
    FRECUENCIA_REBALANCEO: str = "M"
    RETRASO_DIAS: int = 1                     # pesos decididos al cierre t empiezan a rendir en t+1+RETRASO
    COMISION: float = 0.0020                  # [DATO] comisión del intermediario por operación (antes de IVA)
    IVA_COMISION: float = 0.16                # IVA sobre la comisión (se registra por separado)
    SPREAD_SLIPPAGE: float = 0.0005           # [DATO] spread + deslizamiento por operación
    COSTOS_POR_ACTIVO: dict = field(default_factory=dict)  # {ticker: costo total por operación} si difiere
    PROPORCION_IS: float = 0.75               # división IS/OOS estática (plan de negocio del taller)

    # ── Validación ──────────────────────────────────────────────────────
    N_BOOTSTRAP: int = 1000
    BLOQUE_BOOTSTRAP: int = 20

    # ── Réplica del original (§9 del notebook) ──────────────────────────
    N_ARRANQUES: int = 30
    N_FRONTERA: int = 60
    N_MONTECARLO: int = 25_000

    def con(self, **cambios) -> "Config":
        """Copia de la configuración con los cambios indicados (la original no se modifica)."""
        return replace(self, **cambios)

    def costo_unitario(self, ticker: str) -> float:
        """Costo total por unidad operada (una dirección): comisión + IVA de la comisión + spread."""
        if ticker in self.COSTOS_POR_ACTIVO:
            return float(self.COSTOS_POR_ACTIVO[ticker])
        return self.COMISION * (1 + self.IVA_COMISION) + self.SPREAD_SLIPPAGE

    def como_dict(self) -> dict:
        return asdict(self)
