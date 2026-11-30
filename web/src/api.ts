/**
 * Cliente de la API y tipos compartidos con el Worker.
 *
 * Los tipos se escriben a mano en vez de generarse del JSON porque el artefacto
 * lo produce Python: tenerlos explícitos documenta el contrato entre el notebook
 * y la interfaz, y cualquier cambio en el artefacto rompe la compilación aquí,
 * que es donde conviene que se note.
 */

export interface Activo {
  ticker: string;
  nombre: string;
  pais: string;
  sector: string;
  industria: string;
  moneda: string;
  precio: number | null;
  cagr: number | null;
  vol: number | null;
  sharpe: number | null;
  sortino: number | null;
  calmar: number | null;
  omega: number | null;
  fitness: number | null;
  max_dd: number | null;
  var95: number | null;
  cvar95: number | null;
  mu_exceso: number | null;
  kelly_f: number | null;
  indicadores: Record<string, number | null>;
}

export interface Perfil {
  id: string;
  nombre: string;
  descripcion: string;
  perfil_inversionista: string;
  vol_objetivo: number;
  kelly_fraccion: number;
  cvar_max: number;
  w_max: number;
  pesos: number[];
  exposicion: number;
  efectivo: number;
  restriccion_activa: string;
  metricas: Record<string, number | null>;
}

export interface Modelo {
  meta: {
    version_artefacto: string;
    generado_utc: string;
    moneda: string;
    capital_base: number;
    tasa_libre: number;
    tasa_libre_fuente: string;
    fecha_inicio: string;
    fecha_fin: string;
    n_observaciones: number;
    factor_anual: number;
    anios: number;
    n_activos: number;
    excluidos: string[];
    avisos: string[];
    limitaciones: string[];
    w_min: number;
    nivel_var: number;
    costo_operacion: number;
  };
  activos: Activo[];
  tickers: string[];
  sigma: number[][];
  correlacion: number[][];
  mu_exceso: number[];
  vol_activos: number[];
  rendimientos: { fechas: string[]; matriz: number[][]; nota: string };
  perfiles: Perfil[];
  frontera: { ret: number; vol: number; pesos: number[] }[];
  backtest: {
    fechas: string[];
    series: Record<string, number[]>;
    metricas: Record<string, Record<string, number | null>>;
    base: number;
    nota: string;
  };
  ml: {
    modelo: string;
    horizonte_dias: number;
    n_variables: number;
    variables: string[];
    ic: Record<string, number | null>;
    ic_serie: { fecha: string; ic: number | null }[];
    ic_usado: { fecha: string; ic: number | null }[];
    importancias: { variable: string; familia: string; descripcion: string; peso: number }[];
    terciles: Record<string, number | null>;
    regimen: Record<string, number | null>;
    prob_caida: { fecha: string; p: number | null; multiplicador: number | null }[];
    senal_actual: { ticker: string; z: number | null }[];
  };
  indicadores: { catalogo: { clave: string; familia: string; descripcion: string }[]; n: number };
  grupos: { nombre: string; tickers: string[]; tope: number }[];
  extras?: {
    riesgo_igualado?: {
      volatilidad_referencia: number;
      filas: {
        estrategia: string;
        cagr: number;
        vol: number;
        factor_k: number;
        cagr_igualado: number;
        ventaja: number;
      }[];
    };
    deflated_sharpe?: Record<string, number | string>;
    no_anticipacion?: { motor: boolean; capa_ml: boolean };
    estrategia_principal?: string;
  };
}

export interface Posicion {
  ticker: string;
  nombre: string;
  sector: string;
  pais: string;
  peso: number;
  monto: number;
  vol: number;
  mu_exceso: number;
  contrib_riesgo: number;
  razon_riesgo_peso: number | null;
}

export interface Analisis {
  monto: number;
  moneda: string;
  anios: number;
  exposicion: number;
  efectivo: number;
  monto_invertido: number;
  monto_efectivo: number;
  tasa_libre: number;
  ex_ante: {
    rend_esperado: number;
    vol: number;
    sharpe: number | null;
    dr: number;
    hhi: number;
    n_efectivo: number;
  };
  historico: {
    cagr: number;
    vol: number;
    sharpe: number;
    sortino: number;
    calmar: number;
    omega: number;
    maxDD: number;
    var95: number;
    cvar95: number;
    fitness: number;
    mejorDia: number;
    peorDia: number;
    diasPositivos: number;
  };
  proyeccion: {
    anios: number;
    monto: number;
    esperado: number;
    mediana: number;
    percentiles: { p: number; valor: number }[];
    probPerdida: number;
    rendEsperadoAnual: number;
    volAnual: number;
  };
  ganancia_esperada: number;
  posiciones: Posicion[];
  por_sector: Record<string, number>;
  grupos: { nombre: string; tope: number; actual: number }[];
  origen: string;
  nota?: string;
}

export interface Simulacion {
  anios: number;
  nSimulaciones: number;
  percentiles: number[];
  trayectorias: number[][];
  finales: { p: number; valor: number }[];
  probPerdida: number;
  peorCaidaMediana: number;
  metodo: string;
  origen: string;
  moneda: string;
  lognormal: Analisis["proyeccion"];
}

/* ───────────────────────────── Llamadas ───────────────────────────── */

const BASE = "/api";

async function pedir<T>(ruta: string, cuerpo?: unknown): Promise<T> {
  const respuesta = await fetch(`${BASE}${ruta}`, {
    method: cuerpo ? "POST" : "GET",
    headers: cuerpo ? { "content-type": "application/json" } : undefined,
    body: cuerpo ? JSON.stringify(cuerpo) : undefined,
  });
  if (!respuesta.ok) {
    let detalle = `La API respondió ${respuesta.status}`;
    try {
      const d = (await respuesta.json()) as { error?: string };
      if (d.error) detalle = d.error;
    } catch {
      /* el cuerpo no era JSON; se queda el mensaje genérico */
    }
    throw new Error(detalle);
  }
  return (await respuesta.json()) as T;
}

export const api = {
  modelo: () => pedir<Modelo>("/modelo"),
  portafolio: (datos: {
    pesos?: number[];
    perfil_id?: string;
    nivel_riesgo?: number;
    monto: number;
    anios: number;
  }) => pedir<Analisis>("/portafolio", datos),
  simular: (datos: {
    pesos?: number[];
    perfil_id?: string;
    nivel_riesgo?: number;
    monto: number;
    anios: number;
    n_simulaciones?: number;
  }) => pedir<Simulacion>("/simular", datos),
};
