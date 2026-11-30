/**
 * Aritmética de portafolio para el borde (Cloudflare Workers).
 *
 * Por qué esto vive en TypeScript y no en Python
 * ----------------------------------------------
 * La *decisión* del modelo (indicadores, ML, Kelly, SLSQP, walk-forward) se
 * calcula una vez en el notebook y viaja en `modelo_portafolio.json`. Lo que
 * queda aquí es aritmética sobre esa decisión: σ = √(wᵀΣw), composición de
 * rendimientos, percentiles. Son operaciones exactas, no aproximaciones, y
 * corren en microsegundos en el borde. Así cualquier visitante puede mover los
 * pesos y ver el resultado al instante, sin un servidor de Python detrás.
 *
 * Las fórmulas son las mismas que en `opt_portafolio/metricas.py`, a propósito:
 * la API y el notebook tienen que dar el mismo número para los mismos pesos, y
 * hay una prueba de consistencia que lo verifica (`scripts/verificar_api.py`).
 */

export interface ActivoArtefacto {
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

export interface PerfilArtefacto {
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

export interface Artefacto {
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
    [k: string]: unknown;
  };
  activos: ActivoArtefacto[];
  tickers: string[];
  sigma: number[][];
  correlacion: number[][];
  mu_exceso: number[];
  vol_activos: number[];
  rendimientos: { fechas: string[]; matriz: number[][]; nota: string };
  perfiles: PerfilArtefacto[];
  frontera: { ret: number; vol: number; pesos: number[] }[];
  backtest: {
    fechas: string[];
    series: Record<string, number[]>;
    metricas: Record<string, Record<string, number | null>>;
    base: number;
    nota: string;
  };
  ml: Record<string, any>;
  indicadores: { catalogo: { clave: string; familia: string; descripcion: string }[]; n: number };
  grupos: { nombre: string; tickers: string[]; tope: number }[];
}

/* ───────────────────────── Álgebra básica ───────────────────────── */

/** σ_p = √(wᵀΣw), anualizada porque Σ ya viene anualizada del notebook. */
export function volPortafolio(w: number[], sigma: number[][]): number {
  let acc = 0;
  for (let i = 0; i < w.length; i++) {
    if (w[i] === 0) continue;
    let fila = 0;
    for (let j = 0; j < w.length; j++) fila += sigma[i][j] * w[j];
    acc += w[i] * fila;
  }
  return Math.sqrt(Math.max(acc, 0));
}

/**
 * Rendimiento anual esperado (aritmético) del portafolio completo.
 * El capital no invertido (1 − Σw) gana la tasa libre de riesgo, así que
 * μ_total = rf + wᵀ(μ − rf). Omitir el término de efectivo subestimaría el
 * rendimiento de los perfiles conservadores, que es justo donde más pesa.
 */
export function rendEsperado(w: number[], muExceso: number[], rf: number): number {
  let exceso = 0;
  for (let i = 0; i < w.length; i++) exceso += w[i] * (muExceso[i] ?? 0);
  return rf + exceso;
}

/** Contribución de cada activo al riesgo total: RC_i = w_i(Σw)_i / σ_p, normalizada. */
export function contribucionRiesgo(w: number[], sigma: number[][]): number[] {
  const sp = volPortafolio(w, sigma);
  if (sp <= 0) return w.map(() => 0);
  const rc = w.map((wi, i) => {
    let fila = 0;
    for (let j = 0; j < w.length; j++) fila += sigma[i][j] * w[j];
    return (wi * fila) / sp;
  });
  const total = rc.reduce((a, b) => a + b, 0);
  return total === 0 ? rc : rc.map((v) => v / total);
}

/** Ratio de diversificación de Choueifaty: Σwᵢσᵢ / σ_p ≥ 1. */
export function ratioDiversificacion(w: number[], sigma: number[][], volActivos: number[]): number {
  const sp = volPortafolio(w, sigma);
  if (sp <= 0) return 1;
  let num = 0;
  for (let i = 0; i < w.length; i++) num += w[i] * volActivos[i];
  return num / sp;
}

/** Índice de Herfindahl de la parte invertida y su equivalente en número de activos. */
export function concentracion(w: number[]): { hhi: number; nEfectivo: number } {
  const s = w.reduce((a, b) => a + b, 0);
  if (s <= 0) return { hhi: NaN, nEfectivo: NaN };
  const hhi = w.reduce((a, b) => a + (b / s) ** 2, 0);
  return { hhi, nEfectivo: 1 / hhi };
}

/* ─────────────── Serie histórica con pesos constantes ─────────────── */

/**
 * Rendimientos diarios que habría tenido el portafolio con estos pesos fijos,
 * con el remanente en CETES. No es el backtest del modelo (ese re-optimiza cada
 * mes y está precalculado); es la lectura de "qué habría pasado con ESTA mezcla".
 */
export function rendimientosPortafolio(
  w: number[],
  matriz: number[][],
  rfDiaria: number
): number[] {
  const efectivo = 1 - w.reduce((a, b) => a + b, 0);
  const salida = new Array<number>(matriz.length);
  for (let t = 0; t < matriz.length; t++) {
    const fila = matriz[t];
    let r = 0;
    for (let i = 0; i < w.length; i++) r += w[i] * (fila[i] ?? 0);
    salida[t] = r + efectivo * rfDiaria;
  }
  return salida;
}

export function valorAcumulado(r: number[], inicial = 1): number[] {
  const out = new Array<number>(r.length + 1);
  out[0] = inicial;
  for (let t = 0; t < r.length; t++) out[t + 1] = out[t] * (1 + r[t]);
  return out;
}

/* ─────────────────────────── Métricas ─────────────────────────────── */

export interface Metricas {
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
}

function percentil(ordenado: number[], p: number): number {
  if (ordenado.length === 0) return NaN;
  const i = (ordenado.length - 1) * p;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return lo === hi ? ordenado[lo] : ordenado[lo] + (ordenado[hi] - ordenado[lo]) * (i - lo);
}

/**
 * Las mismas métricas que reporta el notebook, calculadas sobre la serie diaria.
 * `fitness` es la v1 (∛(Sortino·Calmar·Omega) con el signo del exceso), que es la
 * que se usa para EVALUAR; la v2 ponderada se usa para optimizar y requiere Σ.
 */
export function metricas(r: number[], rf: number, fa: number): Metricas {
  const T = r.length;
  const rfD = Math.pow(1 + rf, 1 / fa) - 1;
  const anios = T / fa;

  let acum = 1;
  let suma = 0;
  for (const x of r) {
    acum *= 1 + x;
    suma += x;
  }
  const cagr = Math.pow(acum, 1 / anios) - 1;
  const media = suma / T;

  let sq = 0;
  let abajo = 0;
  let ganancias = 0;
  let perdidas = 0;
  let positivos = 0;
  let mejor = -Infinity;
  let peor = Infinity;
  for (const x of r) {
    sq += (x - media) ** 2;
    const ex = x - rfD;
    if (ex < 0) abajo += ex * ex;
    if (ex > 0) ganancias += ex;
    else perdidas += -ex;
    if (x > 0) positivos++;
    if (x > mejor) mejor = x;
    if (x < peor) peor = x;
  }
  const vol = Math.sqrt(sq / (T - 1)) * Math.sqrt(fa);
  const desvBaja = Math.sqrt(abajo / T) * Math.sqrt(fa);

  // Drawdown sobre la trayectoria, incluyendo el punto inicial
  let pico = 1;
  let valor = 1;
  let maxDD = 0;
  for (const x of r) {
    valor *= 1 + x;
    if (valor > pico) pico = valor;
    const dd = valor / pico - 1;
    if (dd < maxDD) maxDD = dd;
  }

  const ordenado = [...r].sort((a, b) => a - b);
  const corte = percentil(ordenado, 0.05);
  const cola = ordenado.filter((x) => x <= corte);
  const cvar = cola.length ? -(cola.reduce((a, b) => a + b, 0) / cola.length) : NaN;

  const exceso = cagr - rf;
  const sortino = desvBaja > 0 ? exceso / desvBaja : NaN;
  const calmar = maxDD < 0 ? exceso / Math.abs(maxDD) : NaN;
  const omega = perdidas > 0 ? ganancias / perdidas : NaN;
  const fitness =
    Number.isFinite(sortino) && Number.isFinite(calmar) && Number.isFinite(omega)
      ? Math.sign(exceso) * Math.cbrt(Math.abs(sortino) * Math.abs(calmar) * omega)
      : NaN;

  return {
    cagr,
    vol,
    sharpe: vol > 0 ? exceso / vol : NaN,
    sortino,
    calmar,
    omega,
    maxDD,
    var95: -corte,
    cvar95: cvar,
    fitness,
    mejorDia: mejor,
    peorDia: peor,
    diasPositivos: positivos / T,
  };
}

/* ───────────────────────── Proyección ──────────────────────────── */

export interface Proyeccion {
  anios: number;
  monto: number;
  esperado: number;
  mediana: number;
  percentiles: { p: number; valor: number }[];
  probPerdida: number;
  rendEsperadoAnual: number;
  volAnual: number;
}

/** Normal estándar inversa (Acklam): precisa a ~1e-9, suficiente para percentiles. */
function probitInv(p: number): number {
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
             1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
             6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
             -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996,
             3.754408661907416];
  const pl = 0.02425;
  if (p < pl) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > 1 - pl) return -probitInv(1 - p);
  const q = p - 0.5;
  const r = q * q;
  return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
         (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

/**
 * Proyección lognormal del capital.
 *
 * El capital compuesto no es normal: es (aproximadamente) lognormal, porque es un
 * producto de rendimientos. Modelar el monto final como normal daría
 * probabilidad positiva a perder más del 100%, lo cual es falso sin apalancamiento.
 *
 * Con μ aritmética y σ anuales, la deriva logarítmica es g = ln(1+μ) − ½σ̃², con
 * σ̃ = σ/(1+μ) la volatilidad en escala logarítmica. El término −½σ̃² es el
 * *arrastre de la volatilidad*: la razón por la que dos portafolios con la misma
 * μ pero distinta σ NO terminan en el mismo lugar, y la razón de ser de Kelly.
 */
export function proyeccionLognormal(
  monto: number,
  mu: number,
  sigma: number,
  anios: number,
  percentilesPedidos: number[] = [0.05, 0.25, 0.5, 0.75, 0.95]
): Proyeccion {
  const sTilde = sigma / (1 + mu);
  const g = Math.log(1 + mu) - 0.5 * sTilde * sTilde;
  const m = g * anios;
  const s = sTilde * Math.sqrt(anios);

  const percentiles = percentilesPedidos.map((p) => ({
    p,
    valor: monto * Math.exp(m + s * probitInv(p)),
  }));
  // P(capital final < monto inicial) = Φ(−m/s)
  const z = s > 0 ? -m / s : 0;
  const probPerdida = s > 0 ? normalCdf(z) : mu < 0 ? 1 : 0;

  return {
    anios,
    monto,
    esperado: monto * Math.pow(1 + mu, anios),
    mediana: monto * Math.exp(m),
    percentiles,
    probPerdida,
    rendEsperadoAnual: mu,
    volAnual: sigma,
  };
}

function normalCdf(x: number): number {
  // Zelen & Severo (1964), |error| < 7.5e-8
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const poly =
    t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const phi = Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI);
  const p = 1 - phi * poly;
  return x >= 0 ? p : 1 - p;
}

/* ─────────────── Simulación por bloques (bootstrap) ─────────────── */

/** Generador reproducible (mulberry32): la misma semilla da la misma simulación. */
function rng(semilla: number): () => number {
  let a = semilla >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Simulacion {
  anios: number;
  nSimulaciones: number;
  percentiles: number[];
  /** Una fila por percentil pedido; cada fila es la trayectoria del capital. */
  trayectorias: number[][];
  finales: { p: number; valor: number }[];
  probPerdida: number;
  peorCaidaMediana: number;
  metodo: string;
}

/**
 * Bootstrap estacionario por bloques sobre los rendimientos históricos DEL
 * PORTAFOLIO, recentrado en el rendimiento esperado del modelo.
 *
 * Por qué por bloques y no día a día: remuestrear días sueltos destruye el
 * agrupamiento de volatilidad (las caídas vienen en racimos) y produce
 * trayectorias demasiado benignas. Con bloques de ~20 días se conserva esa
 * estructura. Es el mismo procedimiento que usa `validacion.bootstrap_vs` en
 * Python, para que la cifra de la interfaz y la del reporte sean comparables.
 *
 * Y por qué RECENTRAR, que es la decisión importante de esta función: el periodo
 * histórico disponible fue un mercado alcista excepcional —uno de los activos se
 * multiplicó por trece en cinco años— con un rendimiento compuesto cercano al
 * 26% anual para una mezcla equilibrada. Remuestrear esa historia tal cual
 * equivale a proyectar que el futuro repetirá el mejor tramo del pasado, y
 * produciría una cifra alta y no creíble: para un horizonte de cinco años daba
 * casi el doble que la proyección analítica del propio modelo.
 *
 * La práctica correcta es separar forma de posición: la historia aporta la
 * FORMA de la distribución (volatilidad, asimetría, colas gruesas, racimos de
 * volatilidad) y el modelo aporta la POSICIÓN (el rendimiento esperado, que sale
 * del prior de Sharpe constante más la inclinación del aprendizaje). Para eso se
 * resta la media histórica y se suma la deriva objetivo:
 *
 *     r_ajustado[t] = r_histórico[t] − media(r_histórico) + deriva_objetivo
 *
 * El desplazamiento no toca ningún momento de orden superior: la desviación
 * estándar, el sesgo y la curtosis quedan intactos. Lo único que cambia es el
 * centro, y queda en el valor que el modelo puede defender.
 */
export function simularBootstrap(
  rendsPortafolio: number[],
  monto: number,
  anios: number,
  fa: number,
  nSim = 2000,
  bloque = 20,
  semilla = 42,
  percentilesPedidos: number[] = [0.05, 0.25, 0.5, 0.75, 0.95],
  /** Rendimiento anual esperado del modelo. Si se omite, se usa la historia tal cual. */
  rendEsperadoAnual?: number
): Simulacion {
  const T = rendsPortafolio.length;

  if (rendEsperadoAnual != null && Number.isFinite(rendEsperadoAnual)) {
    // Deriva diaria equivalente, por composición, no por división.
    const derivaObjetivo = Math.pow(1 + rendEsperadoAnual, 1 / fa) - 1;
    let suma = 0;
    for (const x of rendsPortafolio) suma += x;
    const ajuste = derivaObjetivo - suma / T;
    rendsPortafolio = rendsPortafolio.map((x) => x + ajuste);
  }
  const pasos = Math.max(1, Math.round(anios * fa));
  const aleatorio = rng(semilla);
  const p = 1 / bloque;

  // Se guarda una muestra de trayectorias para dibujar, y todos los valores
  // finales y caídas para los percentiles.
  const finales = new Float64Array(nSim);
  const caidas = new Float64Array(nSim);
  const guardadas: number[][] = [];
  const nGuardar = Math.min(nSim, 240);

  for (let s = 0; s < nSim; s++) {
    let valor = monto;
    let pico = monto;
    let peor = 0;
    let idx = Math.floor(aleatorio() * T);
    const camino = s < nGuardar ? new Array<number>(pasos + 1) : null;
    if (camino) camino[0] = monto;

    for (let t = 0; t < pasos; t++) {
      idx = aleatorio() < p ? Math.floor(aleatorio() * T) : (idx + 1) % T;
      valor *= 1 + rendsPortafolio[idx];
      if (valor > pico) pico = valor;
      const dd = valor / pico - 1;
      if (dd < peor) peor = dd;
      if (camino) camino[t + 1] = valor;
    }
    finales[s] = valor;
    caidas[s] = peor;
    if (camino) guardadas.push(camino);
  }

  const ordenFinal = Array.from(finales).sort((a, b) => a - b);
  const ordenCaida = Array.from(caidas).sort((a, b) => a - b);

  // Las trayectorias que se dibujan son los percentiles POR PASO, no caminos
  // individuales: un camino suelto es anecdótico, la banda por paso es la
  // distribución. Se recalcula por columna.
  const trayectorias = percentilesPedidos.map(() => new Array<number>(pasos + 1));
  const columna = new Array<number>(guardadas.length);
  for (let t = 0; t <= pasos; t++) {
    for (let k = 0; k < guardadas.length; k++) columna[k] = guardadas[k][t];
    columna.sort((a, b) => a - b);
    percentilesPedidos.forEach((pp, j) => {
      trayectorias[j][t] = percentil(columna, pp);
    });
  }

  return {
    anios,
    nSimulaciones: nSim,
    percentiles: percentilesPedidos,
    trayectorias,
    finales: percentilesPedidos.map((pp) => ({ p: pp, valor: percentil(ordenFinal, pp) })),
    probPerdida: ordenFinal.filter((v) => v < monto).length / nSim,
    peorCaidaMediana: percentil(ordenCaida, 0.5),
    metodo:
      `Bootstrap estacionario por bloques de ${bloque} días sobre ${T} rendimientos ` +
      `históricos${rendEsperadoAnual != null ? ", recentrados en el rendimiento esperado del modelo" : ""}`,
  };
}

/* ───────────────── Interpolación por nivel de riesgo ───────────────── */

/**
 * Pesos para un nivel de riesgo continuo entre dos perfiles consecutivos.
 *
 * El deslizador de la interfaz es continuo, pero sólo cinco portafolios están
 * optimizados de verdad. Entre dos de ellos se interpola linealmente. La mezcla
 * de dos carteras factibles sigue cumpliendo los topes por activo y por grupo
 * (todas esas restricciones son convexas), así que el resultado es admisible,
 * aunque no sea exactamente el óptimo de ese nivel intermedio. La interfaz lo
 * dice cuando el nivel no cae sobre un perfil optimizado.
 */
export function interpolarPerfil(
  perfiles: PerfilArtefacto[],
  nivel: number
): { pesos: number[]; exacto: boolean; entre: [string, string]; peso: number } {
  const n = perfiles.length;
  const x = Math.max(0, Math.min(1, nivel)) * (n - 1);
  const i = Math.floor(x);
  const frac = x - i;
  if (frac < 1e-9 || i >= n - 1) {
    const j = Math.min(i, n - 1);
    return { pesos: [...perfiles[j].pesos], exacto: true, entre: [perfiles[j].id, perfiles[j].id], peso: 0 };
  }
  const a = perfiles[i].pesos;
  const b = perfiles[i + 1].pesos;
  return {
    pesos: a.map((v, k) => v * (1 - frac) + b[k] * frac),
    exacto: false,
    entre: [perfiles[i].id, perfiles[i + 1].id],
    peso: frac,
  };
}

/* ───────────────────────── Validaciones ───────────────────────── */

export function validarPesos(
  pesos: unknown,
  n: number
): { ok: true; pesos: number[] } | { ok: false; error: string } {
  if (!Array.isArray(pesos)) return { ok: false, error: "`pesos` debe ser una lista de números." };
  if (pesos.length !== n)
    return { ok: false, error: `Se esperaban ${n} pesos, uno por activo; llegaron ${pesos.length}.` };
  const limpios: number[] = [];
  for (const v of pesos) {
    const x = typeof v === "number" ? v : Number(v);
    if (!Number.isFinite(x)) return { ok: false, error: "Hay pesos que no son números finitos." };
    if (x < 0) return { ok: false, error: "No se admiten pesos negativos: el mandato no permite ventas en corto." };
    limpios.push(x);
  }
  const suma = limpios.reduce((a, b) => a + b, 0);
  if (suma > 1 + 1e-6)
    return { ok: false, error: `Los pesos suman ${(suma * 100).toFixed(1)}%. Sin apalancamiento no pueden pasar de 100%.` };
  return { ok: true, pesos: limpios };
}

export function numeroEn(
  v: unknown,
  min: number,
  max: number,
  porOmision: number
): number {
  const x = typeof v === "number" ? v : Number(v);
  if (!Number.isFinite(x)) return porOmision;
  return Math.max(min, Math.min(max, x));
}
