/**
 * API del optimizador en Cloudflare Workers.
 *
 * Diseño
 * ------
 * El modelo entrenado viaja como JSON importado al bundle, así que cada petición
 * se resuelve en memoria sin red ni base de datos: la latencia es la del borde
 * (unos milisegundos) y el costo por visita es cero. No hay estado entre
 * peticiones, lo que hace la API trivialmente escalable para una demo pública.
 *
 * Rutas
 *   GET  /api/salud          estado y versión del artefacto
 *   GET  /api/modelo         artefacto completo (lo que consume la interfaz)
 *   GET  /api/activos        ficha de cada activo con sus indicadores
 *   GET  /api/perfiles       perfiles de riesgo precalculados
 *   GET  /api/ml             diagnóstico del modelo de aprendizaje
 *   POST /api/portafolio     analiza unos pesos o un perfil con un monto y horizonte
 *   POST /api/simular        bootstrap por bloques de la trayectoria del capital
 *
 * Todo lo demás se sirve como archivo estático (la aplicación de React).
 */

import artefactoJson from "../../artefactos/modelo_portafolio.json";
import {
  Artefacto,
  concentracion,
  contribucionRiesgo,
  interpolarPerfil,
  metricas,
  numeroEn,
  proyeccionLognormal,
  ratioDiversificacion,
  rendEsperado,
  rendimientosPortafolio,
  simularBootstrap,
  validarPesos,
  volPortafolio,
} from "./portafolio";

const artefacto = artefactoJson as unknown as Artefacto;

interface Env {
  ASSETS: { fetch: (req: Request) => Promise<Response> };
}

const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, POST, OPTIONS",
  "access-control-allow-headers": "content-type",
};

function json(data: unknown, status = 200, cacheSegundos = 0): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      ...CORS,
      ...(cacheSegundos
        ? { "cache-control": `public, max-age=${cacheSegundos}` }
        : { "cache-control": "no-store" }),
    },
  });
}

function error(mensaje: string, status = 400): Response {
  return json({ error: mensaje }, status);
}

async function cuerpo(req: Request): Promise<Record<string, unknown>> {
  try {
    const d = await req.json();
    return d && typeof d === "object" ? (d as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

/* ────────────────── Resolución de pesos ────────────────── */

function resolverPesos(
  datos: Record<string, unknown>
): { pesos: number[]; origen: string; nota?: string } | { error: string } {
  const n = artefacto.tickers.length;

  if (Array.isArray(datos.pesos)) {
    const v = validarPesos(datos.pesos, n);
    if (!v.ok) return { error: v.error };
    return { pesos: v.pesos, origen: "pesos propios" };
  }

  if (typeof datos.nivel_riesgo === "number") {
    const r = interpolarPerfil(artefacto.perfiles, datos.nivel_riesgo);
    return {
      pesos: r.pesos,
      origen: r.exacto ? `perfil ${r.entre[0]}` : `entre ${r.entre[0]} y ${r.entre[1]}`,
      nota: r.exacto
        ? undefined
        : "Nivel intermedio: los pesos son la mezcla de los dos perfiles optimizados vecinos, " +
          "no una optimización propia de este nivel.",
    };
  }

  const id = typeof datos.perfil_id === "string" ? datos.perfil_id : "balanceado";
  const p = artefacto.perfiles.find((x) => x.id === id);
  if (!p)
    return {
      error: `Perfil '${id}' no existe. Disponibles: ${artefacto.perfiles.map((x) => x.id).join(", ")}.`,
    };
  return { pesos: [...p.pesos], origen: `perfil ${p.id}` };
}

/* ────────────────── Análisis de un portafolio ────────────────── */

function analizar(pesos: number[], monto: number, anios: number) {
  const { meta, sigma, mu_exceso, vol_activos, tickers, rendimientos } = artefacto;
  const rf = meta.tasa_libre;
  const fa = meta.factor_anual;
  const rfD = Math.pow(1 + rf, 1 / fa) - 1;

  const exposicion = pesos.reduce((a, b) => a + b, 0);
  const vol = volPortafolio(pesos, sigma);
  const mu = rendEsperado(pesos, mu_exceso, rf);

  const rp = rendimientosPortafolio(pesos, rendimientos.matriz, rfD);
  const hist = metricas(rp, rf, fa);
  const proy = proyeccionLognormal(monto, mu, vol, anios);
  const rc = contribucionRiesgo(pesos, sigma);
  const conc = concentracion(pesos);

  const posiciones = tickers
    .map((t, i) => ({
      ticker: t,
      nombre: artefacto.activos[i].nombre,
      sector: artefacto.activos[i].sector,
      pais: artefacto.activos[i].pais,
      peso: pesos[i],
      monto: pesos[i] * monto,
      vol: vol_activos[i],
      mu_exceso: mu_exceso[i],
      contrib_riesgo: rc[i],
      // Un peso puede ser mayor que su cuota de riesgo (diversificador) o menor
      // (concentrador de riesgo). La razón lo resume en un número.
      razon_riesgo_peso: pesos[i] > 1e-9 ? rc[i] / pesos[i] : null,
    }))
    .sort((a, b) => b.peso - a.peso);

  const porSector: Record<string, number> = {};
  posiciones.forEach((p) => {
    porSector[p.sector] = (porSector[p.sector] ?? 0) + p.peso;
  });

  return {
    monto,
    moneda: meta.moneda,
    anios,
    exposicion,
    efectivo: 1 - exposicion,
    monto_invertido: exposicion * monto,
    monto_efectivo: (1 - exposicion) * monto,
    tasa_libre: rf,
    ex_ante: {
      rend_esperado: mu,
      vol: vol,
      sharpe: vol > 0 ? (mu - rf) / vol : null,
      dr: ratioDiversificacion(pesos, sigma, vol_activos),
      hhi: conc.hhi,
      n_efectivo: conc.nEfectivo,
    },
    historico: hist,
    proyeccion: proy,
    ganancia_esperada: proy.esperado - monto,
    posiciones,
    por_sector: porSector,
    grupos: artefacto.grupos.map((g) => ({
      nombre: g.nombre,
      tope: g.tope,
      actual: g.tickers.reduce((a, t) => a + (pesos[tickers.indexOf(t)] ?? 0), 0),
    })),
  };
}

/* ────────────────── Enrutador ────────────────── */

async function api(req: Request, url: URL): Promise<Response> {
  const ruta = url.pathname.replace(/\/+$/, "") || "/api";

  if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });

  if (ruta === "/api/salud" || ruta === "/api") {
    return json({
      estado: "ok",
      version_artefacto: artefacto.meta.version_artefacto,
      generado_utc: artefacto.meta.generado_utc,
      activos: artefacto.meta.n_activos,
      ventana: `${artefacto.meta.fecha_inicio} → ${artefacto.meta.fecha_fin}`,
      perfiles: artefacto.perfiles.map((p) => p.id),
      rutas: [
        "GET /api/modelo",
        "GET /api/activos",
        "GET /api/perfiles",
        "GET /api/ml",
        "POST /api/portafolio",
        "POST /api/simular",
      ],
    });
  }

  if (ruta === "/api/modelo" && req.method === "GET") {
    // El artefacto es inmutable por despliegue: se puede cachear agresivamente.
    return json(artefacto, 200, 86400);
  }

  if (ruta === "/api/activos" && req.method === "GET") {
    return json(
      { meta: artefacto.meta, activos: artefacto.activos, catalogo: artefacto.indicadores.catalogo },
      200,
      86400
    );
  }

  if (ruta === "/api/perfiles" && req.method === "GET") {
    return json({ perfiles: artefacto.perfiles, tickers: artefacto.tickers }, 200, 86400);
  }

  if (ruta === "/api/ml" && req.method === "GET") {
    return json(artefacto.ml, 200, 86400);
  }

  if (ruta === "/api/portafolio") {
    if (req.method !== "POST") return error("Usa POST con un cuerpo JSON.", 405);
    const datos = await cuerpo(req);
    const r = resolverPesos(datos);
    if ("error" in r) return error(r.error);
    const monto = numeroEn(datos.monto, 1_000, 1_000_000_000, artefacto.meta.capital_base);
    const anios = numeroEn(datos.anios, 0.25, 30, 5);
    return json({ ...analizar(r.pesos, monto, anios), origen: r.origen, nota: r.nota });
  }

  if (ruta === "/api/simular") {
    if (req.method !== "POST") return error("Usa POST con un cuerpo JSON.", 405);
    const datos = await cuerpo(req);
    const r = resolverPesos(datos);
    if ("error" in r) return error(r.error);
    const monto = numeroEn(datos.monto, 1_000, 1_000_000_000, artefacto.meta.capital_base);
    const anios = numeroEn(datos.anios, 0.25, 30, 5);
    const nSim = Math.round(numeroEn(datos.n_simulaciones, 200, 5_000, 2_000));
    const fa = artefacto.meta.factor_anual;
    const rfD = Math.pow(1 + artefacto.meta.tasa_libre, 1 / fa) - 1;
    const rp = rendimientosPortafolio(r.pesos, artefacto.rendimientos.matriz, rfD);
    const vol = volPortafolio(r.pesos, artefacto.sigma);
    const mu = rendEsperado(r.pesos, artefacto.mu_exceso, artefacto.meta.tasa_libre);
    // La historia da la forma de la distribución; el modelo, el centro. Sin este
    // recentrado la proyección heredaría el mercado alcista del periodo muestral.
    const sim = simularBootstrap(rp, monto, anios, fa, nSim, 20, 42,
                                 [0.05, 0.25, 0.5, 0.75, 0.95], mu);
    return json({
      ...sim,
      origen: r.origen,
      lognormal: proyeccionLognormal(monto, mu, vol, anios),
      moneda: artefacto.meta.moneda,
    });
  }

  return error(`Ruta ${url.pathname} no existe. Prueba GET /api/salud.`, 404);
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    if (url.pathname.startsWith("/api")) {
      try {
        return await api(req, url);
      } catch (e) {
        return error(`Error interno: ${e instanceof Error ? e.message : String(e)}`, 500);
      }
    }
    return env.ASSETS.fetch(req);
  },
};
