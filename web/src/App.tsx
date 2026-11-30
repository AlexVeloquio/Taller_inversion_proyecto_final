import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Analisis, Modelo, Simulacion, api } from "./api";
import { BarraCapital } from "./componentes/BarraCapital";
import { Controles } from "./componentes/Controles";
import {
  PanelBacktest,
  PanelFrontera,
  PanelML,
  PanelProyeccion,
  PanelTrayectoria,
  TablaPosiciones,
  Tira,
} from "./componentes/Paneles";
import { dinero, dineroCorto, fechaLarga, pct, pctSigno, razon } from "./formato";

/** Espera a que el valor deje de cambiar: evita una petición por cada píxel del deslizador. */
function useRetardo<T>(valor: T, ms: number): T {
  const [v, setV] = useState(valor);
  useEffect(() => {
    const id = setTimeout(() => setV(valor), ms);
    return () => clearTimeout(id);
  }, [valor, ms]);
  return v;
}

export default function App() {
  const [modelo, setModelo] = useState<Modelo | null>(null);
  const [analisis, setAnalisis] = useState<Analisis | null>(null);
  const [simulacion, setSimulacion] = useState<Simulacion | null>(null);
  const [fallo, setFallo] = useState<string | null>(null);

  const [monto, setMonto] = useState(1_000_000);
  const [nivel, setNivel] = useState(0.5);
  const [anios, setAnios] = useState(5);
  const [tema, setTema] = useState<"auto" | "claro" | "oscuro">("auto");

  const nivelLento = useRetardo(nivel, 90);
  const montoLento = useRetardo(monto, 260);
  const peticion = useRef(0);

  useEffect(() => {
    if (tema === "auto") document.documentElement.removeAttribute("data-tema");
    else document.documentElement.setAttribute("data-tema", tema);
  }, [tema]);

  useEffect(() => {
    api
      .modelo()
      .then(setModelo)
      .catch((e: Error) =>
        setFallo(
          `No se pudo cargar el modelo. ${e.message}. Si estás en desarrollo, revisa que el Worker esté corriendo con "npx wrangler dev".`
        )
      );
  }, []);

  const recalcular = useCallback(async () => {
    const id = ++peticion.current;
    try {
      const a = await api.portafolio({ nivel_riesgo: nivelLento, monto: montoLento, anios });
      if (id !== peticion.current) return;
      setAnalisis(a);
      const s = await api.simular({
        nivel_riesgo: nivelLento,
        monto: montoLento,
        anios,
        n_simulaciones: 2000,
      });
      if (id !== peticion.current) return;
      setSimulacion(s);
    } catch (e) {
      if (id === peticion.current) setFallo((e as Error).message);
    }
  }, [nivelLento, montoLento, anios]);

  useEffect(() => {
    if (modelo) void recalcular();
  }, [modelo, recalcular]);

  const volEstimada = analisis?.ex_ante.vol ?? null;

  const rangoTexto = useMemo(() => {
    if (!simulacion) return null;
    const i5 = simulacion.percentiles.indexOf(0.05);
    const i95 = simulacion.percentiles.indexOf(0.95);
    return {
      bajo: simulacion.finales[i5]?.valor,
      alto: simulacion.finales[i95]?.valor,
    };
  }, [simulacion]);

  if (fallo && !modelo) {
    return (
      <div className="cargando">
        <strong style={{ color: "var(--mal)", fontSize: 16 }}>No se pudo cargar el modelo</strong>
        <p style={{ maxWidth: "52ch", margin: 0 }}>{fallo}</p>
      </div>
    );
  }

  if (!modelo) {
    return (
      <div className="cargando">
        <div className="girador" />
        <p style={{ margin: 0 }}>Cargando el modelo…</p>
      </div>
    );
  }

  const m = modelo.meta;

  return (
    <>
      <header className="cabecera">
        <div className="envoltura cabecera-fila">
          <div className="marca">
            <span className="marca-nombre">Optimizador de portafolio</span>
            <span className="marca-sub">
              Fitness · Kelly fraccional · aprendizaje automático
            </span>
          </div>
          <div className="cabecera-der">
            <span className="sello">
              {m.n_activos} activos · {m.fecha_inicio.slice(0, 4)}–{m.fecha_fin.slice(0, 4)}
            </span>
            <button
              className="boton-tema"
              onClick={() => setTema(tema === "oscuro" ? "claro" : "oscuro")}
              aria-label={`Cambiar a tema ${tema === "oscuro" ? "claro" : "oscuro"}`}
              title="Cambiar tema"
            >
              {tema === "oscuro" ? "☀" : "☾"}
            </button>
          </div>
        </div>
      </header>

      <main className="envoltura">
        {/* ─────────────── Hero: el reparto del capital ─────────────── */}
        <section className="hero">
          <Controles
            perfiles={modelo.perfiles}
            monto={monto}
            setMonto={setMonto}
            nivel={nivel}
            setNivel={setNivel}
            anios={anios}
            setAnios={setAnios}
            volEstimada={volEstimada}
          />

          <div>
            <h1 className="hero-titulo">
              Mueve el riesgo y mira cómo se reparte tu capital
            </h1>
            <p className="hero-bajada">
              Un modelo cuantitativo decide cuánto invertir en cada uno de diez activos
              globales y cuánto dejar en CETES. Elige el monto y el apetito de riesgo: la
              asignación, el rango de resultados y el riesgo se recalculan al instante.
            </p>

            {analisis ? (
              <>
                <div className="capital-marco">
                  <div className="capital-encabezado">
                    <div>
                      <div className="capital-cifra">
                        {dineroCorto(analisis.proyeccion.mediana)}
                      </div>
                      <div className="capital-cifra-nota">
                        resultado central a {anios} {anios === 1 ? "año" : "años"} ·{" "}
                        <b style={{ color: analisis.ganancia_esperada >= 0 ? "var(--bien)" : "var(--mal)" }}>
                          {pctSigno(analisis.proyeccion.mediana / analisis.monto - 1, 0)}
                        </b>{" "}
                        sobre {dinero(analisis.monto)}
                      </div>
                    </div>
                    {rangoTexto && (
                      <div className="capital-rango">
                        <div>
                          escenario malo <b>{dineroCorto(rangoTexto.bajo)}</b>
                        </div>
                        <div>
                          escenario bueno <b>{dineroCorto(rangoTexto.alto)}</b>
                        </div>
                        <div style={{ color: "var(--tinta-3)", fontSize: 11.5 }}>
                          90 de cada 100 escenarios caen en este rango
                        </div>
                      </div>
                    )}
                  </div>

                  <BarraCapital
                    posiciones={analisis.posiciones}
                    efectivo={analisis.efectivo}
                    monto={analisis.monto}
                  />
                </div>

                <Tira analisis={analisis} />

                {analisis.nota && (
                  <div className="aviso" style={{ marginTop: 16 }}>
                    <div>{analisis.nota}</div>
                  </div>
                )}
              </>
            ) : (
              <div className="capital-marco">
                <div className="girador" />
              </div>
            )}
          </div>
        </section>

        {/* ─────────────── Proyección y trayectoria ─────────────── */}
        {analisis && (
          <section className="seccion">
            <div className="regla-acento" />
            <h2 className="seccion-titulo">Qué puede pasar con tu dinero</h2>
            <p className="seccion-intro">
              Dos lecturas distintas y complementarias: hacia adelante, el rango de
              resultados posibles simulando con las colas reales de estos activos; hacia
              atrás, lo que esta misma mezcla habría hecho en los últimos{" "}
              {razon(m.anios, 1)} años.
            </p>
            <div className="rejilla-2">
              <PanelProyeccion simulacion={simulacion} analisis={analisis} />
              <PanelTrayectoria modelo={modelo} analisis={analisis} />
            </div>
          </section>
        )}

        {/* ─────────────── Posiciones ─────────────── */}
        {analisis && (
          <section className="seccion">
            <div className="regla-acento" />
            <h2 className="seccion-titulo">Las posiciones, una por una</h2>
            <p className="seccion-intro">
              La columna <b>riesgo / peso</b> es la que suele sorprender: compara cuánto
              riesgo aporta un activo contra cuánto capital tiene. Por encima de 1 aporta
              más riesgo del que le corresponde por tamaño; por debajo, está diversificando.
              Un activo volátil con peso pequeño puede seguir siendo el que más riesgo mete.
            </p>
            <TablaPosiciones analisis={analisis} modelo={modelo} />
            <div className="rejilla-2" style={{ marginTop: 18 }}>
              <PanelFrontera modelo={modelo} analisis={analisis} />
              <div className="panel">
                <h3 className="panel-titulo">Límites que el modelo respeta</h3>
                <p className="panel-nota">
                  El universo está concentrado en una sola cadena de valor: semiconductores,
                  automatización y el software que los rodea. Sin topes temáticos
                  explícitos, el optimizador pondría casi todo el capital en seis variantes
                  de la misma apuesta.
                </p>
                <div style={{ display: "grid", gap: 16 }}>
                  {analisis.grupos.map((g) => {
                    const uso = g.tope > 0 ? g.actual / g.tope : 0;
                    return (
                      <div key={g.nombre}>
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            fontSize: 13,
                            marginBottom: 6,
                          }}
                        >
                          <span style={{ color: "var(--tinta-2)" }}>{g.nombre}</span>
                          <span>
                            <b>{pct(g.actual, 1)}</b>
                            <span style={{ color: "var(--tinta-3)" }}> de {pct(g.tope, 0)}</span>
                          </span>
                        </div>
                        <div
                          style={{
                            height: 7,
                            borderRadius: 4,
                            background: "var(--superficie-3)",
                            overflow: "hidden",
                          }}
                        >
                          <div
                            style={{
                              width: `${Math.min(uso, 1) * 100}%`,
                              height: "100%",
                              borderRadius: 4,
                              background: uso > 0.97 ? "var(--mal)" : "var(--acento)",
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                  <div style={{ borderTop: "1px solid var(--borde)", paddingTop: 14 }}>
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "1fr 1fr",
                        gap: 14,
                        fontSize: 12.5,
                      }}
                    >
                      <div>
                        <div className="tira-etiqueta">Peso máximo por activo</div>
                        <div style={{ fontSize: 17, fontWeight: 600 }}>
                          {pct(Math.max(...analisis.posiciones.map((p) => p.peso)), 1)}
                        </div>
                      </div>
                      <div>
                        <div className="tira-etiqueta">Activos efectivos</div>
                        <div style={{ fontSize: 17, fontWeight: 600 }}>
                          {razon(analisis.ex_ante.n_efectivo, 1)}
                        </div>
                      </div>
                      <div>
                        <div className="tira-etiqueta">Ratio de diversificación</div>
                        <div style={{ fontSize: 17, fontWeight: 600 }}>
                          {razon(analisis.ex_ante.dr, 2)}
                        </div>
                      </div>
                      <div>
                        <div className="tira-etiqueta">CVaR 95% diario</div>
                        <div style={{ fontSize: 17, fontWeight: 600 }}>
                          {pct(analisis.historico.cvar95, 2)}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* ─────────────── El modelo ─────────────── */}
        <section className="seccion">
          <div className="regla-acento" />
          <h2 className="seccion-titulo">El modelo, sin adornos</h2>
          <p className="seccion-intro">
            Un modelo de aprendizaje automático ordena los diez activos por rendimiento
            esperado del próximo mes, usando {modelo.indicadores.n} indicadores calculados
            sólo con información disponible en cada fecha. Esto es lo que logra, y lo que
            no.
          </p>
          <PanelML modelo={modelo} />
        </section>

        {/* ─────────────── Backtest ─────────────── */}
        <section className="seccion">
          <div className="regla-acento" />
          <h2 className="seccion-titulo">Puesto a prueba</h2>
          <p className="seccion-intro">
            El modelo se evaluó mes a mes sobre datos que no había visto, pagando costos de
            operación, contra el portafolio de partes iguales y seis estrategias
            alternativas.
          </p>
          <PanelBacktest modelo={modelo} />
        </section>

        {/* ─────────────── Limitaciones ─────────────── */}
        <section className="seccion">
          <div className="regla-acento" />
          <h2 className="seccion-titulo">Lo que este modelo no resuelve</h2>
          <p className="seccion-intro">
            Una demo que esconde sus limitaciones no sirve para decidir nada. Estas son, en
            orden de importancia.
          </p>
          <ol className="lista-limitaciones">
            {m.limitaciones.map((l, i) => (
              <li key={i}>{l}</li>
            ))}
          </ol>
          {m.avisos.length > 0 && (
            <div className="aviso aviso-fuerte" style={{ marginTop: 22, maxWidth: "80ch" }}>
              <div>
                <b>Avisos del procesamiento de datos</b>
                <ul style={{ margin: "8px 0 0", paddingLeft: 18 }}>
                  {m.avisos.map((a, i) => (
                    <li key={i} style={{ marginBottom: 6 }}>
                      {a}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </section>
      </main>

      <footer className="pie">
        <div className="envoltura pie-rejilla">
          <div>
            <b>Sobre este tablero</b>
            La optimización completa —indicadores, modelo de aprendizaje, Kelly y
            programación cuadrática— corre en Python. Sus resultados viajan en un artefacto
            que esta interfaz consume, y toda la aritmética de portafolio se recalcula aquí
            en el borde: por eso responde al instante a cualquier combinación de pesos.
          </div>
          <div>
            <b>Datos</b>
            {m.n_observaciones.toLocaleString("es-MX")} rendimientos diarios de{" "}
            {m.n_activos} activos, del {fechaLarga(m.fecha_inicio)} al{" "}
            {fechaLarga(m.fecha_fin)}. Tasa libre de riesgo: {pct(m.tasa_libre, 2)} (
            {m.tasa_libre_fuente}). Costo por operación: {pct(m.costo_operacion, 3)}.
            {m.excluidos.length > 0 && (
              <>
                {" "}
                Excluidos por precio congelado: {m.excluidos.join(", ")}.
              </>
            )}
          </div>
          <div>
            <b>Advertencia</b>
            Rendimientos pasados no garantizan resultados futuros. Este es un ejercicio
            académico del curso de Portafolios de Inversión, no una recomendación de
            inversión ni una oferta de servicios financieros.
            <div style={{ marginTop: 10, color: "var(--tinta-3)" }}>
              Modelo v{m.version_artefacto} · generado el{" "}
              {m.generado_utc.slice(0, 10).split("-").reverse().join("/")}
            </div>
          </div>
        </div>
      </footer>
    </>
  );
}
