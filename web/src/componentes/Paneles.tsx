/**
 * Paneles de resultado: proyección, trayectoria histórica, posiciones,
 * frontera y diagnóstico del modelo.
 */
import { Analisis, Modelo, Simulacion } from "../api";
import {
  colorSector,
  dinero,
  dineroCorto,
  fechaCorta,
  paisCorto,
  pct,
  pctSigno,
  razon,
} from "../formato";
import {
  BarrasHorizontales,
  BarrasSigno,
  GraficaBandas,
  GraficaDispersion,
  GraficaLineas,
  Punto,
  Serie,
} from "./graficas";

/* ───────────────────── Tira de estadísticas ───────────────────── */

export function Tira({ analisis }: { analisis: Analisis }) {
  const h = analisis.historico;
  const celdas = [
    {
      etiqueta: "Volatilidad estimada",
      valor: pct(analisis.ex_ante.vol, 1),
      pie: "anual, con la matriz de covarianza del modelo",
    },
    {
      etiqueta: "Peor caída histórica",
      valor: pct(h.maxDD, 1),
      pie: `con esta mezcla en los últimos ${razon(5, 0)} años`,
      color: "var(--mal)",
    },
    {
      etiqueta: "Probabilidad de perder",
      valor: pct(analisis.proyeccion.probPerdida, 0),
      pie: `terminar bajo el capital inicial en ${analisis.anios} ${
        analisis.anios === 1 ? "año" : "años"
      }`,
    },
    {
      etiqueta: "Sin invertir, en CETES",
      valor: pct(analisis.efectivo, 0),
      pie: `rinde ${pct(analisis.tasa_libre, 2)} sin riesgo de mercado`,
    },
  ];

  return (
    <div className="tira">
      {celdas.map((c) => (
        <div className="tira-celda" key={c.etiqueta}>
          <div className="tira-etiqueta">{c.etiqueta}</div>
          <div className="tira-valor" style={{ color: c.color }}>
            {c.valor}
          </div>
          <div className="tira-pie">{c.pie}</div>
        </div>
      ))}
    </div>
  );
}

/* ───────────────────── Proyección ───────────────────── */

export function PanelProyeccion({
  simulacion,
  analisis,
}: {
  simulacion: Simulacion | null;
  analisis: Analisis;
}) {
  if (!simulacion) {
    return (
      <div className="panel">
        <h3 className="panel-titulo">Proyección del capital</h3>
        <p className="panel-nota">Calculando la simulación…</p>
      </div>
    );
  }

  const pasos = simulacion.trayectorias[0].length;
  // Una etiqueta por año cumplido, y nada más: redondear la fracción de año
  // producía textos repetidos ("4 a" dos veces) en horizontes largos.
  const etiquetas = Array.from({ length: pasos }, (_, i) => {
    if (i === 0) return "hoy";
    const anioPrevio = Math.floor(((i - 1) / (pasos - 1)) * simulacion.anios);
    const anio = Math.floor((i / (pasos - 1)) * simulacion.anios);
    return anio > anioPrevio && anio > 0 ? `${anio} ${anio === 1 ? "año" : "años"}` : "";
  });
  const idx = (p: number) => simulacion.percentiles.indexOf(p);

  const bandas = [
    {
      inferior: simulacion.trayectorias[idx(0.05)],
      superior: simulacion.trayectorias[idx(0.95)],
      etiqueta: "90 de cada 100 casos",
      opacidad: 0.13,
    },
    {
      inferior: simulacion.trayectorias[idx(0.25)],
      superior: simulacion.trayectorias[idx(0.75)],
      etiqueta: "50 de cada 100 casos",
      opacidad: 0.22,
    },
  ];

  const p5 = simulacion.finales[idx(0.05)].valor;
  const p50 = simulacion.finales[idx(0.5)].valor;
  const p95 = simulacion.finales[idx(0.95)].valor;

  return (
    <div className="panel">
      <h3 className="panel-titulo">Proyección del capital</h3>
      <p className="panel-nota">
        {simulacion.nSimulaciones.toLocaleString("es-MX")} escenarios construidos
        remuestreando por bloques de 20 días los rendimientos que estos activos tuvieron de
        verdad, con sus colas reales, más gruesas que las de una normal. La historia aporta
        la <b>forma</b> de la distribución; el rendimiento esperado del modelo aporta el{" "}
        <b>centro</b>. Sin ese ajuste la proyección heredaría el mercado alcista
        excepcional del periodo muestral y daría casi el doble, que no sería creíble. La
        línea punteada es tu capital de hoy: por debajo de ella hay pérdida.
      </p>
      <GraficaBandas
        etiquetasX={etiquetas}
        bandas={bandas}
        central={simulacion.trayectorias[idx(0.5)]}
        color="var(--acento)"
        formatoY={dineroCorto}
        formatoGlobo={dinero}
        referencia={{ valor: analisis.monto, etiqueta: "capital inicial" }}
        alto={300}
      />
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(3, 1fr)",
          gap: 14,
          marginTop: 18,
          paddingTop: 16,
          borderTop: "1px solid var(--borde)",
        }}
      >
        {[
          { e: "Escenario malo", v: p5, s: "peor que 95 de cada 100", c: "var(--mal)" },
          { e: "Escenario central", v: p50, s: "la mitad queda por encima", c: "var(--tinta)" },
          { e: "Escenario bueno", v: p95, s: "mejor que 95 de cada 100", c: "var(--bien)" },
        ].map((x) => (
          <div key={x.e}>
            <div className="tira-etiqueta">{x.e}</div>
            <div style={{ fontSize: 20, fontWeight: 600, color: x.c, lineHeight: 1.2 }}>
              {dineroCorto(x.v)}
            </div>
            <div className="tira-pie">
              {pctSigno(x.v / analisis.monto - 1, 0)} · {x.s}
            </div>
          </div>
        ))}
      </div>
      <p className="panel-nota" style={{ marginTop: 16, marginBottom: 0 }}>
        La caída máxima mediana de los escenarios es {pct(simulacion.peorCaidaMediana, 0)}.
        Es decir: en la mitad de los casos, en algún momento del camino verías tu capital
        al menos ese porcentaje por debajo de su punto más alto.
      </p>
    </div>
  );
}

/* ───────────────────── Trayectoria histórica ───────────────────── */

export function PanelTrayectoria({
  modelo,
  analisis,
}: {
  modelo: Modelo;
  analisis: Analisis;
}) {
  const { fechas, matriz } = modelo.rendimientos;
  const pesos = modelo.tickers.map(
    (t) => analisis.posiciones.find((p) => p.ticker === t)?.peso ?? 0
  );
  const expo = pesos.reduce((a, b) => a + b, 0);
  const rfD = Math.pow(1 + modelo.meta.tasa_libre, 1 / modelo.meta.factor_anual) - 1;

  // Muestreo para no dibujar 1 300 puntos: uno cada ~5 días hábiles.
  const salto = Math.max(1, Math.floor(matriz.length / 260));
  const mio: number[] = [];
  const ew: number[] = [];
  const cetes: number[] = [];
  const etiquetas: string[] = [];
  let vm = analisis.monto;
  let ve = analisis.monto;
  let vc = analisis.monto;
  for (let t = 0; t < matriz.length; t++) {
    let rp = 0;
    let re = 0;
    for (let i = 0; i < pesos.length; i++) {
      rp += pesos[i] * matriz[t][i];
      re += matriz[t][i] / pesos.length;
    }
    vm *= 1 + rp + (1 - expo) * rfD;
    ve *= 1 + re;
    vc *= 1 + rfD;
    if (t % salto === 0 || t === matriz.length - 1) {
      mio.push(vm);
      ew.push(ve);
      cetes.push(vc);
      etiquetas.push(fechaCorta(fechas[t]));
    }
  }

  return (
    <div className="panel">
      <h3 className="panel-titulo">Qué habría pasado con esta mezcla</h3>
      <p className="panel-nota">
        {dinero(analisis.monto)} invertidos el {fechaCorta(fechas[0])} y mantenidos con
        estos pesos fijos hasta hoy. No es el backtest del modelo —ese reoptimiza cada
        mes—, es la lectura directa de esta mezcla contra las dos referencias obvias:
        repartir en partes iguales, o dejarlo todo en CETES.
      </p>
      <GraficaLineas
        etiquetasX={etiquetas}
        series={[
          { nombre: "Tu mezcla", valores: mio, color: "var(--acento)", grosor: 2.6 },
          {
            nombre: "Partes iguales",
            valores: ew,
            color: "var(--sector-tecnologia)",
            grosor: 1.8,
            discontinua: true,
          },
          { nombre: "CETES", valores: cetes, color: "var(--tinta-3)", grosor: 1.5 },
        ]}
        formatoY={dineroCorto}
        formatoGlobo={dinero}
        escalaLog
        alto={290}
        margenes={{ arriba: 14, derecha: 96, abajo: 30, izquierda: 56 }}
      />
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(3, 1fr)",
          gap: 14,
          marginTop: 18,
          paddingTop: 16,
          borderTop: "1px solid var(--borde)",
        }}
      >
        {[
          { e: "Tu mezcla", v: mio[mio.length - 1], c: "var(--acento)" },
          { e: "Partes iguales", v: ew[ew.length - 1], c: "var(--sector-tecnologia)" },
          { e: "CETES", v: cetes[cetes.length - 1], c: "var(--tinta-3)" },
        ].map((x) => (
          <div key={x.e}>
            <div className="tira-etiqueta" style={{ color: x.c, fontWeight: 600 }}>
              {x.e}
            </div>
            <div style={{ fontSize: 20, fontWeight: 600, lineHeight: 1.2 }}>
              {dineroCorto(x.v)}
            </div>
            <div className="tira-pie">{pctSigno(x.v / analisis.monto - 1, 0)} acumulado</div>
          </div>
        ))}
      </div>
      <p className="panel-nota" style={{ marginTop: 16, marginBottom: 0 }}>
        Este periodo fue un mercado alcista excepcional: uno de los activos se multiplicó
        por trece. Ninguna estrategia de aquí se ha probado todavía en un mercado lateral
        o a la baja.
      </p>
    </div>
  );
}

/* ───────────────────── Posiciones ───────────────────── */

export function TablaPosiciones({
  analisis,
  modelo,
}: {
  analisis: Analisis;
  modelo: Modelo;
}) {
  const senal = new Map(modelo.ml.senal_actual.map((s) => [s.ticker, s.z ?? 0]));
  const activos = new Map(modelo.activos.map((a) => [a.ticker, a]));
  const maxPeso = Math.max(...analisis.posiciones.map((p) => p.peso), 1e-9);

  return (
    <div className="tabla-envoltura">
      <table>
        <thead>
          <tr>
            <th>Activo</th>
            <th>Peso</th>
            <th>Monto</th>
            <th>Volatilidad</th>
            <th>% del riesgo</th>
            <th>Riesgo / peso</th>
            <th>Rend. 5 años</th>
            <th>Señal del modelo</th>
          </tr>
        </thead>
        <tbody>
          {analisis.posiciones.map((p) => {
            const a = activos.get(p.ticker);
            const z = senal.get(p.ticker) ?? 0;
            return (
              <tr key={p.ticker}>
                <td>
                  <div className="celda-activo">
                    <span
                      className="punto-sector"
                      style={{ background: colorSector(p.sector) }}
                    />
                    <span>
                      <span className="ticker">{p.ticker}</span>
                      <br />
                      <span className="activo-nombre">
                        {a?.nombre ?? p.nombre} · {paisCorto(p.pais)}
                      </span>
                    </span>
                  </div>
                </td>
                <td>
                  {pct(p.peso, 1)}
                  <span
                    className="barra-celda"
                    style={{ width: `${(p.peso / maxPeso) * 44}px` }}
                  />
                </td>
                <td>{dinero(p.monto)}</td>
                <td>{pct(p.vol, 0)}</td>
                <td>{pct(p.contrib_riesgo, 1)}</td>
                <td className={
                  p.razon_riesgo_peso == null
                    ? ""
                    : p.razon_riesgo_peso > 1.15
                      ? "neg"
                      : p.razon_riesgo_peso < 0.85
                        ? "pos"
                        : ""
                }>
                  {p.razon_riesgo_peso == null ? "—" : `×${razon(p.razon_riesgo_peso)}`}
                </td>
                <td className={(a?.cagr ?? 0) >= 0 ? "pos" : "neg"}>
                  {pctSigno(a?.cagr, 0)} <span style={{ color: "var(--tinta-3)" }}>anual</span>
                </td>
                <td>
                  <span
                    className="barra-z"
                    style={{
                      width: `${Math.abs(z) * 16 + 3}px`,
                      background: z >= 0 ? "var(--bien)" : "var(--mal)",
                      opacity: 0.8,
                    }}
                  />{" "}
                  {z >= 0 ? "+" : ""}
                  {z.toFixed(2)}
                </td>
              </tr>
            );
          })}
          {analisis.efectivo > 0.004 && (
            <tr>
              <td>
                <div className="celda-activo">
                  <span
                    className="punto-sector"
                    style={{
                      background: "var(--efectivo)",
                      backgroundImage:
                        "repeating-linear-gradient(45deg, transparent 0 2px, rgba(14,26,43,.3) 2px 4px)",
                    }}
                  />
                  <span>
                    <span className="ticker">CETES</span>
                    <br />
                    <span className="activo-nombre">
                      Efectivo · tasa libre de riesgo
                    </span>
                  </span>
                </div>
              </td>
              <td>{pct(analisis.efectivo, 1)}</td>
              <td>{dinero(analisis.monto_efectivo)}</td>
              <td>0%</td>
              <td>0.0%</td>
              <td>×0.00</td>
              <td className="pos">
                {pctSigno(analisis.tasa_libre, 2)}{" "}
                <span style={{ color: "var(--tinta-3)" }}>anual</span>
              </td>
              <td>—</td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

/* ───────────────────── Frontera ───────────────────── */

export function PanelFrontera({
  modelo,
  analisis,
}: {
  modelo: Modelo;
  analisis: Analisis;
}) {
  const rf = modelo.meta.tasa_libre;
  const curva = modelo.frontera.map((f) => ({ x: f.vol, y: f.ret }));

  const puntos: Punto[] = modelo.activos.map((a) => ({
    x: a.vol ?? 0,
    y: (a.mu_exceso ?? 0) + rf,
    etiqueta: `${a.ticker} · ${a.nombre}`,
    color: colorSector(a.sector),
    tamano: 6,
    forma: "rombo",
  }));

  puntos.push({
    x: 0,
    y: rf,
    etiqueta: "CETES (sin riesgo)",
    color: "var(--tinta)",
    tamano: 6,
    forma: "circulo",
  });

  puntos.push({
    x: analisis.ex_ante.vol,
    y: analisis.ex_ante.rend_esperado,
    etiqueta: "Tu portafolio",
    color: "var(--acento)",
    tamano: 11,
    forma: "cruz",
    resaltar: true,
  });

  return (
    <div className="panel">
      <h3 className="panel-titulo">Dónde queda tu portafolio</h3>
      <p className="panel-nota">
        La curva es la frontera eficiente de media-varianza: para cada nivel de
        rendimiento, la menor volatilidad posible. Tu portafolio queda por debajo y a la
        izquierda, y es correcto que quede ahí: el modelo no minimiza varianza, maximiza
        Fitness sujeto a Kelly, al límite de CVaR y a los topes por tema, y mantiene parte
        del capital en efectivo.
      </p>
      <GraficaDispersion
        curva={curva}
        puntos={puntos}
        formatoX={(v) => pct(v, 0)}
        formatoY={(v) => pct(v, 0)}
        tituloX="Volatilidad anual estimada"
        tituloY="Rendimiento anual esperado"
        lineaCapital={
          analisis.ex_ante.sharpe
            ? { desdeY: rf, pendiente: analisis.ex_ante.sharpe, color: "var(--acento)" }
            : undefined
        }
        alto={360}
      />
      <div className="leyenda">
        <span className="leyenda-punto">
          <span className="leyenda-cuadro" style={{ background: "var(--tinta)" }} />
          Frontera eficiente
        </span>
        <span className="leyenda-punto">
          <span className="leyenda-cuadro" style={{ background: "var(--acento)" }} />
          Tu portafolio y su línea de capital
        </span>
        <span className="leyenda-punto">
          <span
            className="leyenda-cuadro"
            style={{ background: "var(--sector-tecnologia)", transform: "rotate(45deg)" }}
          />
          Activos individuales
        </span>
      </div>
    </div>
  );
}

/* ───────────────────── Diagnóstico del modelo ───────────────────── */

export function PanelML({ modelo }: { modelo: Modelo }) {
  const ml = modelo.ml;
  const ic = ml.ic;
  const t = ic["IC t"] ?? 0;
  const significativo = Math.abs(t) > 2;

  const imps = ml.importancias.slice(0, 12).map((v) => ({
    etiqueta: v.descripcion,
    valor: v.peso,
    color:
      v.familia === "Momentum"
        ? "var(--sector-tecnologia)"
        : v.familia === "Tendencia"
          ? "var(--sector-industrial)"
          : v.familia === "Riesgo"
            ? "var(--mal)"
            : v.familia === "Volatilidad"
              ? "var(--sector-defensa)"
              : "var(--acento)",
  }));

  return (
    <>
      <div className={`aviso ${significativo ? "" : "aviso-fuerte"}`} style={{ marginBottom: 20 }}>
        <div>
          <b>
            {significativo
              ? "La señal del modelo es estadísticamente significativa."
              : "La señal del modelo no es estadísticamente significativa."}
          </b>{" "}
          El modelo logra una correlación de información de{" "}
          <b>{razon(ic["IC medio"], 3)}</b> con un estadístico t de <b>{razon(t, 2)}</b>{" "}
          sobre {ic["n_fechas"]} rebalanceos.{" "}
          {significativo
            ? "Aun así, el tamaño de la apuesta se dimensiona con el IC realizado."
            : "Con esa evidencia no se puede afirmar que prediga. Por eso el tamaño de la apuesta direccional es proporcional al IC medido: con un IC pequeño, la inclinación es pequeña, y si el modelo dejara de funcionar el sistema convergería solo al prior neutral."}
        </div>
      </div>

      <div className="rejilla-3-2">
        <div className="panel">
          <h3 className="panel-titulo">Correlación de información por rebalanceo</h3>
          <p className="panel-nota">
            Correlación de Spearman entre el orden que propuso el modelo y el que ocurrió
            de verdad. En gestión cuantitativa profesional, un IC sostenido entre 0.03 y
            0.05 ya se considera valioso: no se busca 0.3.
          </p>
          <BarrasSigno
            etiquetas={ml.ic_serie.map((d) => fechaCorta(d.fecha))}
            valores={ml.ic_serie.map((d) => d.ic ?? 0)}
            formato={(v) => razon(v, 2)}
            media={ic["IC medio"] ?? undefined}
            alto={200}
          />
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(4, 1fr)",
              gap: 12,
              marginTop: 18,
              paddingTop: 16,
              borderTop: "1px solid var(--borde)",
            }}
          >
            {[
              { e: "IC medio", v: razon(ic["IC medio"], 3) },
              { e: "t del IC", v: razon(t, 2) },
              { e: "Fechas con IC > 0", v: pct(ic["IC > 0"], 0) },
              {
                e: "Diferencial alto − bajo",
                v: pct(ml.terciles["Diferencial Alto − Bajo"], 2),
              },
            ].map((x) => (
              <div key={x.e}>
                <div className="tira-etiqueta">{x.e}</div>
                <div style={{ fontSize: 18, fontWeight: 600 }}>{x.v}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="panel">
          <h3 className="panel-titulo">En qué se apoya</h3>
          <p className="panel-nota">
            Influencia media de cada variable en el walk-forward, de {ml.n_variables}{" "}
            indicadores. Mide influencia, no causalidad.
          </p>
          <BarrasHorizontales
            datos={imps}
            formato={(v) => pct(v, 1)}
            anchoEtiqueta={210}
            ancho={420}
          />
        </div>
      </div>

      <div className="rejilla-2" style={{ marginTop: 18 }}>
        <div className="panel">
          <h3 className="panel-titulo">Clasificador de régimen</h3>
          <p className="panel-nota">
            Un segundo modelo estima la probabilidad de que el universo completo caiga en
            los próximos {ml.horizonte_dias} días hábiles, y con ella escala la exposición.
            Nunca cambia la composición.
          </p>
          <GraficaLineas
            etiquetasX={ml.prob_caida.map((d) => fechaCorta(d.fecha))}
            series={[
              {
                nombre: "P(caída)",
                valores: ml.prob_caida.map((d) => d.p ?? null),
                color: "var(--mal)",
                grosor: 2,
              },
              {
                nombre: "Exposición",
                valores: ml.prob_caida.map((d) => d.multiplicador ?? null),
                color: "var(--acento)",
                grosor: 2,
              },
            ]}
            formatoY={(v) => pct(v, 0)}
            alto={220}
          />
          <p className="panel-nota" style={{ marginTop: 14, marginBottom: 0 }}>
            Su área bajo la curva ROC es {razon(ml.regimen["AUC"], 2)}, apenas por encima
            del 0.50 del azar. Por eso no se le permite recortar la exposición más del 40%:
            con esa calidad de señal, darle el control total del riesgo sería imprudente.
          </p>
        </div>

        <div className="panel">
          <h3 className="panel-titulo">Señal vigente por activo</h3>
          <p className="panel-nota">
            Predicción estandarizada del último rebalanceo. Positiva significa que el
            modelo espera que ese activo rinda por encima del promedio del universo en el
            próximo mes.
          </p>
          <BarrasHorizontales
            datos={ml.senal_actual.map((s) => ({
              etiqueta: s.ticker,
              valor: s.z ?? 0,
              color: (s.z ?? 0) >= 0 ? "var(--bien)" : "var(--mal)",
            }))}
            formato={(v) => (v >= 0 ? `+${razon(v)}` : razon(v))}
            anchoEtiqueta={92}
            ancho={420}
          />
        </div>
      </div>
    </>
  );
}

/* ───────────────────── Comparación de estrategias ───────────────────── */

export function PanelBacktest({ modelo }: { modelo: Modelo }) {
  const bt = modelo.backtest;
  if (!bt?.fechas?.length) return null;

  const principal = modelo.extras?.estrategia_principal ?? "ML · Fitness + Kelly + régimen";
  const bench = "1/N (Equiponderado)";
  const salto = Math.max(1, Math.floor(bt.fechas.length / 240));
  const idxs = bt.fechas.map((_, i) => i).filter((i) => i % salto === 0 || i === bt.fechas.length - 1);
  const muestra = (s: number[]) => idxs.map((i) => s[i]);

  const otras = Object.keys(bt.series).filter((k) => k !== principal && k !== bench);

  const series: Serie[] = [
    // Las otras estrategias van todas en gris y sin etiqueta: la historia es
    // "modelo contra referencia", no diez series de igual jerarquía. Mostrarlas
    // en la leyenda una por una, todas del mismo color, sería ruido.
    ...otras.map((k, i) => ({
      nombre: k,
      valores: muestra(bt.series[k]),
      color: "var(--tinta-3)",
      grosor: 1.1,
      etiquetar: false,
      enLeyenda: (i === 0 ? `Otras ${otras.length} estrategias` : false) as string | false,
    })),
    {
      nombre: "Partes iguales",
      valores: muestra(bt.series[bench] ?? []),
      color: "var(--sector-tecnologia)",
      grosor: 2,
      discontinua: true,
    },
    {
      nombre: "Modelo con ML",
      valores: muestra(bt.series[principal] ?? []),
      color: "var(--acento)",
      grosor: 2.6,
    },
  ];

  const ig = modelo.extras?.riesgo_igualado;

  return (
    <>
      <div className="panel">
        <h3 className="panel-titulo">Backtest fuera de muestra</h3>
        <p className="panel-nota">
          {bt.nota} Cada mes el modelo vuelve a estimar todo con la información disponible
          hasta ese día y ejecuta un día después, pagando comisión, IVA y spread sobre la
          rotación real. En gris, las otras {otras.length} estrategias comparadas.
        </p>
        <GraficaLineas
          etiquetasX={idxs.map((i) => fechaCorta(bt.fechas[i]))}
          series={series}
          formatoY={(v) => razon(v, 0)}
          formatoGlobo={(v) => `${razon(v, 1)} (base 100)`}
          escalaLog
          alto={320}
          margenes={{ arriba: 14, derecha: 112, abajo: 30, izquierda: 52 }}
        />
      </div>

      {ig && (
        <div className="panel" style={{ marginTop: 18 }}>
          <h3 className="panel-titulo">La comparación que importa: a riesgo igualado</h3>
          <p className="panel-nota">
            Comparar rendimientos entre portafolios con volatilidades distintas no dice
            nada. Mezclando cualquier estrategia con CETES se puede llevar a la
            volatilidad de otra: el exceso de rendimiento y el riesgo escalan juntos. Aquí
            todas están llevadas a {pct(ig.volatilidad_referencia, 1)}, la volatilidad del
            portafolio de partes iguales.
          </p>
          <BarrasHorizontales
            datos={ig.filas.map((f) => ({
              etiqueta: f.estrategia,
              valor: f.ventaja,
              color:
                f.estrategia === principal
                  ? "var(--acento)"
                  : f.estrategia === bench
                    ? "var(--sector-tecnologia)"
                    : "var(--tinta-3)",
            }))}
            formato={(v) => pctSigno(v, 1)}
            anchoEtiqueta={240}
            ancho={700}
          />
          <p className="panel-nota" style={{ marginTop: 14, marginBottom: 0 }}>
            Ventaja en CAGR sobre el portafolio de partes iguales, a igual volatilidad. El
            factor de escala implica apalancamiento cuando pasa de 1, y el mandato de este
            fondo no lo permite: la columna es analítica, para comparar calidad, no una
            propuesta de inversión.
          </p>
        </div>
      )}
    </>
  );
}
