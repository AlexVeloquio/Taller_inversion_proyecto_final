/**
 * Primitivas de gráficas en SVG, escritas a mano.
 *
 * Sin librería de gráficas, por tres razones: el bundle queda en unos pocos KB,
 * el control sobre el detalle visual es total (grosor de 2px, extremos
 * redondeados, etiquetas directas, retícula discreta) y no hay riesgo de que una
 * dependencia cambie de comportamiento entre versiones.
 *
 * Reglas que siguen todas:
 *   · las marcas son delgadas y la retícula es recesiva;
 *   · con dos o más series siempre hay leyenda, y hasta cuatro llevan además
 *     etiqueta directa al final de la línea, para que la identidad nunca dependa
 *     sólo del color;
 *   · los valores y las etiquetas usan la tinta del texto, no el color de la serie;
 *   · hay capa de interacción: cruz y globo informativo al pasar el puntero.
 */
import { useCallback, useMemo, useRef, useState } from "react";

export interface Margenes {
  arriba: number;
  derecha: number;
  abajo: number;
  izquierda: number;
}

const MARGEN: Margenes = { arriba: 14, derecha: 58, abajo: 30, izquierda: 56 };

function escala(min: number, max: number, desde: number, hasta: number) {
  const rango = max - min || 1;
  return (v: number) => desde + ((v - min) / rango) * (hasta - desde);
}

/** Marcas de eje "redondas" (1, 2, 5 × 10ⁿ): evita etiquetas como 0.3714. */
function marcas(min: number, max: number, objetivo = 5): number[] {
  const bruto = (max - min) / objetivo || 1;
  const mag = Math.pow(10, Math.floor(Math.log10(Math.abs(bruto))));
  const norm = bruto / mag;
  const paso = (norm >= 5 ? 5 : norm >= 2 ? 2 : 1) * mag;
  const inicio = Math.ceil(min / paso) * paso;
  const salida: number[] = [];
  for (let v = inicio; v <= max + paso * 1e-6; v += paso) salida.push(Number(v.toFixed(10)));
  return salida;
}

/* ───────────────────── Interacción compartida ───────────────────── */

interface EstadoPuntero {
  i: number;
  x: number;
  y: number;
}

function usePuntero(n: number, ancho: number, m: Margenes) {
  const [estado, setEstado] = useState<EstadoPuntero | null>(null);
  const ref = useRef<SVGSVGElement | null>(null);

  const mover = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      const svg = ref.current;
      if (!svg || n === 0) return;
      const caja = svg.getBoundingClientRect();
      // La caja en pantalla puede estar escalada respecto al viewBox.
      const px = ((e.clientX - caja.left) / caja.width) * ancho;
      const util = ancho - m.izquierda - m.derecha;
      const frac = (px - m.izquierda) / util;
      const i = Math.max(0, Math.min(n - 1, Math.round(frac * (n - 1))));
      setEstado({ i, x: e.clientX - caja.left, y: e.clientY - caja.top });
    },
    [n, ancho, m]
  );

  const salir = useCallback(() => setEstado(null), []);
  return { estado, ref, mover, salir };
}

function Globo({
  x,
  y,
  children,
}: {
  x: number;
  y: number;
  children: React.ReactNode;
}) {
  return (
    <div className="sugerencia" style={{ left: x, top: y }}>
      {children}
    </div>
  );
}

/* ───────────────────────── Gráfica de líneas ───────────────────────── */

export interface Serie {
  nombre: string;
  valores: (number | null)[];
  color: string;
  grosor?: number;
  discontinua?: boolean;
  /** false quita la etiqueta directa al final de la línea. */
  etiquetar?: boolean;
  relleno?: boolean;
  /**
   * Texto propio en la leyenda, o `false` para no aparecer en ella. Sirve para
   * colapsar un grupo de series del mismo color en una sola entrada: ocho líneas
   * grises idénticas no son ocho entradas de leyenda, son una.
   */
  enLeyenda?: string | false;
}

export function GraficaLineas({
  etiquetasX,
  series,
  alto = 300,
  ancho = 760,
  formatoY = (v: number) => String(v),
  formatoGlobo,
  escalaLog = false,
  lineaCero,
  margenes = MARGEN,
  tituloY,
}: {
  etiquetasX: string[];
  series: Serie[];
  alto?: number;
  ancho?: number;
  formatoY?: (v: number) => string;
  formatoGlobo?: (v: number) => string;
  escalaLog?: boolean;
  lineaCero?: number;
  margenes?: Margenes;
  tituloY?: string;
}) {
  const m = margenes;
  const n = etiquetasX.length;
  const { estado, ref, mover, salir } = usePuntero(n, ancho, m);

  const { ex, ey, min, max } = useMemo(() => {
    const todos = series.flatMap((s) => s.valores.filter((v): v is number => v != null && Number.isFinite(v)));
    let lo = Math.min(...todos);
    let hi = Math.max(...todos);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      lo = 0;
      hi = 1;
    }
    if (escalaLog) lo = Math.max(lo, 1e-9);
    const holgura = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
    const minV = escalaLog ? lo / 1.06 : lo - holgura;
    const maxV = escalaLog ? hi * 1.06 : hi + holgura;
    const t = escalaLog ? (v: number) => Math.log10(Math.max(v, 1e-9)) : (v: number) => v;
    const eyBase = escala(t(minV), t(maxV), alto - m.abajo, m.arriba);
    return {
      ex: escala(0, Math.max(n - 1, 1), m.izquierda, ancho - m.derecha),
      ey: (v: number) => eyBase(t(v)),
      min: minV,
      max: maxV,
    };
  }, [series, n, alto, ancho, m, escalaLog]);

  const marcasY = useMemo(() => {
    if (!escalaLog) return marcas(min, max, 5);
    const salida: number[] = [];
    for (let p = Math.floor(Math.log10(min)); p <= Math.ceil(Math.log10(max)); p++) {
      for (const k of [1, 2, 5]) {
        const v = k * Math.pow(10, p);
        if (v >= min && v <= max) salida.push(v);
      }
    }
    return salida.length > 1 ? salida : marcas(min, max, 4);
  }, [min, max, escalaLog]);

  const pasoX = Math.max(1, Math.ceil(n / 7));
  const conLeyenda = series.length >= 2;

  const trazo = (s: Serie): string => {
    let d = "";
    let abierto = false;
    s.valores.forEach((v, i) => {
      if (v == null || !Number.isFinite(v)) {
        abierto = false;
        return;
      }
      d += `${abierto ? "L" : "M"}${ex(i).toFixed(2)} ${ey(v).toFixed(2)} `;
      abierto = true;
    });
    return d;
  };

  const fmtGlobo = formatoGlobo ?? formatoY;

  return (
    <div className="lienzo">
      <svg
        ref={ref}
        className="grafica"
        viewBox={`0 0 ${ancho} ${alto}`}
        onPointerMove={mover}
        onPointerLeave={salir}
        role="img"
        aria-label={`Gráfica de líneas con ${series.length} series`}
      >
        {marcasY.map((v) => (
          <g key={v}>
            <line className="reja" x1={m.izquierda} x2={ancho - m.derecha} y1={ey(v)} y2={ey(v)} />
            <text x={m.izquierda - 8} y={ey(v)} textAnchor="end" dominantBaseline="middle">
              {formatoY(v)}
            </text>
          </g>
        ))}
        {lineaCero != null && lineaCero >= min && lineaCero <= max && (
          <line
            x1={m.izquierda}
            x2={ancho - m.derecha}
            y1={ey(lineaCero)}
            y2={ey(lineaCero)}
            stroke="var(--tinta-3)"
            strokeWidth={1.2}
            strokeDasharray="4 4"
          />
        )}

        {etiquetasX.map((e, i) =>
          i % pasoX === 0 || i === n - 1 ? (
            <text key={i} x={ex(i)} y={alto - m.abajo + 16} textAnchor="middle">
              {e}
            </text>
          ) : null
        )}
        <line className="eje-linea" x1={m.izquierda} x2={ancho - m.derecha} y1={alto - m.abajo} y2={alto - m.abajo} />

        {series.map((s) =>
          s.relleno ? (
            <path
              key={`r-${s.nombre}`}
              d={`${trazo(s)}L${ex(n - 1)} ${alto - m.abajo} L${ex(0)} ${alto - m.abajo} Z`}
              fill={s.color}
              opacity={0.1}
            />
          ) : null
        )}
        {series.map((s) => (
          <path
            key={s.nombre}
            d={trazo(s)}
            fill="none"
            stroke={s.color}
            strokeWidth={s.grosor ?? 2}
            strokeDasharray={s.discontinua ? "7 4" : undefined}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ))}

        {/* Etiqueta directa al final: la identidad no depende sólo del color.
            Si dos series terminan muy cerca, se separan verticalmente para que
            las dos queden legibles. */}
        {(() => {
          const etiquetadas = series
            .map((s) => {
              if (s.etiquetar === false) return null;
              const ultimo = [...s.valores]
                .reverse()
                .find((v): v is number => v != null && Number.isFinite(v));
              return ultimo == null ? null : { s, y: ey(ultimo) };
            })
            .filter((v): v is { s: Serie; y: number } => v !== null)
            .sort((a, b) => a.y - b.y);
          for (let i = 1; i < etiquetadas.length; i++) {
            const min = etiquetadas[i - 1].y + 13;
            if (etiquetadas[i].y < min) etiquetadas[i].y = min;
          }
          return etiquetadas.map(({ s, y }) => (
            <text
              key={`e-${s.nombre}`}
              className="etiqueta-serie"
              x={ancho - m.derecha + 7}
              y={y}
              dominantBaseline="middle"
              fill={s.color}
            >
              {s.nombre}
            </text>
          ));
        })()}

        {estado && (
          <>
            <line
              x1={ex(estado.i)}
              x2={ex(estado.i)}
              y1={m.arriba}
              y2={alto - m.abajo}
              stroke="var(--tinta-3)"
              strokeWidth={1}
            />
            {series.map((s) => {
              const v = s.valores[estado.i];
              if (v == null || !Number.isFinite(v)) return null;
              return (
                <circle
                  key={`p-${s.nombre}`}
                  cx={ex(estado.i)}
                  cy={ey(v)}
                  r={4.5}
                  fill={s.color}
                  stroke="var(--superficie)"
                  strokeWidth={2}
                />
              );
            })}
          </>
        )}
        {tituloY && (
          <text x={4} y={m.arriba - 2} textAnchor="start" fontSize={10}>
            {tituloY}
          </text>
        )}
      </svg>

      {estado && (
        <Globo x={estado.x} y={estado.y}>
          <b>{etiquetasX[estado.i]}</b>
          {series.filter((s) => s.enLeyenda !== false).map((s) => {
            const v = s.valores[estado.i];
            if (v == null || !Number.isFinite(v)) return null;
            return (
              <div className="sugerencia-fila" key={`g-${s.nombre}`}>
                <span style={{ color: s.color }}>{s.nombre}</span>
                <span>{fmtGlobo(v)}</span>
              </div>
            );
          })}
        </Globo>
      )}

      {conLeyenda && (
        <div className="leyenda">
          {series
            .filter((s) => s.enLeyenda !== false)
            .map((s) => (
              <span className="leyenda-punto" key={`l-${s.nombre}`}>
                <span
                  className="leyenda-cuadro"
                  style={{
                    background: s.discontinua
                      ? `repeating-linear-gradient(90deg, ${s.color} 0 4px, transparent 4px 7px)`
                      : s.color,
                  }}
                />
                {typeof s.enLeyenda === "string" ? s.enLeyenda : s.nombre}
              </span>
            ))}
        </div>
      )}
    </div>
  );
}

/* ─────────────────── Gráfica de bandas (abanico) ─────────────────── */

export function GraficaBandas({
  etiquetasX,
  bandas,
  central,
  color,
  alto = 300,
  ancho = 760,
  formatoY,
  formatoGlobo,
  referencia,
  margenes = MARGEN,
}: {
  etiquetasX: string[];
  /** De la banda más externa a la más interna; cada una es [inferior, superior]. */
  bandas: { inferior: number[]; superior: number[]; etiqueta: string; opacidad: number }[];
  central: number[];
  color: string;
  alto?: number;
  ancho?: number;
  formatoY: (v: number) => string;
  formatoGlobo?: (v: number) => string;
  referencia?: { valor: number; etiqueta: string };
  margenes?: Margenes;
}) {
  const m = margenes;
  const n = etiquetasX.length;
  const { estado, ref, mover, salir } = usePuntero(n, ancho, m);

  const { ex, ey, min, max } = useMemo(() => {
    const todos = [...bandas.flatMap((b) => [...b.inferior, ...b.superior]), ...central];
    if (referencia) todos.push(referencia.valor);
    const lo = Math.min(...todos);
    const hi = Math.max(...todos);
    const holgura = (hi - lo) * 0.07 || 1;
    return {
      ex: escala(0, Math.max(n - 1, 1), m.izquierda, ancho - m.derecha),
      ey: escala(lo - holgura, hi + holgura, alto - m.abajo, m.arriba),
      min: lo - holgura,
      max: hi + holgura,
    };
  }, [bandas, central, referencia, n, alto, ancho, m]);

  const area = (inf: number[], sup: number[]): string => {
    const arriba = sup.map((v, i) => `${i === 0 ? "M" : "L"}${ex(i).toFixed(2)} ${ey(v).toFixed(2)}`).join(" ");
    const abajo = [...inf]
      .map((v, i) => ({ v, i }))
      .reverse()
      .map(({ v, i }) => `L${ex(i).toFixed(2)} ${ey(v).toFixed(2)}`)
      .join(" ");
    return `${arriba} ${abajo} Z`;
  };

  const fmtG = formatoGlobo ?? formatoY;

  return (
    <div className="lienzo">
      <svg
        ref={ref}
        className="grafica"
        viewBox={`0 0 ${ancho} ${alto}`}
        onPointerMove={mover}
        onPointerLeave={salir}
        role="img"
        aria-label="Abanico de proyección del capital"
      >
        {marcas(min, max, 5).map((v) => (
          <g key={v}>
            <line className="reja" x1={m.izquierda} x2={ancho - m.derecha} y1={ey(v)} y2={ey(v)} />
            <text x={m.izquierda - 8} y={ey(v)} textAnchor="end" dominantBaseline="middle">
              {formatoY(v)}
            </text>
          </g>
        ))}

        {bandas.map((b) => (
          <path key={b.etiqueta} d={area(b.inferior, b.superior)} fill={color} opacity={b.opacidad} />
        ))}

        {referencia && (
          <>
            <line
              x1={m.izquierda}
              x2={ancho - m.derecha}
              y1={ey(referencia.valor)}
              y2={ey(referencia.valor)}
              stroke="var(--tinta-3)"
              strokeWidth={1.4}
              strokeDasharray="5 4"
            />
            <text x={m.izquierda + 4} y={ey(referencia.valor) - 6} fontSize={10}>
              {referencia.etiqueta}
            </text>
          </>
        )}

        <path
          d={central.map((v, i) => `${i === 0 ? "M" : "L"}${ex(i).toFixed(2)} ${ey(v).toFixed(2)}`).join(" ")}
          fill="none"
          stroke={color}
          strokeWidth={2.4}
          strokeLinecap="round"
        />

        {/* Si las etiquetas vienen con huecos (una por año), se dibujan las que
            tienen texto; si vienen todas llenas, se muestrea una de cada k. */}
        {(() => {
          const conTexto = etiquetasX.filter((e) => e !== "").length;
          const muestrear = conTexto > n * 0.6;
          const paso = Math.max(1, Math.ceil(n / 7));
          return etiquetasX.map((e, i) =>
            e !== "" && (!muestrear || i % paso === 0 || i === n - 1) ? (
              <text key={i} x={ex(i)} y={alto - m.abajo + 16} textAnchor="middle">
                {e}
              </text>
            ) : null
          );
        })()}
        <line className="eje-linea" x1={m.izquierda} x2={ancho - m.derecha} y1={alto - m.abajo} y2={alto - m.abajo} />

        {estado && (
          <>
            <line
              x1={ex(estado.i)}
              x2={ex(estado.i)}
              y1={m.arriba}
              y2={alto - m.abajo}
              stroke="var(--tinta-3)"
              strokeWidth={1}
            />
            <circle
              cx={ex(estado.i)}
              cy={ey(central[estado.i])}
              r={4.5}
              fill={color}
              stroke="var(--superficie)"
              strokeWidth={2}
            />
          </>
        )}
      </svg>

      {estado && (
        <Globo x={estado.x} y={estado.y}>
          <b>{etiquetasX[estado.i] || "en el camino"}</b>
          <div className="sugerencia-fila">
            <span>mediana</span>
            <span>{fmtG(central[estado.i])}</span>
          </div>
          {bandas.map((b) => (
            <div className="sugerencia-fila" key={b.etiqueta}>
              <span>{b.etiqueta}</span>
              <span>
                {fmtG(b.inferior[estado.i])} a {fmtG(b.superior[estado.i])}
              </span>
            </div>
          ))}
        </Globo>
      )}
    </div>
  );
}

/* ───────────────────── Barras horizontales ───────────────────── */

export function BarrasHorizontales({
  datos,
  formato,
  alto,
  anchoEtiqueta = 190,
  ancho = 560,
}: {
  datos: { etiqueta: string; valor: number; color: string; sub?: string }[];
  formato: (v: number) => string;
  alto?: number;
  anchoEtiqueta?: number;
  ancho?: number;
}) {
  const altoFila = 26;
  const h = alto ?? datos.length * altoFila + 14;
  const max = Math.max(...datos.map((d) => Math.abs(d.valor)), 1e-9);
  const hayNeg = datos.some((d) => d.valor < 0);
  // Con valores negativos el cero va al centro de la zona de dibujo, y se deja
  // un canal de 46 px a cada lado para que la cifra nunca pise la etiqueta de
  // categoría ni se salga del lienzo.
  const canal = 46;
  const zona = ancho - anchoEtiqueta - canal * 2;
  const x0 = hayNeg ? anchoEtiqueta + canal + zona / 2 : anchoEtiqueta;
  const util = hayNeg ? zona / 2 : ancho - anchoEtiqueta - canal - 22;

  return (
    <svg className="grafica" viewBox={`0 0 ${ancho} ${h}`} role="img" aria-label="Gráfica de barras">
      {datos.map((d, i) => {
        const y = i * altoFila + 7;
        const w = (Math.abs(d.valor) / max) * util;
        const x = d.valor >= 0 ? x0 : x0 - w;
        return (
          <g key={d.etiqueta}>
            <text x={anchoEtiqueta - 10} y={y + altoFila / 2 - 3} textAnchor="end" dominantBaseline="middle" fill="var(--tinta-2)">
              {d.etiqueta.length > 34 ? `${d.etiqueta.slice(0, 33)}…` : d.etiqueta}
            </text>
            {/* Extremo de dato redondeado 4px, anclado a la línea base */}
            <rect x={x} y={y} width={Math.max(w, 2)} height={altoFila - 11} rx={3} fill={d.color} />
            <text
              x={d.valor >= 0 ? x + w + 7 : x - 7}
              y={y + altoFila / 2 - 3}
              textAnchor={d.valor >= 0 ? "start" : "end"}
              dominantBaseline="middle"
              fill="var(--tinta)"
              fontWeight={600}
            >
              {formato(d.valor)}
            </text>
          </g>
        );
      })}
      {hayNeg && <line x1={x0} x2={x0} y1={0} y2={h} stroke="var(--tinta)" strokeWidth={1.2} />}
    </svg>
  );
}

/* ───────────────────── Barras verticales con signo ───────────────────── */

export function BarrasSigno({
  etiquetas,
  valores,
  formato,
  media,
  alto = 190,
  ancho = 700,
}: {
  etiquetas: string[];
  valores: number[];
  formato: (v: number) => string;
  media?: number;
  alto?: number;
  ancho?: number;
}) {
  const m = { arriba: 12, derecha: 46, abajo: 26, izquierda: 48 };
  const { estado, ref, mover, salir } = usePuntero(valores.length, ancho, m);
  const max = Math.max(...valores.map(Math.abs), 1e-9) * 1.12;
  const ey = escala(-max, max, alto - m.abajo, m.arriba);
  const util = ancho - m.izquierda - m.derecha;
  const w = Math.max(2, (util / valores.length) * 0.66);
  const ex = (i: number) => m.izquierda + (util / valores.length) * (i + 0.5);

  return (
    <div className="lienzo">
      <svg
        ref={ref}
        className="grafica"
        viewBox={`0 0 ${ancho} ${alto}`}
        onPointerMove={mover}
        onPointerLeave={salir}
        role="img"
        aria-label="Barras con signo"
      >
        {marcas(-max, max, 4).map((v) => (
          <g key={v}>
            <line className="reja" x1={m.izquierda} x2={ancho - m.derecha} y1={ey(v)} y2={ey(v)} />
            <text x={m.izquierda - 7} y={ey(v)} textAnchor="end" dominantBaseline="middle">
              {formato(v)}
            </text>
          </g>
        ))}
        {valores.map((v, i) => (
          <rect
            key={i}
            x={ex(i) - w / 2}
            y={v >= 0 ? ey(v) : ey(0)}
            width={w}
            height={Math.max(1.5, Math.abs(ey(v) - ey(0)))}
            rx={2}
            fill={v >= 0 ? "var(--bien)" : "var(--mal)"}
            opacity={estado && estado.i === i ? 1 : 0.68}
          />
        ))}
        <line x1={m.izquierda} x2={ancho - m.derecha} y1={ey(0)} y2={ey(0)} stroke="var(--tinta)" strokeWidth={1.2} />
        {media != null && (
          <>
            <line
              x1={m.izquierda}
              x2={ancho - m.derecha}
              y1={ey(media)}
              y2={ey(media)}
              stroke="var(--acento)"
              strokeWidth={1.8}
              strokeDasharray="6 3"
            />
            <text x={ancho - m.derecha + 5} y={ey(media)} dominantBaseline="middle" fill="var(--acento)" fontWeight={700}>
              media
            </text>
          </>
        )}
        {etiquetas.map((e, i) =>
          i % Math.max(1, Math.ceil(etiquetas.length / 6)) === 0 ? (
            <text key={i} x={ex(i)} y={alto - m.abajo + 15} textAnchor="middle">
              {e}
            </text>
          ) : null
        )}
      </svg>
      {estado && valores[estado.i] != null && (
        <Globo x={estado.x} y={estado.y}>
          <b>{etiquetas[estado.i]}</b>
          <div className="sugerencia-fila">
            <span>valor</span>
            <span>{formato(valores[estado.i])}</span>
          </div>
        </Globo>
      )}
    </div>
  );
}

/* ───────────────────── Dispersión (frontera) ───────────────────── */

export interface Punto {
  x: number;
  y: number;
  etiqueta?: string;
  color: string;
  tamano?: number;
  forma?: "circulo" | "rombo" | "cruz";
  resaltar?: boolean;
}

export function GraficaDispersion({
  curva,
  puntos,
  alto = 380,
  ancho = 700,
  formatoX,
  formatoY,
  tituloX,
  tituloY,
  lineaCapital,
}: {
  curva?: { x: number; y: number }[];
  puntos: Punto[];
  alto?: number;
  ancho?: number;
  formatoX: (v: number) => string;
  formatoY: (v: number) => string;
  tituloX: string;
  tituloY: string;
  lineaCapital?: { desdeY: number; pendiente: number; color: string };
}) {
  const m = { arriba: 16, derecha: 22, abajo: 46, izquierda: 58 };
  const [activo, setActivo] = useState<number | null>(null);
  const ref = useRef<SVGSVGElement | null>(null);
  const [pos, setPos] = useState<{ x: number; y: number } | null>(null);

  // El eje X se acota al rango donde vive la frontera y el portafolio del
  // usuario. Un activo muy volátil (aquí uno pasa de 130% anual) estiraría la
  // escala hasta aplastar todo lo demás contra el margen izquierdo. Los puntos
  // que quedan fuera se dibujan en el borde con un marcador de recorte.
  const curvaX = (curva ?? []).map((c) => c.x);
  const refX = [...curvaX, ...puntos.filter((p) => p.resaltar).map((p) => p.x)];
  const limiteNatural = Math.max(...puntos.map((p) => p.x), 0) * 1.08;
  const maxX = refX.length
    ? Math.min(limiteNatural, Math.max(...refX) * 1.75)
    : limiteNatural;
  const todosY = [...puntos.filter((p) => p.x <= maxX).map((p) => p.y),
                  ...(curva ?? []).map((c) => c.y)];
  if (lineaCapital) todosY.push(lineaCapital.desdeY);
  const minY = Math.min(...todosY, 0);
  const maxY = Math.max(...todosY) * 1.1;
  const ex = escala(0, maxX, m.izquierda, ancho - m.derecha);
  const ey = escala(minY, maxY, alto - m.abajo, m.arriba);

  const recortados = puntos.filter((p) => p.x > maxX);

  const marca = (p: Punto, i: number) => {
    const s = p.tamano ?? 7;
    if (p.x > maxX) return null;
    const comun = {
      fill: p.color,
      stroke: "var(--superficie)",
      strokeWidth: 2,
      onPointerEnter: (e: React.PointerEvent) => {
        const caja = ref.current?.getBoundingClientRect();
        if (caja) setPos({ x: e.clientX - caja.left, y: e.clientY - caja.top });
        setActivo(i);
      },
      onPointerLeave: () => setActivo(null),
      style: { cursor: "pointer" as const },
    };
    if (p.forma === "rombo")
      return <rect key={i} x={ex(p.x) - s} y={ey(p.y) - s} width={s * 2} height={s * 2} transform={`rotate(45 ${ex(p.x)} ${ey(p.y)})`} rx={1.5} {...comun} />;
    if (p.forma === "cruz")
      return (
        <g key={i} {...comun}>
          <rect x={ex(p.x) - s} y={ey(p.y) - s / 2.6} width={s * 2} height={s / 1.3} rx={1.5} />
          <rect x={ex(p.x) - s / 2.6} y={ey(p.y) - s} width={s / 1.3} height={s * 2} rx={1.5} />
        </g>
      );
    return <circle key={i} cx={ex(p.x)} cy={ey(p.y)} r={s} {...comun} />;
  };

  return (
    <div className="lienzo">
      <svg ref={ref} className="grafica" viewBox={`0 0 ${ancho} ${alto}`} role="img" aria-label="Dispersión riesgo-rendimiento">
        {marcas(minY, maxY, 5).map((v) => (
          <g key={`y${v}`}>
            <line className="reja" x1={m.izquierda} x2={ancho - m.derecha} y1={ey(v)} y2={ey(v)} />
            <text x={m.izquierda - 8} y={ey(v)} textAnchor="end" dominantBaseline="middle">
              {formatoY(v)}
            </text>
          </g>
        ))}
        {marcas(0, maxX, 5).map((v) => (
          <text key={`x${v}`} x={ex(v)} y={alto - m.abajo + 16} textAnchor="middle">
            {formatoX(v)}
          </text>
        ))}
        <line className="eje-linea" x1={m.izquierda} x2={ancho - m.derecha} y1={alto - m.abajo} y2={alto - m.abajo} />

        {lineaCapital && (
          <line
            x1={ex(0)}
            y1={ey(lineaCapital.desdeY)}
            x2={ex(maxX)}
            y2={ey(lineaCapital.desdeY + lineaCapital.pendiente * maxX)}
            stroke={lineaCapital.color}
            strokeWidth={1.6}
            strokeDasharray="6 4"
            opacity={0.85}
          />
        )}

        {curva && curva.length > 1 && (
          <path
            d={curva.map((c, i) => `${i === 0 ? "M" : "L"}${ex(c.x).toFixed(2)} ${ey(c.y).toFixed(2)}`).join(" ")}
            fill="none"
            stroke="var(--tinta)"
            strokeWidth={2.2}
            strokeLinecap="round"
          />
        )}

        {puntos.map(marca)}
        {recortados.map((p, i) => {
          // El punto puede salirse también por arriba: se sujeta al área útil
          // para que la punta de flecha no flote fuera de la gráfica.
          const y = Math.max(m.arriba + 7, Math.min(alto - m.abajo - 7, ey(p.y)));
          return (
            <g key={`rec${i}`} opacity={0.85}>
              <path
                d={`M${ancho - m.derecha - 10} ${y - 6} l9 6 l-9 6 z`}
                fill={p.color}
              />
            </g>
          );
        })}
        {puntos.map((p, i) =>
          p.etiqueta && p.resaltar && p.x <= maxX ? (
            <text key={`t${i}`} x={ex(p.x)} y={ey(p.y) - (p.tamano ?? 7) - 7} textAnchor="middle" fontWeight={700} fill={p.color} fontSize={10.5}>
              {p.etiqueta}
            </text>
          ) : null
        )}

        <text x={(ancho + m.izquierda) / 2} y={alto - 6} textAnchor="middle" fill="var(--tinta-2)" fontSize={11}>
          {tituloX}
        </text>
        <text x={12} y={m.arriba + 4} textAnchor="start" fill="var(--tinta-2)" fontSize={11}>
          {tituloY}
        </text>
        {recortados.length > 0 && (
          <text
            x={ancho - m.derecha}
            y={alto - m.abajo - 6}
            textAnchor="end"
            fill="var(--tinta-3)"
            fontSize={9.5}
          >
            {recortados.length === 1
              ? `${recortados[0].etiqueta?.split(" ")[0]} queda fuera de escala →`
              : `${recortados.length} activos fuera de escala →`}
          </text>
        )}
      </svg>
      {activo != null && pos && puntos[activo].etiqueta && (
        <Globo x={pos.x} y={pos.y}>
          <b>{puntos[activo].etiqueta}</b>
          <div className="sugerencia-fila">
            <span>riesgo</span>
            <span>{formatoX(puntos[activo].x)}</span>
          </div>
          <div className="sugerencia-fila">
            <span>rendimiento</span>
            <span>{formatoY(puntos[activo].y)}</span>
          </div>
        </Globo>
      )}
    </div>
  );
}
