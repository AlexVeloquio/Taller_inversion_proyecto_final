/**
 * La barra de capital: el elemento protagonista de la página.
 *
 * Muestra el capital del usuario repartido en segmentos, uno por activo,
 * agrupados y coloreados por sector, con el efectivo en CETES al final marcado
 * con trama diagonal. La trama no es decoración: el efectivo no es un sector
 * más, es la ausencia de inversión, y conviene que se lea distinto. Además
 * funciona como codificación secundaria para quien no distingue los colores.
 *
 * Al mover el deslizador de riesgo, los segmentos cambian de ancho con una
 * transición de 320 ms. Es la única animación no provocada por el usuario de
 * toda la interfaz, y existe porque el cambio de proporciones ES la información:
 * ver encogerse el bloque de CETES mientras crece el de renta variable explica
 * el modelo mejor que cualquier texto.
 */
import { Posicion } from "../api";
import { colorSector, dinero, pct } from "../formato";

export function BarraCapital({
  posiciones,
  efectivo,
  monto,
}: {
  posiciones: Posicion[];
  efectivo: number;
  monto: number;
}) {
  // Orden: por sector y, dentro de cada sector, de mayor a menor peso. Así los
  // bloques de un mismo color quedan juntos y la lectura por sector es directa.
  const visibles = posiciones.filter((p) => p.peso > 0.0005);
  const orden = [...visibles].sort(
    (a, b) => a.sector.localeCompare(b.sector) || b.peso - a.peso
  );
  const sectores = [...new Set(orden.map((p) => p.sector))];

  return (
    <div>
      <div
        className="barra-capital"
        role="img"
        aria-label={`Reparto del capital: ${orden
          .map((p) => `${p.ticker} ${pct(p.peso, 1)}`)
          .join(", ")}, efectivo en CETES ${pct(efectivo, 1)}`}
      >
        {orden.map((p) => (
          <div
            key={p.ticker}
            className="barra-seg"
            style={{
              flex: `0 0 ${(p.peso * 100).toFixed(3)}%`,
              background: colorSector(p.sector),
            }}
            title={`${p.ticker} · ${p.nombre}\n${pct(p.peso, 1)} · ${dinero(p.monto)}`}
          >
            {/* El sufijo de mercado (-DE, -JP, -KR) se quita dentro de la barra:
                "005930-KR" no cabe en un segmento del 6% y se cortaba a media
                palabra. El ticker completo sigue en la tabla y en el título. */}
            {p.peso > 0.042 && (
              <span className="barra-seg-texto">{p.ticker.split("-")[0]}</span>
            )}
          </div>
        ))}
        {efectivo > 0.004 && (
          <div
            className="barra-seg efectivo"
            style={{
              flex: `0 0 ${(efectivo * 100).toFixed(3)}%`,
              background: "var(--efectivo)",
            }}
            title={`Efectivo en CETES\n${pct(efectivo, 1)} · ${dinero(efectivo * monto)}`}
          >
            {efectivo > 0.07 && (
              <span className="barra-seg-texto">CETES {pct(efectivo, 0)}</span>
            )}
          </div>
        )}
      </div>

      <div className="leyenda">
        {sectores.map((s) => {
          const total = orden
            .filter((p) => p.sector === s)
            .reduce((a, b) => a + b.peso, 0);
          return (
            <span className="leyenda-punto" key={s}>
              <span className="leyenda-cuadro" style={{ background: colorSector(s) }} />
              {s} <b style={{ color: "var(--tinta)" }}>{pct(total, 0)}</b>
            </span>
          );
        })}
        {efectivo > 0.004 && (
          <span className="leyenda-punto">
            <span
              className="leyenda-cuadro"
              style={{
                background: "var(--efectivo)",
                backgroundImage:
                  "repeating-linear-gradient(45deg, transparent 0 2px, rgba(14,26,43,.25) 2px 4px)",
              }}
            />
            Efectivo en CETES <b style={{ color: "var(--tinta)" }}>{pct(efectivo, 0)}</b>
          </span>
        )}
      </div>
    </div>
  );
}
