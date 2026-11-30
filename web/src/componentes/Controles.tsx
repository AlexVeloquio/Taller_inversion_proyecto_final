/**
 * El panel de control: monto, apetito de riesgo y horizonte.
 *
 * El deslizador de riesgo es continuo pero se apoya en cinco portafolios
 * optimizados de verdad. En los puntos intermedios la interfaz interpola entre
 * los dos vecinos y lo dice explícitamente, porque un número que parece
 * optimizado y no lo está es peor que un número con una nota al pie.
 */
import { Perfil } from "../api";
import { dineroCorto, pct } from "../formato";

const MONTOS = [100_000, 500_000, 1_000_000, 5_000_000];
const HORIZONTES = [1, 3, 5, 10];

export function Controles({
  perfiles,
  monto,
  setMonto,
  nivel,
  setNivel,
  anios,
  setAnios,
  volEstimada,
}: {
  perfiles: Perfil[];
  monto: number;
  setMonto: (v: number) => void;
  nivel: number;
  setNivel: (v: number) => void;
  anios: number;
  setAnios: (v: number) => void;
  volEstimada: number | null;
}) {
  const n = perfiles.length;
  const x = nivel * (n - 1);
  const iCercano = Math.round(x);
  const exacto = Math.abs(x - iCercano) < 0.02;
  const perfil = perfiles[iCercano];
  const iBajo = Math.floor(x);
  const iAlto = Math.min(iBajo + 1, n - 1);

  const nombreActual = exacto
    ? perfil.nombre
    : `${perfiles[iBajo].nombre} · ${perfiles[iAlto].nombre}`;

  return (
    <div className="controles">
      <div>
        <label className="control-etiqueta" htmlFor="monto">
          Cuánto quieres invertir
        </label>
        <div className="campo-monto">
          <span>$</span>
          <input
            id="monto"
            type="text"
            inputMode="numeric"
            value={monto.toLocaleString("es-MX")}
            onChange={(e) => {
              const limpio = Number(e.target.value.replace(/[^\d]/g, ""));
              if (Number.isFinite(limpio)) setMonto(Math.min(limpio, 1_000_000_000));
            }}
            onBlur={() => {
              if (monto < 1000) setMonto(1000);
            }}
            aria-describedby="monto-ayuda"
          />
          <span>MXN</span>
        </div>
        <div className="montos-rapidos">
          {MONTOS.map((m) => (
            <button
              key={m}
              type="button"
              className="chip"
              aria-pressed={monto === m}
              onClick={() => setMonto(m)}
            >
              {dineroCorto(m)}
            </button>
          ))}
        </div>
        <p className="control-ayuda" id="monto-ayuda">
          El modelo reparte este monto entre los diez activos y CETES.
        </p>
      </div>

      <div>
        <label className="control-etiqueta" htmlFor="riesgo">
          Cuánto riesgo aceptas
        </label>
        <div className="riesgo-valor">
          <span className="riesgo-nombre">{nombreActual}</span>
          {volEstimada != null && (
            <span className="riesgo-vol">
              volatilidad <b>{pct(volEstimada, 1)}</b>
            </span>
          )}
        </div>
        <input
          id="riesgo"
          type="range"
          min={0}
          max={1}
          step={0.02}
          value={nivel}
          onChange={(e) => setNivel(Number(e.target.value))}
          aria-valuetext={nombreActual}
        />
        <div className="escala-riesgo">
          {perfiles.map((p, i) => (
            <button
              key={p.id}
              type="button"
              aria-current={exacto && i === iCercano}
              onClick={() => setNivel(i / (n - 1))}
              title={p.descripcion}
            >
              {p.nombre}
            </button>
          ))}
        </div>
        <p className="control-ayuda">
          {exacto ? (
            perfil.descripcion
          ) : (
            <>
              Nivel intermedio: los pesos son la mezcla de {perfiles[iBajo].nombre} y{" "}
              {perfiles[iAlto].nombre}, no una optimización propia de este punto.
            </>
          )}
        </p>
      </div>

      <div>
        <label className="control-etiqueta" htmlFor="horizonte">
          Por cuánto tiempo
        </label>
        <div className="segmentado" id="horizonte" role="group" aria-label="Horizonte de inversión">
          {HORIZONTES.map((a) => (
            <button
              key={a}
              type="button"
              aria-pressed={anios === a}
              onClick={() => setAnios(a)}
            >
              {a} {a === 1 ? "año" : "años"}
            </button>
          ))}
        </div>
        <p className="control-ayuda">
          Cuanto más largo el horizonte, más pesa el crecimiento compuesto y menos la
          volatilidad de un año cualquiera.
        </p>
      </div>

      {exacto && (
        <div style={{ borderTop: "1px solid var(--borde)", paddingTop: 16 }}>
          <div className="control-etiqueta" style={{ marginBottom: 6 }}>
            Para quién es este perfil
          </div>
          <p style={{ margin: 0, fontSize: 13, color: "var(--tinta-2)", lineHeight: 1.55 }}>
            {perfil.perfil_inversionista}
          </p>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 10,
              marginTop: 14,
              fontSize: 12,
              color: "var(--tinta-3)",
            }}
          >
            <div>
              Fracción de Kelly
              <div style={{ color: "var(--tinta)", fontWeight: 600, fontSize: 14 }}>
                {perfil.kelly_fraccion.toFixed(2)}
              </div>
            </div>
            <div>
              CVaR máximo diario
              <div style={{ color: "var(--tinta)", fontWeight: 600, fontSize: 14 }}>
                {pct(perfil.cvar_max, 1)}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
