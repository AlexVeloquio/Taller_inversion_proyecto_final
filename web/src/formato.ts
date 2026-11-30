/** Formato de números y colores de sector, en un solo lugar. */

const MXN = new Intl.NumberFormat("es-MX", {
  style: "currency",
  currency: "MXN",
  maximumFractionDigits: 0,
});
const MXN_CENT = new Intl.NumberFormat("es-MX", {
  style: "currency",
  currency: "MXN",
  maximumFractionDigits: 2,
});
const NUM = new Intl.NumberFormat("es-MX", { maximumFractionDigits: 0 });

export const dinero = (v: number | null | undefined): string =>
  v == null || !Number.isFinite(v) ? "—" : MXN.format(v);

export const dineroCent = (v: number | null | undefined): string =>
  v == null || !Number.isFinite(v) ? "—" : MXN_CENT.format(v);

/** Montos grandes en forma compacta: 1.2 M, 850 k. Para cifras de titular. */
export function dineroCorto(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  if (abs >= 1e9) return `$${(v / 1e9).toLocaleString("es-MX", { maximumFractionDigits: 2 })} MM`;
  if (abs >= 1e6) return `$${(v / 1e6).toLocaleString("es-MX", { maximumFractionDigits: 2 })} M`;
  if (abs >= 1e4) return `$${(v / 1e3).toLocaleString("es-MX", { maximumFractionDigits: 0 })} k`;
  return MXN.format(v);
}

export const numero = (v: number | null | undefined): string =>
  v == null || !Number.isFinite(v) ? "—" : NUM.format(v);

export function pct(v: number | null | undefined, dec = 1): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${(v * 100).toLocaleString("es-MX", {
    minimumFractionDigits: dec,
    maximumFractionDigits: dec,
  })}%`;
}

export function pctSigno(v: number | null | undefined, dec = 1): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const s = pct(v, dec);
  return v > 0 ? `+${s}` : s;
}

export function razon(v: number | null | undefined, dec = 2): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return v.toLocaleString("es-MX", { minimumFractionDigits: dec, maximumFractionDigits: dec });
}

export function fechaCorta(iso: string): string {
  const [a, m] = iso.split("-");
  const meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];
  return `${meses[Number(m) - 1]} ${a.slice(2)}`;
}

export function fechaLarga(iso: string): string {
  const d = new Date(`${iso}T12:00:00Z`);
  return d.toLocaleDateString("es-MX", { day: "numeric", month: "long", year: "numeric" });
}

/** Color por sector, leído de las variables CSS para que el tema oscuro funcione solo. */
export function colorSector(sector: string): string {
  const mapa: Record<string, string> = {
    Tecnología: "var(--sector-tecnologia)",
    Industrial: "var(--sector-industrial)",
    Defensa: "var(--sector-defensa)",
    Alternativo: "var(--acento)",
  };
  return mapa[sector] ?? "var(--tinta-3)";
}

export const SECTORES = ["Tecnología", "Industrial", "Defensa"] as const;

/** Nombre corto del país, para las tablas estrechas. */
export function paisCorto(pais: string): string {
  return pais.replace(" (SIC)", "").replace("Corea del Sur", "Corea");
}
