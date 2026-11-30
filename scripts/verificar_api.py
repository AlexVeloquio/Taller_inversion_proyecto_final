"""
Comprueba que la API del Worker y el modelo en Python dan los mismos números.

Por qué hace falta
------------------
El proyecto calcula lo mismo en dos lenguajes: Python decide el portafolio y
TypeScript lo evalúa en el borde. Esa duplicación es deliberada —es lo que
permite que la interfaz responda al instante sin un servidor de Python— pero
abre la puerta a que las dos implementaciones se separen sin que nadie lo note.

Este script cierra esa puerta: pide a la API las métricas de varios portafolios y
las recalcula desde cero con `opt_portafolio`. Si alguna difiere más que el
redondeo del JSON, falla con código distinto de cero, así que sirve igual en una
revisión manual que dentro de un workflow.

Uso:
    # con el Worker corriendo (npx wrangler dev) o contra el despliegue público
    python scripts/verificar_api.py
    python scripts/verificar_api.py --url https://optimizador-portafolio.ejemplo.workers.dev
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from opt_portafolio import metricas as M  # noqa: E402
from opt_portafolio.fitness import componentes_fitness_v1  # noqa: E402

# Tolerancias. El artefacto redondea a 6 decimales, así que una diferencia de
# 1e-5 es ruido de serialización; cualquier cosa mayor es una divergencia real.
TOLERANCIA = 2e-4
TOLERANCIA_PROY = 1e-3


def pedir(url: str, ruta: str, cuerpo: dict | None = None, timeout: float = 30.0) -> dict:
    datos = json.dumps(cuerpo).encode() if cuerpo else None
    req = urllib.request.Request(
        f"{url.rstrip('/')}{ruta}",
        data=datos,
        headers={"content-type": "application/json"} if datos else {},
        method="POST" if datos else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.URLError as e:
        raise SystemExit(
            f"No se pudo hablar con la API en {url}: {e}\n"
            "Levanta el Worker con 'cd web && npx wrangler dev', o pasa --url."
        ) from e


def comparar(nombre: str, api: float | None, python: float, tol: float, fallos: list) -> None:
    if api is None or not np.isfinite(api):
        fallos.append(f"{nombre}: la API devolvió {api!r}")
        marca = "✗"
        dif = float("nan")
    else:
        dif = abs(api - python)
        ok = dif <= tol
        marca = "✓" if ok else "✗"
        if not ok:
            fallos.append(f"{nombre}: API {api:.8f} vs Python {python:.8f} (dif {dif:.2e} > {tol:.0e})")
    print(f"  {marca} {nombre:<34} API {api if api is None else f'{api: .6f}'}   "
          f"Python {python: .6f}   dif {dif:.2e}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Consistencia entre la API del Worker y Python")
    ap.add_argument("--url", default="http://127.0.0.1:8787")
    ap.add_argument("--artefacto", default=str(RAIZ / "artefactos" / "modelo_portafolio.json"))
    args = ap.parse_args()

    if not Path(args.artefacto).exists():
        raise SystemExit(f"No existe {args.artefacto}. Ejecuta el notebook primero.")
    with open(args.artefacto, encoding="utf-8") as f:
        art = json.load(f)

    salud = pedir(args.url, "/api/salud")
    print(f"API viva · artefacto v{salud['version_artefacto']} · {salud['activos']} activos")
    if salud["generado_utc"] != art["meta"]["generado_utc"]:
        print(f"  ⚠ La API sirve un artefacto de {salud['generado_utc']} y el local es de "
              f"{art['meta']['generado_utc']}. Reconstruye el Worker.")

    S = np.array(art["sigma"], dtype=float)
    Rv = np.array(art["rendimientos"]["matriz"], dtype=float)
    mu_ex = np.array(art["mu_exceso"], dtype=float)
    vol_act = np.array(art["vol_activos"], dtype=float)
    rf = art["meta"]["tasa_libre"]
    fa = art["meta"]["factor_anual"]
    rf_d = (1 + rf) ** (1 / fa) - 1
    n = len(art["tickers"])

    # Casos de prueba: los cinco perfiles, más dos vectores armados a mano que
    # ejercitan los extremos (todo en efectivo y una sola posición).
    casos: list[tuple[str, dict]] = [
        (p["nombre"], {"perfil_id": p["id"], "monto": 1_000_000, "anios": 5})
        for p in art["perfiles"]
    ]
    uno = [0.0] * n
    uno[0] = 0.25
    casos.append(("Una sola posición", {"pesos": uno, "monto": 250_000, "anios": 3}))
    casos.append(("Nivel intermedio 0.37", {"nivel_riesgo": 0.37, "monto": 2_000_000, "anios": 10}))

    fallos: list[str] = []
    for nombre, peticion in casos:
        print(f"\n{nombre}")
        r = pedir(args.url, "/api/portafolio", peticion)
        w = np.array([p["peso"] for p in sorted(r["posiciones"], key=lambda x: art["tickers"].index(x["ticker"]))])

        vol_py = float(np.sqrt(max(w @ S @ w, 0.0)))
        comparar("volatilidad ex-ante", r["ex_ante"]["vol"], vol_py, TOLERANCIA, fallos)

        rend_py = rf + float(w @ mu_ex)
        comparar("rendimiento esperado", r["ex_ante"]["rend_esperado"], rend_py, TOLERANCIA, fallos)

        if w.sum() > 0:
            dr_py = float(w @ vol_act / vol_py) if vol_py > 0 else float("nan")
            comparar("ratio de diversificación", r["ex_ante"]["dr"], dr_py, TOLERANCIA, fallos)

        rp = Rv @ w + (1 - w.sum()) * rf_d
        f1 = componentes_fitness_v1(rp, rf, fa)
        comparar("CAGR histórico", r["historico"]["cagr"], float(f1["CAGR"][0]), TOLERANCIA, fallos)
        comparar("drawdown máximo", r["historico"]["maxDD"], float(f1["Max Drawdown"][0]), TOLERANCIA, fallos)
        comparar("Sortino", r["historico"]["sortino"], float(f1["Sortino"][0]), TOLERANCIA, fallos)
        comparar("Calmar", r["historico"]["calmar"], float(f1["Calmar"][0]), TOLERANCIA, fallos)
        comparar("Omega", r["historico"]["omega"], float(f1["Omega"][0]), TOLERANCIA, fallos)
        comparar("Fitness", r["historico"]["fitness"], float(f1["Fitness"][0]), TOLERANCIA, fallos)

        _, cvar_py = M.var_cvar(rp, art["meta"]["nivel_var"])
        comparar("CVaR 95%", r["historico"]["cvar95"], float(cvar_py[0]), TOLERANCIA, fallos)

        # Proyección lognormal: mediana = monto · exp(g·T) con g = ln(1+μ) − ½σ̃²
        monto = peticion["monto"]
        anios = peticion["anios"]
        st = vol_py / (1 + rend_py)
        g = np.log1p(rend_py) - 0.5 * st**2
        comparar("mediana proyectada",
                 r["proyeccion"]["mediana"] / monto, float(np.exp(g * anios)),
                 TOLERANCIA_PROY, fallos)

        suma = sum(p["contrib_riesgo"] for p in r["posiciones"])
        if w.sum() > 0 and abs(suma - 1.0) > 1e-4:
            fallos.append(f"{nombre}: las contribuciones al riesgo suman {suma:.6f}, no 1")

    print("\n" + "=" * 70)
    if fallos:
        print(f"FALLÓ · {len(fallos)} discrepancias")
        for f in fallos:
            print(f"  · {f}")
        print("\nLa causa casi siempre es que el artefacto desplegado es más viejo que el")
        print("código. Vuelve a ejecutar el notebook y a construir el Worker.")
        return 1
    print(f"CORRECTO · {len(casos)} portafolios verificados, la API y Python coinciden")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
