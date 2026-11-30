# Guía de despliegue

De tu computadora a un enlace público en Cloudflare. Son cuatro pasos y la primera
vez toma unos 20 minutos.

> **El camino corto**, si ya tienes cuenta de Cloudflare y el repositorio en GitHub:
> consigue los dos secretos (§2), guárdalos en el repositorio (§3) y empuja a `main`.
> El resto de esta guía explica cada paso con detalle.

---

## Índice

1. [Generar el artefacto del modelo](#1-generar-el-artefacto-del-modelo)
2. [Conseguir las dos credenciales de Cloudflare](#2-conseguir-las-dos-credenciales-de-cloudflare)
3. [Guardar los secretos en GitHub](#3-guardar-los-secretos-en-github)
4. [Desplegar](#4-desplegar)
5. [Probar en tu máquina antes de publicar](#5-probar-en-tu-máquina-antes-de-publicar)
6. [Actualizar el modelo después](#6-actualizar-el-modelo-después)
7. [Cuando algo falla](#7-cuando-algo-falla)
8. [Costos y límites](#8-costos-y-límites)

---

## 1. Generar el artefacto del modelo

El Worker **importa** `artefactos/modelo_portafolio.json` dentro de su código. Sin ese
archivo no compila, así que este paso va primero.

```bash
# desde la raíz del repositorio
pip install -r requirements.txt
jupyter notebook Estrategia_ML_Portafolio.ipynb
```

Ejecuta el notebook completo (en Jupyter: *Kernel → Restart & Run All*). Tarda entre 10 y
15 minutos. La sección §11 escribe tres archivos en `artefactos/`:

| Archivo | Lo necesita el Worker |
|---|---|
| `modelo_portafolio.json` | **Sí.** Es lo que consume la interfaz |
| `modelo_ml.joblib` | No. Es para la API de Python y la auditoría |
| `Resultados_ML.xlsx` | No. Es el reporte del proyecto |

Confirma que quedó bien:

```bash
ls -lh artefactos/modelo_portafolio.json
python3 -c "import json; d=json.load(open('artefactos/modelo_portafolio.json')); print(d['meta']['n_activos'], 'activos ·', len(d['perfiles']), 'perfiles ·', d['meta']['generado_utc'])"
```

**El artefacto se versiona en Git.** Es la única forma de que GitHub Actions pueda
construir el Worker sin tener que instalar Python y reentrenar el modelo en cada
despliegue.

```bash
git add artefactos/modelo_portafolio.json
git commit -m "Actualiza el artefacto del modelo"
```

---

## 2. Conseguir las dos credenciales de Cloudflare

Necesitas exactamente dos valores. Los dos salen del panel de Cloudflare.

### 2.1 El identificador de cuenta

1. Entra a <https://dash.cloudflare.com> (crea la cuenta si no tienes; el plan gratuito
   alcanza de sobra).
2. En el menú de la izquierda, abre **Compute (Workers)**.
3. En la columna derecha de esa página busca **Account ID** y cópialo.

Es una cadena de 32 caracteres hexadecimales, algo como
`8f4c2a91d7e3b5064a2f1c8e9d7b3a52`.

> Si no ves el **Account ID** ahí, está también en la URL cuando navegas el panel:
> `dash.cloudflare.com/<account-id>/workers`.

### 2.2 El token de API

El token es una credencial con permisos. **Crea uno específico para este proyecto** en
vez de usar la llave global de la cuenta: si se filtra, lo revocas sin tocar nada más.

1. Ve a <https://dash.cloudflare.com/profile/api-tokens>.
2. **Create Token**.
3. Busca la plantilla **Edit Cloudflare Workers** y pulsa **Use template**.
   Esa plantilla ya trae los permisos correctos: `Account · Workers Scripts · Edit` y
   `Account · Workers KV Storage · Edit`.
4. En **Account Resources**, elige tu cuenta (no dejes *All accounts*).
5. En **Zone Resources**, deja lo que trae la plantilla. Este proyecto no usa un dominio
   propio, así que no necesita permisos de zona.
6. Opcional pero recomendado: en **TTL**, pon una fecha de caducidad.
7. **Continue to summary → Create Token**.
8. **Copia el token ahora.** Cloudflare lo muestra una sola vez; si lo pierdes, hay que
   generar otro.

Si prefieres armarlo a mano en lugar de usar la plantilla, los permisos mínimos son:

| Tipo | Recurso | Nivel |
|---|---|---|
| Account | Workers Scripts | Edit |

Verifica que el token sirve:

```bash
curl -s -H "Authorization: Bearer TU_TOKEN" \
  https://api.cloudflare.com/client/v4/user/tokens/verify
```

Debe responder `"status": "active"`.

---

## 3. Guardar los secretos en GitHub

> **Secrets ≠ Variables.** Usa *Secrets*: GitHub los cifra y los oculta en los registros
> de ejecución. Si los guardas como *Variables*, aparecen en texto claro.

1. Abre tu repositorio en GitHub.
2. **Settings** (la pestaña del repositorio, no la de tu perfil).
3. En el menú izquierdo: **Secrets and variables → Actions**.
4. Pestaña **Secrets** → botón **New repository secret**.
5. Crea los dos, con estos nombres exactos:

| Name | Secret |
|---|---|
| `CLOUDFLARE_API_TOKEN` | el token del paso 2.2 |
| `CLOUDFLARE_ACCOUNT_ID` | el identificador del paso 2.1 |

Los nombres tienen que coincidir carácter por carácter con los del workflow
(`.github/workflows/desplegar.yml`), porque GitHub los inyecta por nombre.

Al terminar, la lista debe verse así:

```
Repository secrets (2)
  CLOUDFLARE_ACCOUNT_ID    Updated now
  CLOUDFLARE_API_TOKEN     Updated now
```

Después de guardarlos ya no puedes volver a leerlos, sólo reemplazarlos. Eso es
intencional.

### Si el repositorio es de una organización

Los secretos de organización (**Settings → Secrets and variables → Actions** en la
organización) sirven para varios repositorios. Si los pones ahí, revisa que este
repositorio esté en la lista de **Repository access**.

---

## 4. Desplegar

### Opción A — automático con GitHub Actions (el camino normal)

Ya está todo listo. Empuja a `main`:

```bash
git add .
git commit -m "Tablero del optimizador de portafolio"
git push origin main
```

Sigue el avance en la pestaña **Actions** de tu repositorio. El workflow:

1. comprueba que el artefacto existe,
2. instala dependencias con `npm ci`,
3. revisa los tipos de TypeScript,
4. construye la interfaz con Vite,
5. publica el Worker con `wrangler deploy`.

Cuando termina, la URL aparece en el registro del último paso:

```
https://optimizador-portafolio.<tu-subdominio>.workers.dev
```

También puedes lanzarlo a mano desde **Actions → Desplegar a Cloudflare → Run workflow**,
sin empujar nada.

### Opción B — desde tu máquina

Útil la primera vez, porque `wrangler login` abre el navegador y evita manejar tokens.

```bash
cd web
npm install
npx wrangler login          # autoriza en el navegador
npm run deploy              # construye y publica
```

### Cambiarle el nombre (y la URL)

El subdominio sale del campo `name` en `web/wrangler.toml`:

```toml
name = "optimizador-portafolio"   # → optimizador-portafolio.<subdominio>.workers.dev
```

Cámbialo antes del primer despliegue. Si lo cambias después, Cloudflare crea un Worker
nuevo y el anterior sigue existiendo: bórralo desde el panel si no lo quieres.

### Si quieres un dominio propio

Con un dominio ya administrado en Cloudflare, añade al final de `wrangler.toml`:

```toml
[[routes]]
pattern = "portafolio.tudominio.com"
custom_domain = true
```

Y añade al token el permiso `Zone · Workers Routes · Edit` para esa zona.

---

## 5. Probar en tu máquina antes de publicar

### Todo junto, como en producción

```bash
cd web
npm install
npm run preview        # construye y levanta el Worker con los archivos estáticos
```

Abre <http://localhost:8787>. Prueba también la API:

```bash
curl -s http://localhost:8787/api/salud | python -m json.tool

curl -s -X POST http://localhost:8787/api/portafolio \
  -H 'content-type: application/json' \
  -d '{"perfil_id":"balanceado","monto":1000000,"anios":5}' | python -m json.tool
```

### Con recarga en caliente mientras editas la interfaz

Dos terminales:

```bash
# terminal 1 — la API
cd web && npx wrangler dev --port 8787

# terminal 2 — la interfaz, con recarga al guardar
cd web && npm run dev
```

Abre <http://localhost:5173>. Vite redirige `/api` al Worker del puerto 8787; está
configurado en `vite.config.ts`.

### La API de Python (opcional)

Sólo si quieres reoptimizar en vivo con mandatos arbitrarios:

```bash
pip install -r api/requirements.txt
uvicorn api.main:app --reload --port 8000
```

Documentación interactiva en <http://127.0.0.1:8000/docs>.

**No la despliegues junto a la demo pública.** Cada llamada a `/optimizar` consume CPU
durante decenas de segundos; detrás de un enlace abierto es un problema de costo y de
abuso. Si la publicas, ponle autenticación y límite de peticiones.

---

## 6. Actualizar el modelo después

Cuando tengas precios nuevos, o cambie la tasa de CETES:

```bash
# 1. actualiza los datos
#    reemplaza ACCIONES.xlsx, y en el notebook §1 ajusta cfg.TASA_LIBRE

# 2. vuelve a ejecutar el notebook completo

# 3. publica
git add artefactos/modelo_portafolio.json
git commit -m "Actualiza el modelo con datos a <fecha>"
git push
```

GitHub Actions detecta el cambio en `artefactos/` y despliega solo.

**La tasa de CETES se actualiza a mano.** Está en `opt_portafolio/config.py` como
`TASA_LIBRE` y hoy vale `0.0619` (subasta del 17 de noviembre de 2026). El dato oficial
está en el [SIE de Banxico](https://www.banxico.org.mx/SieInternet/). Si la dejas vieja,
todas las métricas de exceso sobre la tasa libre quedan sesgadas.

---

## 7. Cuando algo falla

### `Authentication error [code: 10000]`

El token no es válido o no tiene permisos. Revisa que:

- el secreto se llama exactamente `CLOUDFLARE_API_TOKEN`;
- al copiarlo no se colaron espacios ni saltos de línea;
- el token incluye `Account · Workers Scripts · Edit`;
- no caducó (si le pusiste TTL).

Compruébalo con el `curl` de verificación del paso 2.2.

### `Could not resolve account_id`

Falta `CLOUDFLARE_ACCOUNT_ID` o está mal escrito. Son 32 caracteres hexadecimales, sin
guiones.

### `Cannot find module '../../artefactos/modelo_portafolio.json'`

No generaste el artefacto, o no le hiciste commit. Vuelve al paso 1. Revisa que no esté
excluido en `.gitignore`:

```bash
git check-ignore -v artefactos/modelo_portafolio.json   # no debe devolver nada
```

### `Script startup exceeded CPU time limit` o error de tamaño del bundle

El artefacto es demasiado grande. El límite del plan gratuito es 3 MB comprimido. Lo que
más pesa es la matriz de rendimientos históricos. En `opt_portafolio/exportar.py`, dentro
de `construir_artefacto`, reduce la precisión:

```python
"matriz": _matriz(R.values, 5),   # en vez de 6 decimales
```

O exporta sólo los últimos dos años:

```python
R_exp = R.iloc[-504:]
```

Vuelve a ejecutar el notebook y despliega.

### La página carga pero dice "No se pudo cargar el modelo"

El Worker responde, pero `/api/modelo` falla. Mira los registros en vivo:

```bash
cd web && npx wrangler tail
```

Recarga la página y observa el error. Casi siempre es un artefacto con `NaN`, que no es
JSON válido. La función `_n()` de `exportar.py` lo evita convirtiéndolos a `null`; si
aparece, vuelve a generar el artefacto con el notebook actual.

### `npm ci` falla en GitHub Actions

Falta `web/package-lock.json` o está desincronizado con `package.json`:

```bash
cd web && npm install && git add package-lock.json && git commit -m "Actualiza package-lock"
```

### El despliegue funciona pero veo una versión vieja

Cloudflare cachea los archivos estáticos en el borde. Fuerza una recarga sin caché
(Ctrl+Shift+R o Cmd+Shift+R). Si persiste, confirma en el panel de Cloudflare que el
Worker tiene la fecha del último despliegue.

---

## 8. Costos y límites

El plan **gratuito** de Cloudflare Workers alcanza para esta demo:

| Recurso | Plan gratuito | Lo que usa este proyecto |
|---|---|---|
| Peticiones | 100 000 al día | 3 a 4 por visita |
| CPU por petición | 10 ms | 1 a 3 ms (la simulación es lo más pesado) |
| Tamaño del bundle | 3 MB comprimido | depende del artefacto, típicamente bien por debajo |
| Archivos estáticos | ilimitados, gratis | ~250 KB |

La simulación de 2 000 escenarios es la operación más costosa y se resuelve en pocos
milisegundos porque remuestrea la serie del portafolio, no la matriz completa de activos.
Si te acercas al límite de CPU, baja `n_simulaciones` en `src/App.tsx`.

**No hay base de datos ni estado.** Cada petición se resuelve en memoria con el artefacto
importado, así que no hay nada que escalar ni que respaldar, y el mismo despliegue aguanta
una demo con muchos asistentes al mismo tiempo.

---

## Lista de verificación antes de la presentación

- [ ] El notebook corre completo sin errores y genera los tres artefactos
- [ ] `artefactos/modelo_portafolio.json` está en Git
- [ ] Los dos secretos están guardados en GitHub, con los nombres exactos
- [ ] El workflow de Actions terminó en verde
- [ ] El enlace abre y el deslizador de riesgo responde
- [ ] `curl .../api/salud` responde `"estado": "ok"`
- [ ] Probaste la página en un teléfono (el diseño responde hasta 360 px)
- [ ] `TASA_LIBRE` está actualizada con la última subasta de CETES
