# Optimizador de portafolio con aprendizaje automático

Modelo cuantitativo de asignación de activos sobre diez acciones globales, con
39 indicadores técnicos y de riesgo, un modelo de aprendizaje transversal, Kelly
fraccional como capa de tamaño y una función Fitness en lugar del Sharpe. Incluye
un tablero web interactivo que se publica en Cloudflare Workers.

**Proyecto final · Portafolios de Inversión · ITESO**

---

## Lo que encontrarás, en orden de lectura

| | |
|---|---|
| **El análisis** | [`Estrategia_ML_Portafolio.ipynb`](Estrategia_ML_Portafolio.ipynb) — el notebook completo, de los datos a la validación |
| **El modelo** | [`opt_portafolio/`](opt_portafolio/) — el paquete de Python, con pruebas |
| **El tablero** | [`web/`](web/) — interfaz de React y API en Cloudflare Workers |
| **Cómo publicarlo** | [`GUIA_DESPLIEGUE.md`](GUIA_DESPLIEGUE.md) — paso a paso, incluidos los secretos de GitHub |

---

## El resultado, sin adornos

Conviene decirlo antes que nada, porque es lo que distingue este trabajo de una
demostración que promete lo que no puede sostener.

**La capa predictiva no es estadísticamente significativa.** El modelo logra una
correlación de información de **0.066 con un estadístico t de 1.20** sobre 36
rebalanceos fuera de muestra. Con esa evidencia no se puede afirmar que predice.
El diferencial entre el tercil que el modelo prefiere y el que descarta es
positivo (+0.9%) pero tampoco significativo, y los tres terciles no son
monótonos.

**La capa de control de riesgo sí funciona, y es medible.** La estrategia recorta
la caída máxima a menos de la mitad de la del portafolio equiponderado
(**−11.9% contra −25.1%**) y entrega el mejor Calmar y el mejor Fitness de su
familia.

**A riesgo igualado, el modelo supera al equiponderado.** Comparar el CAGR de
portafolios con volatilidades distintas no dice nada. Llevando todas las
estrategias a la volatilidad del 1/N, la estrategia con ML rinde **+11.8 puntos
porcentuales** más de CAGR.

| Fuera de muestra, neto de costos | CAGR | Volatilidad | Caída máxima | Calmar | Fitness |
|---|---|---|---|---|---|
| 1/N equiponderado | +54.9% | 29.3% | −25.1% | 1.94 | 1.87 |
| Original · Máx. Fitness | +57.7% | 28.4% | −29.7% | 1.73 | 1.89 |
| Mejorado (Fitness v2 + Kelly) | +46.5% | 19.5% | −16.3% | 2.47 | 2.22 |
| **ML · Fitness + Kelly + régimen** | **+39.1%** | **15.9%** | **−11.9%** | **2.75** | **2.31** |

El periodo fuera de muestra (septiembre 2023 a septiembre 2026) fue un mercado
alcista excepcional en el que un activo se multiplicó por trece. Ninguna
conclusión se ha probado todavía en un mercado lateral o a la baja.

### La propiedad de diseño que hace el modelo utilizable de todos modos

El tamaño de la apuesta direccional es proporcional a la habilidad **medida** del
modelo, mediante la regla de Grinold y Kahn:

```
μ̂ᵢ − rf = σᵢ · (SR_prior + IC_t · z_ML,ᵢ)
```

donde `IC_t` no es un supuesto sino la correlación de información realizada,
calculada sólo con predicciones ya resueltas a esa fecha, encogida por tamaño de
muestra y acotada a 0.10. Con un IC pequeño la inclinación es pequeña. **Si el
modelo dejara de funcionar, el IC tendería a cero y la estrategia convergería
sola al prior neutral**, sin que nadie intervenga. Hay una prueba automatizada
que verifica exactamente esa degradación (`test_ic_cero_equivale_al_prior`).

---

## Cómo correrlo

### El análisis

```bash
pip install -r requirements.txt
python -m pytest tests/ -q                   # 43 pruebas, ~35 s
jupyter notebook Estrategia_ML_Portafolio.ipynb
```

El notebook tarda unos 13 minutos y escribe tres archivos en `artefactos/`:

| Archivo | Para qué |
|---|---|
| `modelo_portafolio.json` | lo que consume el tablero web |
| `modelo_ml.joblib` | el estimador entrenado y el historial de IC, para auditoría |
| `Resultados_ML.xlsx` | 36 hojas con todas las tablas, para el reporte |

### El tablero

```bash
cd web
npm install
npm run preview        # construye y levanta todo en http://localhost:8787
```

Para publicarlo, sigue la [guía de despliegue](GUIA_DESPLIEGUE.md).

### Verificar que las dos implementaciones coinciden

```bash
# con el Worker corriendo
python scripts/verificar_api.py
```

Recalcula en Python las métricas que devuelve la API y las compara. En la última
corrida coincidieron a precisión de máquina (diferencias de 10⁻¹⁶).

---

## Arquitectura

### Por qué el modelo vive en dos lenguajes

La optimización necesita `scipy`, `scikit-learn` y alrededor de un minuto de CPU
por corrida. Un Worker de Cloudflare ejecuta JavaScript en el borde con
milisegundos de presupuesto. Ejecutar el modelo ahí dentro no es viable, y
levantar un servidor de Python por cada visitante de una demo es caro y lento.

La separación es por tipo de trabajo, no por capricho:

```
Python (una vez, en el notebook)        →  artefacto JSON  →  TypeScript (por visita)
indicadores, modelo de aprendizaje,        pesos por perfil   σ = √(wᵀΣw), proyecciones,
Kelly, SLSQP, walk-forward, validación     Σ, μ, históricos   simulación, interpolación
```

Todo lo que es **decisión del modelo** se precalcula con el rigor del notebook.
Todo lo que es **aritmética sobre esa decisión** se hace en el borde, donde es
exacta y gratuita. Como el artefacto incluye la matriz completa de rendimientos
históricos, la interfaz puede evaluar *cualquier* vector de pesos, no sólo los
cinco perfiles precalculados.

### El paquete de Python

| Módulo | Qué hace |
|---|---|
| `config.py` | todos los parámetros, separados en mandato, modelo y dato |
| `datos.py` | lectura de bloques de FactSet, diagnóstico de calidad, alineación de calendarios |
| `indicadores.py` | **nuevo** · 39 indicadores point-in-time |
| `ml.py` | **nuevo** · panel de aprendizaje con purga, modelos, IC, régimen |
| `estrategias_ml.py` | **nuevo** · la estrategia con ML, conectada al optimizador existente |
| `exportar.py` | **nuevo** · artefacto JSON para la aplicación web |
| `metricas.py` | CAGR, Sortino, Calmar, Ulcer, Omega, VaR/CVaR, PSR/DSR |
| `fitness.py` | Fitness v1 y v2 (media geométrica ponderada en espacio logarítmico) |
| `estimadores.py` | Σ de Ledoit-Wolf y EWMA, priors de μ, momentum de Grinold |
| `kelly.py` | Kelly binario, continuo, multivariado y fraccional |
| `optimizador.py` | proyección exacta a cotas, muestreo vectorizado, SLSQP multi-arranque |
| `backtest.py` | motor walk-forward con retraso de ejecución y costos |
| `validacion.py` | métricas fuera de muestra, bootstrap, ablación, DSR, no anticipación |

El único cambio a los módulos anteriores es un punto de extensión documentado en
`estrategias.mejorado` que permite inyectar la señal del modelo sin duplicar la
lógica de restricciones. Con `ajustes=None` el comportamiento es idéntico al
previo, y hay pruebas que lo verifican.

### El tablero

| Archivo | Qué hace |
|---|---|
| `web/worker/index.ts` | enrutador de la API; importa el artefacto al bundle |
| `web/worker/portafolio.ts` | la aritmética de portafolio en TypeScript |
| `web/src/App.tsx` | la página |
| `web/src/componentes/graficas.tsx` | gráficas en SVG escritas a mano, sin librería |

La API expone `/api/salud`, `/api/modelo`, `/api/activos`, `/api/perfiles`,
`/api/ml`, `/api/portafolio` y `/api/simular`. La aplicación completa pesa 61 KB
comprimidos.

### La API de Python (opcional)

`api/main.py` levanta un FastAPI que **sí** puede reoptimizar en vivo: resuelve
mandatos arbitrarios, reentrena el modelo y verifica la consistencia con el
Worker. No está pensada para desplegarse junto a la demo pública, porque cada
llamada a `/optimizar` consume CPU durante decenas de segundos.

---

## Cómo se evita la fuga de información

Es la parte del trabajo que decide si todo lo demás vale algo.

El objetivo a 21 días se traslapa entre observaciones consecutivas. Entrenar con
muestras cuyo resultado todavía no se conoce hace que el modelo vea el futuro, y
produce resultados espectaculares que no se reproducen nunca. La regla aquí es
estricta: para entrenar en la fecha *t* sólo se admiten observaciones con
`fecha + 21 días hábiles ≤ t`.

No basta con afirmarlo, así que se prueba de tres formas:

1. **`test_indicadores_son_point_in_time`** — recorta las series y verifica que
   los 39 indicadores dan lo mismo hasta el punto de corte.
2. **`verificar_no_anticipacion_ml`** — altera al azar todos los precios
   posteriores a una fecha y exige que las señales anteriores no cambien.
3. **`verificar_no_anticipacion`** — la misma prueba sobre el motor completo de
   backtest, incluidos restricciones y costos.

Las tres pasan.

---

## Limitaciones

En orden de importancia.

1. **El riesgo cambiario no está modelado.** Los precios están en EUR, JPY, KRW,
   SEK y TWD; el análisis corre en moneda local mientras la tasa libre de riesgo
   es CETES, en pesos. El exceso sobre CETES no está bien definido hasta
   convertir. Es la corrección más urgente y el código ya la soporta: basta un
   archivo de tipos de cambio de Banxico en `RUTA_TIPOS_CAMBIO`.
2. **La capa predictiva no alcanza significancia estadística** (IC 0.066, t 1.20,
   36 fechas). Haría falta más historia o más activos, no un modelo más complejo.
3. **Treinta y seis decisiones son pocas**, y todas en un mercado alcista
   excepcional.
4. **Son precios simples, sin dividendos.**
5. **Los costos son un prototipo**: 0.20% más IVA más 0.05% de spread, no la
   tarifa real por mercado.
6. **ASMLN-MX tiene 51% de días sin cambio de precio.** Pasó el filtro (umbral
   60%) pero su volatilidad medida está subestimada por un factor de 1.43.
7. **Sobreajuste residual**: los pesos de cada fecha usan sólo datos anteriores,
   pero la arquitectura se diseñó conociendo el conjunto completo. El Deflated
   Sharpe corrige el conteo de pruebas explícitas, no esa elección estructural.
8. **No hay benchmark de mercado.** El 1/N del propio universo es el referente,
   no un índice global.

---

> Rendimientos pasados no garantizan resultados futuros. Este es un ejercicio
> académico, no una recomendación de inversión ni una oferta de servicios
> financieros.
