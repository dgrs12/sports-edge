# sports-edge

Herramientas para encontrar **valor** en apuestas deportivas: probabilidades propias frente al momio de la casa, cuánto apostar (Kelly) y parlays que toman en cuenta la **correlación** entre patas.

> Es una herramienta de análisis. Ningún modelo garantiza ganancias; las apuestas implican riesgo. Úsalo solo si es legal donde vives.

## Qué incluye

| Módulo | Para qué sirve |
|---|---|
| `sports_edge/odds.py` | Conversión de momios, quitar el margen (devig proporcional y power), EV, Kelly fraccionado |
| `sports_edge/elo.py` | Elo con ventaja de local y multiplicador por margen |
| `sports_edge/poisson.py` | Modelo de goles (ataque/defensa por equipo, decaimiento temporal) → 1X2, over/under, BTTS |
| `sports_edge/parlay.py` | Probabilidad y EV de parlays con correlación (cópula gaussiana) |
| `sports_edge/backtest.py` | Brier, log loss, calibración, CLV y simulación de apuestas |
| `sports_edge/data.py` | Carga de CSV de football-data.co.uk |
| `web/index.html` | Interfaz web estática (EV/Kelly, devig, parlays). Sin servidor |

## Uso

```bash
pip install -e ".[dev]"
pytest

sports-edge ev --prob 0.55 --odds 1.95
sports-edge devig 1.90 1.90
sports-edge parlay --probs 0.6 0.55 --odds 1.75 1.9 --rho 0.3
sports-edge backtest data/E0.csv      # CSV de football-data.co.uk
```

Web: abre `web/index.html` en el navegador, o publícalo con GitHub Pages (carpeta `/web`).

## Cómo medir si el modelo sirve

1. **Backtest fuera de muestra** (entrenar con el pasado, probar con partidos que el modelo no vio).
2. **Calibración**: cuando dice 60%, ¿pasa ~60%? (`calibration_table`).
3. **CLV**: ¿consigues mejor precio que la línea de cierre? Es la mejor señal de ventaja real.

## Flujo completo (Premier League)

```bash
pip install -e ".[dev]"
python scripts/download_data.py      # históricos de la Premier (football-data.co.uk) + próximos días
python scripts/download_xg.py        # xG por equipo y partido (repo vaastav/Fantasy-Premier-League)
export ODDS_API_KEY=tu_llave         # opcional: momios en vivo (the-odds-api.com, plan gratis)
python -m sports_edge.pipeline       # calendario completo + lesiones en vivo + predicciones -> web/predictions.js
# abre web/index.html
```

**De dónde sale cada dato**

| Dato | Fuente | ¿Llave? |
|---|---|---|
| Resultados históricos y momios pasados | football-data.co.uk | no |
| xG por partido | Fantasy-Premier-League (GitHub) | no |
| Calendario completo y lesiones/dudas/suspensiones en vivo | API pública de Fantasy Premier League | no |
| Momios en vivo (h2h y más/menos 2.5) | The Odds API (`sports_edge/live.py`) | **sí**, `ODDS_API_KEY` |

Si no hay llave, los momios salen de `fixtures.csv` de football-data, que solo cubre los próximos días. Si una fuente no responde, el flujo sigue con las demás. El conector de The Odds API está probado con datos simulados del formato documentado, **no con la API real**.

**Bajas:** cada jugador pesa según su parte del xG+xA y de los puntos del equipo en la temporada. Si un equipo pierde ≥15% de ese peso, el partido muestra un aviso y no genera señal. Ese umbral es una regla práctica, no está probado en backtest.

## Resultados reales del backtest (5 ligas, ago-2022 en adelante, ~5,000 partidos, modelo base sin xG)

| | RPS 1X2 (menor = mejor) | Log loss |
|---|---|---|
| Poisson solo | 0.2018 | 0.9908 |
| Mercado (cierre de Pinnacle, sin margen) | **0.1944** | **0.9664** |

El mercado de cierre es muy eficiente: **el modelo base no lo supera**. Mezclar modelo y mercado mejora apenas una milésima (ruido). Esto es lo normal y define el siguiente paso: la ventaja no sale de un Poisson más, sino de información que el mercado aún no tiene o de estructuras que paga mal (por ejemplo parlays correlacionados, mercados secundarios, apostar antes de que se muevan las líneas).

## xG y goles (Premier, ago-2024 en adelante, ~900 partidos, `xg_weight` = peso del xG en el objetivo)

| | RPS 1X2 | Log loss más/menos 2.5 | Error de goles totales |
|---|---|---|---|
| Solo goles | 0.2057 | 0.6860 | 1.282 |
| 50% xG + 50% goles (usado) | **0.2042** | **0.6808** | 1.267 |
| Mercado (Pinnacle) | 0.1984 | – | – |
| Siempre predecir el promedio de goles | – | – | 1.269 |

El xG ayuda un poco, pero los **goles totales casi no se pueden predecir**: el error es el mismo que adivinar siempre el promedio. Probé además meter la Championship para conocer a los recién ascendidos: empeoró (RPS 0.2042 → 0.2066) y se descartó; para esos equipos solo hay un aviso.

## Modelo con incertidumbre (`sports_edge/uncertainty.py`)

20 modelos Poisson, cada uno con una muestra bootstrap distinta de partidos y una "memoria" distinta (vida media de 180, 365 o 730 días). El promedio es la predicción; la dispersión (±) es cuánto duda el modelo. Una señal de apuesta solo sale si, **restando una desviación a la probabilidad**, todavía hay EV > 5% frente a Bet365, y además pasan dos protecciones: ambos equipos con ≥60 partidos de historia y diferencia con el mercado ≤12 puntos (si no, probablemente es error del modelo, como un recién ascendido).

Backtest Premier (≈950 partidos desde ago-2023, `scripts/backtest_uncertainty.py`):

| Regla (EV > 5%) | Apuestas | ROI vs Bet365 | Rango de error 90% |
|---|---|---|---|
| Normal (sin considerar incertidumbre) | 722 | -8.3% | -18% a +2% |
| Solo si está "seguro" (1σ) | 192 | +7.4% | -14% a +32% |

Mejora clara de la dirección (menos pérdidas), pero **el rango de error cubre el cero: no es una prueba de que gane dinero.**

## Datos

- Fútbol: football-data.co.uk (resultados y momios), StatsBomb open data, FBref/Understat (xG)
- Básquet: `nba_api`, Basketball-Reference
- Tenis: github.com/JeffSackmann/tennis_atp
- Momios en vivo: The Odds API

## Hoja de ruta

- [ ] Modelo que aprenda *dónde* el mercado se equivoca (xG, descanso, calendario, mercados de goles) y que reporte su propia incertidumbre
- [ ] Ensamble Elo + Poisson + gradient boosting con calibración
- [ ] Props de jugadores (minutos, uso, enfrentamiento)
- [ ] Ingesta automática de datos y lesiones
- [ ] Registro de apuestas reales y panel de CLV/ROI
- [ ] Más deportes: básquet y tenis
