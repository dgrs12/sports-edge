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

## Flujo completo (fútbol: resultado y goles)

```bash
python scripts/download_data.py      # baja 5 ligas x temporadas de football-data.co.uk a data/
python -m sports_edge.pipeline       # ajusta el modelo y genera web/predictions.js con los partidos próximos
python scripts/evaluate.py           # backtest walk-forward contra el mercado
# abre web/index.html
```

## Resultados reales del backtest (5 ligas, ago-2022 en adelante, ~5,000 partidos)

| | RPS 1X2 (menor = mejor) | Log loss |
|---|---|---|
| Poisson solo | 0.2018 | 0.9908 |
| Mercado (cierre de Pinnacle, sin margen) | **0.1944** | **0.9664** |

El mercado de cierre es muy eficiente: **el modelo base no lo supera**. Mezclar modelo y mercado mejora apenas una milésima (ruido). Esto es lo normal y define el siguiente paso: la ventaja no sale de un Poisson más, sino de información que el mercado aún no tiene o de estructuras que paga mal (por ejemplo parlays correlacionados, mercados secundarios, apostar antes de que se muevan las líneas).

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
