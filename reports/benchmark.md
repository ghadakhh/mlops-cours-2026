# Benchmark de latence — Sales Forecasting

## Configuration

- Modèle : sales-forecasting-model
- Version : 5
- Estimateur : GradientBoostingRegressor
- Cible : Daily_Sales
- Nombre de features : 7
- Nombre de mesures par backend : 1000
- Appels de chauffe : 10
- Observations utilisées : 1 et 100
- Python : 3.12.16
- Machine : x86_64

## Cohérence des prédictions

- Prédiction scikit-learn : 45266.088475
- Prédiction ONNX : 45266.093750
- Différence absolue : 0.00527531
- Tolérance : 0.01
- Résultat : PASS

## Résultats de latence

| Backend | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| sklearn_pipeline | 0.854 | 1.657 | 2.449 |
| onnx_python | 0.008 | 0.012 | 0.020 |
| onnx_batch_100 | 0.049 | 0.077 | 0.126 |

## Analyse

Accélération ONNX par rapport à scikit-learn sur une observation
(P50) : x112.54.

Le backend ONNX batch traite 100 observations par appel.
Ses résultats ne sont donc pas directement comparables à une
prédiction unitaire.

Les mesures représentent le temps d'inférence local, hors latence HTTP.
