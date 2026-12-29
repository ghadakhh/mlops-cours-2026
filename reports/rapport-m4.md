# Rapport Lab 4 — Packaging du modèle Sales Forecasting

## 1. Comparatif des tailles et des vulnérabilités

| Image | Taille | HIGH | CRITICAL | Total |
|---|---:|---:|---:|---:|
| sales-forecasting-api:naive | 496 MB | 53 | 0 | 53 |
| sales-forecasting-api:optimized | 395 MB | 53 | 0 | 53 |
| sales-forecasting-api:bentoml | 1.42 GB | 210 | 3 | 213 |

Les scans ont été réalisés avec Trivy 0.75.0, en activant le scanner
de vulnérabilités et en filtrant les sévérités HIGH et CRITICAL.

L'image optimisée est environ 20 % plus petite que l'image naive.
Cependant, les deux images présentent le même nombre de vulnérabilités
détectées. L'image BentoML présente le plus grand nombre de résultats,
dont trois vulnérabilités critiques.

Ces résultats indiquent la nécessité d'une analyse et d'une correction
des vulnérabilités avant un déploiement en production.

## 2. Comparatif des latences

Mesures obtenues après 10 appels de chauffe et 1000 mesures par backend.

| Backend | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| sklearn_pipeline | 0.854 | 1.657 | 2.449 |
| onnx_python | 0.008 | 0.012 | 0.020 |
| onnx_batch_100 | 0.049 | 0.077 | 0.126 |

La différence absolue entre les prédictions scikit-learn et ONNX
est de 0.00527531, inférieure à la tolérance de 0.01.

L'accélération ONNX sur une observation est de 112.54 fois
selon la mesure P50.

Le backend onnx_batch_100 traite 100 observations par appel.
Ses mesures ne sont donc pas directement comparables à celles
d'une prédiction unitaire.

Les temps mesurés correspondent à l'inférence locale et excluent
la latence HTTP.

## 3. Interprétation des résultats et des scans

L'image optimisée utilise une construction Docker multi-stage et
embarque uniquement les éléments nécessaires à l'exécution de l'API.
Sa taille est ainsi réduite par rapport à l'image naive.

ONNX Runtime exécute le graphe exporté dans un format optimisé,
ce qui explique les temps d'inférence plus faibles observés
par rapport au pipeline scikit-learn.

Trivy a détecté 53 vulnérabilités HIGH dans les images naive
et optimized, sans vulnérabilité CRITICAL. L'image BentoML
présente 210 HIGH et 3 CRITICAL.

ModelScan a affiché "No issues found" pour le fichier ONNX,
mais a également indiqué "Total skipped: 1" : le fichier ONNX
n'a pas été analysé par cet outil.

La démonstration pickle a permis de détecter un opérateur dangereux :
"system" du module "posix", avec une sévérité CRITICAL.
Le fichier malveillant n'a jamais été chargé.

La démonstration pickle utilise un objet simplifié et non une
sérialisation du modèle sklearn réel.

## 4. Choix de l'image recommandée pour la production

L'image recommandée pour ce projet est
sales-forecasting-api:optimized.

Elle présente plusieurs avantages :
- Taille réduite à 395 MB.
- Architecture Docker multi-stage.
- Exécution avec un utilisateur non-root.
- API FastAPI basée sur le modèle ONNX.
- Temps d'inférence très faible.
- Publication et récupération réussies depuis le registry local.

L'image BentoML est beaucoup plus volumineuse et présente trois
vulnérabilités critiques détectées. L'image naive est plus volumineuse
que l'image optimisée sans avantage observé sur le nombre de CVE.

Toutefois, les 53 vulnérabilités HIGH de l'image optimisée doivent
être examinées et corrigées avant une mise en production.

## 5. Pistes d'amélioration

Plusieurs améliorations peuvent être envisagées :

- Étudier une image de base plus minimale, éventuellement distroless.
- Mettre à jour les paquets système et les dépendances vulnérables.
- Étudier la quantification INT8 du modèle ONNX et mesurer son impact
  sur la précision des prédictions.
- Ajouter des tests de sécurité réguliers dans la pipeline CI/CD.
- Améliorer le healthcheck Docker et vérifier son passage à l'état healthy.
- Étudier le préchargement du modèle dans un Init Container
  lors d'un futur déploiement Kubernetes.
