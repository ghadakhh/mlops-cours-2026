# Rapport final — Lab 5 : Serving avec KServe

## 1. Résumé de l'architecture

Le projet déploie une plateforme de prédiction des ventes basée sur
un modèle GradientBoostingRegressor version 5, exporté au format ONNX.

L'API FastAPI est conteneurisée avec Docker et déployée dans Kubernetes
Kind au moyen de KServe, Knative et Kourier.

L'InferenceService sales-model expose les endpoints /health,
/metadata et /predict. L'autoscaling est configuré sur le nombre
de requêtes par seconde, avec scale-to-zero.

Une seconde image BentoML permet de comparer deux solutions
de serving pour le même modèle et les mêmes données.

## 2. Benchmark de latence — Locust

### Tests de charge principaux

| Test | Requêtes | RPS | P50 (ms) | P95 (ms) | P99 (ms) | Erreurs (%) |
|---|---:|---:|---:|---:|---:|---:|
| 100 utilisateurs | 43602 | 369.9 | 22 | 190 | 570 | 0.00 |
| 500 utilisateurs (4 workers) | 76073 | 423.0 | 550 | 1900 | 8500 | 0.17 |
| 1000 utilisateurs (4 workers) | 53339 | 296.8 | 1800 | 13000 | 21000 | 0.10 |

### Essai complémentaire à 500 utilisateurs

Le premier test avec un seul processus Locust a enregistré
84 813 requêtes, 469.66 RPS et 0.01 % d'erreurs.
Locust a signalé une utilisation CPU supérieure à 90 %.
Le test multiprocessus a donc également été réalisé.

### Interprétation

Le scénario à 100 utilisateurs a été réalisé sans erreur.
À 500 et 1000 utilisateurs, les temps de réponse augmentent
et quelques erreurs HTTP 502 ou interruptions de connexion apparaissent.

Le générateur de charge et les ressources locales peuvent influencer
les résultats. Les résultats correspondent à l'environnement de test,
et non à une capacité maximale universelle du modèle.

## 3. Autoscaling observé

Configuration de l'InferenceService :

- Minimum : 0 réplique.
- Maximum : 5 réplicas.
- Métrique : RPS.
- Cible : 200 requêtes/s.
- Fenêtre de mesure : 60 secondes.
- Scale-down delay : 30 secondes.

Le scale-to-zero a été observé après l'arrêt du trafic.
Un test de démarrage à froid a donné environ 4.94 secondes,
contre environ 0.005 seconde pour l'appel suivant.

Pendant les tests de forte charge, des échecs de readiness probe,
des réponses HTTP 503 et des délais d'attente ont été observés.
Les événements Kubernetes ont notamment montré une réduction
progressive des réplicas de 3 à 0 après la fin du trafic.

Les métriques CPU des nœuds relevées après les tests ne représentent
pas leur consommation maximale pendant les tests. Le pic CPU moyen
des pods et le temps exact de scale-up n'ont pas été mesurés de façon
fiable et ne sont donc pas présentés comme des valeurs confirmées.

## 4. Analyse du déploiement Canary

La version 2.0.0 a été construite et publiée dans le registry local :

localhost:5001/sales-forecasting-api:2.0.0

L'endpoint /version a confirmé :
- Version API : 2.0.0
- Version du modèle : 5

Le Canary a été configuré avec 90 % du trafic pour la révision
précédente et 10 % pour la nouvelle révision.

Sur 200 requêtes :
- 173 réponses correspondaient à l'ancienne version (HTTP 404
  sur /version, route absente de l'ancienne image).
- 27 réponses correspondaient à la nouvelle version (HTTP 200).

La répartition observée est cohérente avec le partage 90/10.
La version 2.0.0 a ensuite été promue à 100 % du trafic.
L'InferenceService sales-model était READY=True et LATEST=100
après la promotion.

## 5. Points d'amélioration

- Ajuster scaleTarget selon le coût réel des prédictions.
- Étudier l'autoscaling basé sur la concurrence.
- Optimiser les ressources CPU et mémoire des conteneurs.
- Utiliser plusieurs workers pour les générateurs de charge.
- Étudier le batching pour augmenter le débit.
- Ajouter une surveillance de latence et du taux d'erreur
  pendant les déploiements Canary.
- Automatiser la promotion et le rollback avec GitOps.

## 6. Comparaison facultative des serveurs

Comparaison avec 20 utilisateurs pendant 1 minute.

| Indicateur | FastAPI + ONNX | BentoML |
|---|---:|---:|
| Requêtes | 3256 | 2289 |
| RPS | 55.97 | 43.39 |
| Temps moyen (ms) | 139 | 234 |
| P50 (ms) | 10 | 23 |
| P95 (ms) | 450 | 1400 |
| P99 (ms) | 2000 | 2100 |
| Erreurs | 0 % | 0 % |

FastAPI a obtenu un meilleur débit et des latences inférieures
dans cet environnement de test.

BentoML a également été déployé et testé avec succès sur /readyz
et /predict. Le délai d'attente de kubectl wait a expiré lors de
son déploiement, bien que les requêtes HTTP de test aient fonctionné.

Triton n'a pas été déployé. Cette comparaison est facultative
et son image nécessite davantage de ressources.
