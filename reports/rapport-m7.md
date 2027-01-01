# Lab 7 — Monitoring et observabilité de la plateforme MLOps Sales

## 1. Objectif

L'objectif de ce laboratoire est de mettre en place une solution d'observabilité pour la plateforme de prédiction des ventes. Elle doit permettre de suivre les performances de l'API, détecter les dérives des données, centraliser les logs et préparer l'analyse d'un déploiement Canary.

## 2. Architecture et technologies

La solution s'appuie sur :
- FastAPI et Prometheus Client pour exposer les métriques de l'API.
- Prometheus et kube-prometheus-stack pour collecter et gérer les métriques.
- Grafana pour la visualisation.
- Pushgateway pour transmettre les métriques des traitements ponctuels.
- Evidently pour l'analyse de dérive des données.
- Kubernetes CronJob pour automatiser la détection de dérive.
- Loki et Alloy pour la centralisation des logs.
- KServe et Argo CD pour le déploiement des modèles.

## 3. Instrumentation de l'API

L'API expose les métriques suivantes sur `/metrics/` :
- `ml_predictions_total` : nombre de prédictions réalisées.
- `ml_inference_latency_seconds` : durée des inférences.
- `ml_prediction_sales` : valeurs des ventes prédites.
- `ml_model_info` : informations sur le modèle et sa version.

L'image instrumentée `sales-forecasting-api:2.2-local` a été construite et publiée dans le registre local.

## 4. Monitoring Kubernetes

La stack kube-prometheus-stack a été installée dans le namespace `monitoring`. Elle comprend notamment Prometheus, Grafana, Alertmanager et les exporters Kubernetes.

Un PodMonitor a été défini pour collecter les métriques du service Sales dans `sales-staging`. Un dashboard Grafana Sales a également été créé.

La configuration du PodMonitor et du dashboard est présente. Toutefois, la collecte effective des métriques de l'API et l'affichage complet des données dans Grafana restent à confirmer.

## 5. Détection de dérive des données

Un traitement Evidently a été mis en place pour comparer les données de référence et les données courantes.

Le CronJob `sales-drift-detection` a été déployé dans le namespace `monitoring`. Une exécution de validation a abouti avec :
- 731 lignes de référence.
- 365 lignes courantes.
- `drift_detected=false` lors de cette exécution.

Un scénario de dérive contrôlée a ensuite été exécuté. Il a produit `drift_detected=true` et envoyé la métrique `sales_data_drift_detected` vers Pushgateway. La valeur a été retrouvée dans Prometheus.

## 6. Alertes et centralisation des logs

Une PrometheusRule `sales-mlops-alerts` a été créée avec des règles concernant :
- La détection de dérive des données.
- Une latence d'inférence élevée.
- L'indisponibilité de l'API de staging.

L'alerte `SalesDataDriftDetected` a été observée à l'état Pending après l'injection de la métrique de dérive. Le délai `for` configuré est de cinq minutes.

L'intégration Loki et Alloy a été installée. Les logs ont été consultés via Loki.

La notification Slack n'est pas configurée, car aucun webhook n'a été fourni.

## 7. Analyse Canary

Un script d'analyse Canary adapté au projet Sales a été ajouté dans `monitoring/canary_analysis.py`.

L'analyse est en lecture seule et compare les révisions observables. Le résultat obtenu est `WAIT`, car deux révisions actives et observables ne sont pas disponibles pour effectuer une comparaison fiable.

Aucune promotion ni modification du trafic de production n'a été effectuée. La configuration de production existante a été conservée.

## 8. Tests et validation

Les validations réalisées comprennent :
- Vérification Ruff : aucune erreur.
- Tests automatisés : 29 tests réussis.
- Validation Kubernetes en mode dry-run des ressources PrometheusRule et CronJob.
- Exécution du CronJob de détection de dérive.
- Injection et vérification d'une métrique de dérive dans Prometheus.
- Vérification de l'accès aux logs Loki.

## 9. Limites et améliorations restantes

Les points suivants restent à finaliser ou à confirmer :
- Confirmer le scraping effectif de l'API Sales par Prometheus et l'affichage des séries dans Grafana.
- Configurer les notifications Slack avec un webhook valide.
- Disposer de deux révisions actives et observables pour réaliser une véritable comparaison Canary.
- Intégrer l'exécution effective du réentraînement après détection d'une dérive.

## 10. Conclusion

Le laboratoire a permis de mettre en place les principaux composants de monitoring et d'observabilité de la plateforme MLOps Sales : instrumentation de l'API, stack Prometheus/Grafana, détection de dérive, règles d'alerte et centralisation des logs.

Le scénario de dérive contrôlée a été validé jusqu'à la publication et la vérification de la métrique dans Prometheus. L'analyse Canary reste en attente de deux révisions comparables. Les limites indiquées doivent être prises en compte avant de considérer l'ensemble du dispositif comme entièrement opérationnel.
