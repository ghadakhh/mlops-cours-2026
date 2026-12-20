# Rapport MLOps — Module 2, Lab 2
## Comparaison de Kubeflow Pipelines et Apache Airflow

### 1. Contexte

L'objectif de ce laboratoire est de comparer deux orchestrateurs MLOps, Kubeflow Pipelines et Apache Airflow, à travers un projet de prédiction des ventes. Le pipeline réalisé comprend cinq étapes : validation des données, préparation, entraînement, évaluation et enregistrement du modèle dans MLflow.

Le dataset utilisé est un fichier Excel contenant 285 223 lignes et 16 colonnes. Les données sont agrégées quotidiennement avant l'entraînement.

### 2. Implémentation

Avec Kubeflow Pipelines, le workflow a été développé à l'aide de composants KFP. Chaque étape est exécutée dans un environnement Kubernetes et les artefacts sont transmis entre les composants via le système de stockage interne de Kubeflow. Les paramètres de ressources CPU et mémoire, les retries et les options de caching ont été configurés dans le pipeline.

Avec Airflow, un DAG nommé `sales_dag` a été développé. Il utilise le `KubernetesPodOperator` pour exécuter chaque étape dans un pod Kubernetes. Les artefacts intermédiaires sont stockés dans SeaweedFS via une interface S3. Les identifiants de stockage sont injectés à l'aide d'un Secret Kubernetes. Les deux workflows utilisent MLflow pour suivre les expériences et enregistrer les modèles.

### 3. Résultats quantitatifs

| Indicateur | Résultat |
|---|---:|
| Lignes du dataset initial | 285 223 |
| Colonnes initiales | 16 |
| Enregistrements journaliers | 1 096 |
| Données d'entraînement | 731 jours |
| Données de test | 365 jours |
| Nombre de features | 7 |
| MAE | 5 394,89 |
| RMSE | 6 758,96 |
| R² | 0,4863 |
| Durée totale du DAG Airflow | Environ 27 min 45 s |
| Durée Run 1 Kubeflow | 10 min 29 s |
| Durée Run 2 Kubeflow | 4 min 24 s |
| Réduction de durée | Environ 58 % |
| Conteneurs observés avec Docker Stats | 11 |
| Mémoire cumulée instantanée approximative | 777 MiB |

L'exécution Airflow a réussi pour les cinq tâches. Le modèle a été enregistré dans MLflow sous la version 2 de `sales-forecasting-model`. La promotion en champion n'a pas été effectuée, car le R² obtenu est inférieur au seuil fixé à 0,7.

L'exécution Kubeflow a également réussi. Elle a obtenu les mêmes métriques avec les mêmes paramètres d'entraînement.

### 4. Comparaison qualitative

Kubeflow offre une approche orientée pipelines ML, avec des artefacts typés, une traçabilité des exécutions et un mécanisme natif de caching. Airflow offre une orchestration flexible sous forme de DAG et facilite l'intégration de tâches diverses grâce à ses opérateurs. Dans notre implémentation, Airflow utilise des pods Kubernetes indépendants et un stockage S3 pour transmettre les résultats entre les tâches.

Les deux solutions permettent de définir des ressources CPU et mémoire, de consulter les logs et d'exécuter des tâches indépendantes en parallèle. Le caching a été vérifié avec deux exécutions identiques. Le Run 1 a duré 10 min 29 s et le Run 2 4 min 24 s, soit environ 58 % de réduction. Dans le second run, validate-data et prepare-data ont été récupérées instantanément depuis le cache. L'entraînement et l'enregistrement restent sans cache, conformément à la configuration. Aucun test de charge dédié du parallélisme n'a été réalisé.

### 5. Conclusion

Ce laboratoire a permis de mettre en œuvre deux orchestrateurs sur un même projet de prédiction des ventes. Kubeflow est particulièrement adapté aux workflows de machine learning et à la gestion de leurs artefacts. Airflow se distingue par sa flexibilité et son intégration avec des systèmes externes comme S3 et MLflow. Les deux solutions ont permis d'exécuter avec succès le pipeline. Le choix dépend donc des besoins du projet, notamment du niveau d'intégration ML recherché et de la complexité de l'orchestration.
