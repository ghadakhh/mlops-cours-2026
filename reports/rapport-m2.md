# Rapport MLOps — Module 2, Lab 2
## Comparaison de Kubeflow Pipelines et Apache Airflow

### 1. Contexte

L'objectif de ce laboratoire est de comparer deux orchestrateurs MLOps, Kubeflow Pipelines et Apache Airflow, à travers un projet de prédiction des ventes. Le pipeline réalisé comprend cinq étapes : validation des données, préparation, entraînement, évaluation et enregistrement du modèle dans MLflow.

Le dataset utilisé est un fichier Excel contenant 285 223 lignes et 16 colonnes. Les données sont agrégées quotidiennement avant l'entraînement.

### 2. Implémentation

Avec Kubeflow Pipelines, le workflow a été développé à l'aide de composants KFP. Chaque étape est exécutée dans un environnement Kubernetes et les artefacts sont transmis entre les composants via le système de stockage interne de Kubeflow. Les paramètres de ressources CPU et mémoire, les retries et les options de caching ont été configurés dans le pipeline.

Avec Airflow, un DAG nommé `sales_dag` a été développé. Il utilise le `KubernetesPodOperator` pour exécuter chaque étape dans un pod Kubernetes. Les artefacts intermédiaires sont stockés dans SeaweedFS via une interface S3. Les identifiants de stockage sont injectés à l'aide d'un Secret Kubernetes. Les deux workflows utilisent MLflow pour suivre les expériences et enregistrer les modèles.

### 3. Résultats quantitatifs

| Exécution / mesure | Temps | Taille / volume |
|---|---:|---:|
| Dataset initial | — | 285 223 lignes, 16 colonnes |
| Données après agrégation | — | 1 096 enregistrements journaliers |
| Entraînement | — | 731 jours |
| Test | — | 365 jours |
| Pipeline Airflow (`sales_dag`) | Environ 27 min 45 s | 5 tâches |
| Kubeflow — Run 1 | 10 min 29 s | 5 étapes |
| Kubeflow — Run 2 | 4 min 24 s | 5 étapes |
| Mémoire cumulée approximative observée avec Docker Stats | — | 777 MiB pour 11 conteneurs |

**Résultats du modèle :**

| Indicateur | Résultat |
|---|---:|
| Nombre de features | 7 |
| MAE | 5 394,89 |
| RMSE | 6 758,96 |
| R² | 0,4863 |

L'exécution Airflow a réussi pour les cinq tâches. Le modèle a été enregistré dans MLflow sous la version 2 de `sales-forecasting-model`. La promotion en champion n'a pas été effectuée, car le R² obtenu est inférieur au seuil fixé à 0,7.

L'exécution Kubeflow a également réussi. Elle a obtenu les mêmes métriques avec les mêmes paramètres d'entraînement.

Le test de caching Kubeflow a montré une réduction d'environ 58 % de la durée entre les deux exécutions. Les étapes `validate-data` et `prepare-data` ont été récupérées instantanément depuis le cache lors du deuxième run.

### 4. Comparaison qualitative

Kubeflow offre une approche orientée pipelines ML, avec des artefacts typés, une traçabilité des exécutions et un mécanisme natif de caching. Airflow offre une orchestration flexible sous forme de DAG et facilite l'intégration de tâches diverses grâce à ses opérateurs. Dans notre implémentation, Airflow utilise des pods Kubernetes indépendants et un stockage S3 pour transmettre les résultats entre les tâches.

Les deux solutions permettent de définir des ressources CPU et mémoire, de consulter les logs et d'organiser des tâches indépendantes. Le caching a été vérifié avec deux exécutions identiques. Le Run 1 a duré 10 min 29 s et le Run 2 4 min 24 s, soit environ 58 % de réduction. Dans le second run, `validate-data` et `prepare-data` ont été récupérées depuis le cache. L'entraînement et l'enregistrement restent sans cache, conformément à la configuration. Aucun test de charge dédié du parallélisme n'a été réalisé.

### 5. Recommandation

Kubeflow Pipelines est recommandé pour les projets principalement orientés Machine Learning, nécessitant une gestion structurée des composants ML, des artefacts, du caching et de la traçabilité des expériences sur Kubernetes.

Apache Airflow est davantage adapté aux workflows qui impliquent plusieurs systèmes et différents types de traitements, notamment l'intégration de services externes, de bases de données et de traitements planifiés.

Pour notre projet de prédiction des ventes, Kubeflow constitue un choix pertinent pour gérer le cycle de vie du pipeline ML. Airflow représente une alternative intéressante lorsque l'orchestration doit couvrir un ensemble plus large de traitements et de services.

### 6. Limites

Les expérimentations ont été réalisées dans un environnement Kubernetes local. Les résultats ne permettent donc pas de conclure sur les performances dans un environnement de production ou sur un cluster cloud de grande taille, comme GKE.

Aucun test de charge dédié n'a été réalisé pour mesurer le parallélisme à grande échelle. De plus, l'implémentation Airflow utilise `KubernetesPodOperator` et ne couvre pas le fonctionnement avec `KubernetesExecutor`. Les tests réalisés ne constituent donc pas une comparaison exhaustive de toutes les configurations possibles des deux outils.

Les temps d'exécution observés dépendent également de l'environnement et des ressources disponibles. Ils doivent être interprétés comme des mesures réalisées dans le cadre de ce laboratoire, et non comme un benchmark universel.

### 7. Conclusion

Ce laboratoire a permis de mettre en œuvre deux orchestrateurs sur un même projet de prédiction des ventes. Kubeflow est particulièrement adapté aux workflows de Machine Learning et à la gestion de leurs artefacts. Airflow se distingue par sa flexibilité et son intégration avec des systèmes externes comme S3 et MLflow.

Les deux solutions ont permis d'exécuter avec succès le pipeline. Le choix dépend donc des besoins du projet, notamment du niveau d'intégration ML recherché, de la diversité des traitements et de la complexité de l'orchestration.
