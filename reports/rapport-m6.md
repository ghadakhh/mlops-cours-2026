# Rapport final — Lab 6 : Continuous Training et Canary Deployment

## 1. Objectif

L'objectif du Lab 6 est d'automatiser le cycle de réentraînement du modèle
de prédiction des ventes, depuis l'ingestion des données jusqu'à
l'enregistrement d'un nouveau modèle candidat.

Le laboratoire met également en place un mécanisme de déploiement
progressif avec KServe, Knative et Argo CD afin de contrôler la mise
en production d'une nouvelle révision du modèle.

## 2. Architecture et technologies

Les composants utilisés sont :

- Kubeflow Pipelines (KFP) pour orchestrer le Continuous Training.
- Kubernetes Kind pour l'environnement Kubernetes local.
- MLflow pour le suivi des modèles et la gestion des versions.
- KServe et Knative pour le serving et le routage du trafic.
- Argo CD pour la synchronisation GitOps.
- GitHub pour le versionnement et la CI.

Le pipeline est défini dans `pipelines/ct_pipeline.py`.
Le déclenchement du pipeline est géré par
`pipelines/trigger_ct.py`.

## 3. Pipeline Continuous Training

Le pipeline comprend sept tâches :

1. `ingest_ct_data` : ingestion des données.
2. `validate_ct_data` : validation des données reçues.
3. `prepare_ct_data` : préparation des données pour l'entraînement.
4. Entraînement du modèle.
5. Évaluation du modèle entraîné.
6. `register_challenger` : enregistrement du modèle candidat dans MLflow.
7. `promotion_gate` : contrôle de la promotion du modèle.

Les tâches sont reliées par des dépendances explicites.
Le cache est désactivé sur les étapes nécessitant une nouvelle exécution
afin d'éviter la réutilisation involontaire de résultats précédents.

### Résultats d'exécution

Le pipeline KFP a été compilé avec succès et comporte sept tâches.
Une exécution a été déclenchée dans Kubeflow Pipelines.

- Run ID : `47529606-c7b8-451e-a438-2d7419c8cf5a`
- Workflow : `sales-continuous-training-m6lnd`
- Event ID : `587404dd-dad6-4580-a3be-8c832cc11146`
- Résultat : les sept tâches ont terminé avec le statut Succeeded.

Le modèle candidat a été enregistré dans MLflow sous la version 7
avec l'alias `challenger`.

## 4. Tests et validation

Les tests dédiés au Continuous Training ont été exécutés avec succès :

- Tests CT : 4 tests réussis.
- Suite complète : 29 tests réussis.
- Vérifications Ruff et formatage ciblées : validées.
- Compilation du pipeline KFP : validée.

Ces tests couvrent notamment la structure du pipeline et les éléments
de configuration associés.

## 5. Déploiement Canary avec KServe

Le déploiement progressif utilise l'InferenceService `sales-model`
dans le namespace `sales`.

La nouvelle révision observée est :

`sales-model-predictor-00004`

La révision précédente était :

`sales-model-predictor-00003`

### Phase Canary

Le trafic a d'abord été réparti comme suit :

- 90 % vers la révision précédente.
- 10 % vers la nouvelle révision.

La configuration a ensuite été modifiée pour promouvoir la nouvelle
révision à 100 % du trafic.

### Validation de la promotion

La configuration GitOps finale dans
`k8s/overlays/prod/canary.yaml` indique :

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: sales-model
spec:
  predictor:
    canaryTrafficPercent: 100
```

La validation Kubernetes a confirmé que Knative dirige 100 % du trafic
vers `sales-model-predictor-00004`.

Le statut KServe a ensuite confirmé la même répartition :

- Nouvelle révision : 100 %.
- Ancienne révision : 0 %.
- InferenceService : Ready.

La promotion Canary est donc effective.

## 6. Intégration GitOps et CI/CD

Les applications Argo CD `sales-staging` et `sales-prod` assurent
la synchronisation des environnements à partir du dépôt Git.

Le changement de promotion à 100 % a été versionné dans Git
et poussé sur la branche `main`.

Commit de promotion :

`2a43bac feat(lab6): promote sales model canary to 100 percent`

La synchronisation de l'application de production a été vérifiée
dans Argo CD.

La Pull Request #8, contenant les changements Continuous Training
et Canary, a été fusionnée dans `main`.

## 7. Rollback et limites

Le mécanisme de rollback doit permettre de revenir à une révision
précédente en cas de dégradation observée après une promotion.

La promotion à 100 % a été vérifiée. En revanche, une exécution
effective du scénario de rollback n'est pas documentée dans les
preuves disponibles au moment de la rédaction.

Cette étape reste donc à tester et à valider avant de considérer
le scénario complet de rollback comme opérationnel.

Une autre limite est que les révisions Canary observées utilisent
la même image applicative `2.0.0`. Le routage progressif a été validé,
mais une comparaison de deux versions applicatives distinctes
nécessiterait de déployer une image différente.

## 8. Conclusion

Le Lab 6 a permis de mettre en place un pipeline de Continuous Training
avec Kubeflow Pipelines, d'enregistrer un modèle candidat dans MLflow
et de déployer progressivement une nouvelle révision avec KServe.

La synchronisation GitOps avec Argo CD et la promotion Canary à 100 %
ont été vérifiées.

Le scénario de rollback reste à valider expérimentalement afin
de compléter la démonstration de résilience du déploiement.
