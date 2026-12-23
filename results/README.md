# Résultats de CoSynth

Ouvrir [le bilan interactif](bilan.html) dans un navigateur. Le fichier contient les données de ses graphiques et fonctionne hors ligne. Les rubriques permettent de comparer les systèmes, de changer de critère et de vérifier les effectifs. La section « Méthode » permet d’exporter les 16 comparaisons appariées et les moyennes humaines en CSV.

## Première étude d’écoute

Les cinq parcours complets couvrent six scènes dans chaque direction, avec cinq extraits par scène. Le résultat comprend 300 évaluations portant sur 60 extraits. Les scènes sont numérotées de 1 à 6 à l’intérieur de chaque direction. Le numéro suit le plan de l’étude et reste indépendant de l’ordre de présentation à une personne.

- [ecoute.csv](ecoute.csv) contient une ligne par évaluation, avec la note globale sur 100 et les cinq critères sur 5. Les valeurs du dernier critère se trouvent dans la colonne applicable à la direction. Une cellule vide correspond à un critère sans objet.
- [moyennes.csv](moyennes.csv) contient une ligne par combinaison de direction, scène et système. La colonne `n` précise le nombre de notes. Les moyennes de chaque système portent sur six scènes et 30 évaluations.

Chaque groupe de cinq lignes dans `ecoute.csv` a été mélangé indépendamment. Les lignes ne comportent aucun code, identifiant de participant, horodatage, commentaire ni ordre de passage. Il est impossible de retrouver de façon fiable les notes d’une même personne entre deux scènes en se fondant sur la position des lignes.

| Champ | Signification |
|---|---|
| `direction` | `a2s` pour produire une réplique, `s2a` pour produire une ambiance |
| `scene` | Numéro local à la direction |
| `system` | Système source, décodé après l’écoute à l’aveugle |
| `overall` | Réponse globale donnée directement par la personne, de 0 à 100 |
| `target_modality` | Présence du bon type de son et possibilité de l’utiliser |
| `perceptual_quality` | Qualité sonore perçue |
| `scenario_plausibility` | Plausibilité de la scène |
| `controlled_detail` | Quantité et pertinence des détails |
| `expressive_delivery` | Ton et débit de la parole, pour A2S |
| `acoustic_fit` | Accord acoustique du son avec la phrase, pour S2A |

Le système `ours` correspond à la sélection parmi huit répliques en A2S et à la régression en S2A. Le système `flow` utilise le modèle de flow. Les systèmes `paper_*` sont les sorties publiques des auteurs. La référence TTAS était cachée parmi les propositions. Les deux générateurs S2A de cette étude utilisent la sélection initiale.

## Interprétation

Pour comparer deux systèmes, calculer la différence de leurs notes moyennes sur chaque scène, puis la moyenne de ces six écarts. Le nombre de scènes favorables et la taille des gains apportent des informations distinctes. Le flow devance la régression sur cinq scènes. Sur la scène 2, la régression obtient 59,0 contre 27,6 pour le flow. Ce seul écart suffit à placer la régression devant le flow en moyenne.

Les corrélations entre personnes ont été calculées avant le retrait des identifiants, avec [le script de synthèse](../scripts/listening_snapshot.py). Les CSV permettent de vérifier les moyennes et les différences par scène. Le recalcul des corrélations entre personnes nécessite les données privées de collecte.

## Juges locaux

Le [panel à trois juges](juges/README.md) couvre 60 extraits de la première étude sur cinq critères. Les 900 notes et 36 contrôles sont disponibles avec les consignes et les résultats du panel initial à deux juges.

## Deuxième étude

Au 23 décembre 2026, aucun fichier de notes Ridge n’était disponible pour l’analyse. Les comparaisons Ridge du bilan sont automatiques. Le [protocole d’écoute](../docs/ECOUTE_ET_PANEL.md) décrit le traitement des sons identiques entre les sélecteurs.
