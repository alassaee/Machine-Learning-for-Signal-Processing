# Préparer un corpus indépendant de Qwen

## État au 20 décembre 2026

Les [index officiels d’AudioCaps v1](https://github.com/cdjkim/audiocaps/tree/master/dataset) contiennent plusieurs descriptions pour chaque source. En regroupant par identifiant vidéo puis en comparant avec les 22 780 identifiants distincts des trois listes TTAS d’origine, on obtient les effectifs suivants.

| Ensemble | Lignes de légendes | Vidéos uniques | Vidéos communes avec TTAS | Présélection | Dont pilote |
|---|---:|---:|---:|---:|---:|
| Validation | 2 475 | 495 | 0 | 100 | 10 |
| Test | 4 875 | 975 | 0 | 200 | 20 |
| Total | 7 350 | 1 470 | 0 | 300 | 30 |

Les [300 candidats](../outputs/local_pilot/corpus/audiocaps/candidates.jsonl) sont fixés avant tout jugement, avec la graine 7030. Les 30 premiers forment le pilote. Le [contrôle de couverture](../outputs/local_pilot/corpus/audiocaps/coverage.json) inclut les empreintes des deux index. Les fichiers sélectionnés n’ont pas été téléchargés ni écoutés. Seuls les index ont été récupérés. Un même son peut avoir été republié avec un autre identifiant.

## Pilote proposé

1. Obtenir les sons auprès des [auteurs d’AudioCaps](https://github.com/cdjkim/audiocaps/blob/master/dataset/README.md) ou employer des ambiances originales accessibles à l’équipe. Contrôler le début de l’extrait, sa durée, sa lisibilité, les doublons audio et les recoupements avec TTAS. Journaliser les exclusions techniques et les remplacements avant d’évaluer les modèles.
2. Pour une étude centrée sur la généralisation, demander à une personne d’écouter le son et de proposer une phrase courte qu’elle dirait dans cette situation. Une autre personne vérifie la cohérence sans connaître les modèles comparés. Si le pilote doit rester entièrement synthétique, utiliser Llama 3.1 8B local en 4 bits sur une description humaine d’AudioCaps tirée avec une graine fixe, sans voisin TTAS, sans phrase Qwen et sans classement automatique. Une phrase par scène, même en cas de sortie médiocre. Conserver le statut et le motif de chaque exclusion.
3. Privilégier des enregistrements de volontaires consentants. Pour isoler le changement d’auteur à voix synthétique comparable au TTAS initial, tester XTTS-v2 avec des voix distinctes autorisées, après vérification de sa disponibilité. L’alternative locale CosyVoice 3 partage le synthétiseur du générateur. Dans les deux cas, choisir des voix hors TTAS. Le pipeline actuel `generate_a2s.py` utilise les exemples de cinq voisins, une banque de voix du train et une sélection par compatibilité. Ces choix le rendent impropre à la production directe de références indépendantes.
4. Faire vérifier les 30 premières paires à l’aveugle en consignant la plausibilité, la clarté et les problèmes techniques. Si le protocole est ajusté à partir de ce pilote, réserver les 270 autres paires à l’évaluation finale. Conserver les cas difficiles, éviter de garder uniquement les références qui plaisent à un juge ou au sélecteur.
5. Comparer chaque système aux mêmes références, et présenter le nouveau corpus séparément du TTAS avant et après filtrage. L’absence de chevauchement des identifiants ne garantit pas que les modèles préentraînés n’ont jamais rencontré ces enregistrements.

## Si les sons AudioCaps ne sont pas accessibles

Les auteurs de [Clotho v2.1](https://zenodo.org/records/4783391) proposent des archives audio et cinq descriptions par extrait. Les sons durent 15 à 30 secondes. Pour une étude à durée fixe, choisir une fenêtre de dix secondes selon une règle écrite d’avance et vérifier que les événements décrits y figurent encore. Garder cette étude distincte des résultats TTAS et AudioCaps. Aucun son Clotho n’a été récupéré.

## Reproduire la liste

Copier les fichiers publics [val.csv](https://github.com/cdjkim/audiocaps/blob/master/dataset/val.csv) et [test.csv](https://github.com/cdjkim/audiocaps/blob/master/dataset/test.csv) dans `outputs/local_pilot/corpus/audiocaps/`. Depuis la racine du dépôt, avec `COSYNTH_DATA` pointant vers les manifestes TTAS, lancer la commande suivante.

```powershell
.\.venv\Scripts\python.exe -B scripts/plan_audiocaps.py
```

Les fichiers audio ne sont pas nécessaires à cette étape. Les champs `youtube_id`, `start_seconds` et `caption_ids` identifient les sources et les descriptions. La colonne `pilot` distingue le premier lot.
