# Sélecteur d’ambiances pour une phrase parlée

Le sélecteur classe quatre sons déjà générés. Il conserve les modèles de génération et le nombre de candidats. La première étude garde ses choix historiques. La [deuxième étude d’écoute](ECOUTE_ET_PANEL.md) compare Ridge avec ces choix pour la régression et le flow sur les mêmes six phrases.

## Résultat sur les 1 878 phrases de test

Avec le flow, Ridge augmente la similarité moyenne avec la référence de 0,0073. Pour la régression, l’intervalle de confiance de l’écart inclut zéro. Les deux règles de sélection restent disponibles pour comparer les résultats à l’écoute.

Chaque méthode utilise les quatre sons d’origine par phrase, générés avec 100 pas AudioLDM. La mesure principale est le cosinus dans CLAP LAION entre l’ambiance retenue et l’ambiance de référence. Le changement de sélecteur n’ajoute aucun rendu.

| Génération | Choix enregistré de f_es | Nouveau choix | Écart moyen | IC à 95 % de l’écart |
|---|---:|---:|---:|---:|
| Flow | 0,4667 | 0,4740 | +0,0073 | +0,0016 à +0,0128 |
| Régression MLP | 0,5274 | 0,5288 | +0,0014 | −0,0015 à +0,0042 |

Pour le flow, le sélecteur change 882 choix. Le nouveau son est plus proche de la référence dans 472 cas et moins proche dans 410. Pour la régression, 1 036 choix changent, avec 525 gains et 511 pertes. Le chiffre moyen de la régression reste supérieur à celui du flow.

### Pourquoi la moyenne du flow progresse

Les rangs sont calculés pour chaque phrase selon la similarité LAION des quatre sons à la référence. Le rang 1 correspond au plus proche. Ce diagnostic est descriptif.

| Méthode et sélection | Rang 1 | Rang 2 | Rang 3 | Rang 4 |
|---|---:|---:|---:|---:|
| Flow, f_es | 666 | 497 | 385 | 330 |
| Flow, nouveau | 663 | 570 | 388 | 257 |
| Régression, f_es | 482 | 497 | 467 | 432 |
| Régression, nouveau | 499 | 482 | 479 | 418 |

Sur le flow, le dernier choix passe de 17,6 % à 13,7 %. Le taux de premiers choix reste voisin de 35 % (35,46 % puis 35,30 %). Si on connaissait la référence à l’avance, choisir systématiquement le meilleur des quatre donnerait 0,5684. Le gain observé correspond donc à une baisse de la fréquence des derniers choix. L’objectif initial de retrouver plus souvent le meilleur reste ouvert.

### Autres contrôles

- Sur les mêmes WAV 16 bits, le gain du nouveau sélecteur face à `f_es` recalculé atteint +0,0068 pour le flow, avec un intervalle de +0,0011 à +0,0123. Pour la régression, il vaut +0,0023, avec un intervalle de −0,0005 à +0,0051.
- L’écart de similarité entre la référence attendue et les 1 877 autres ambiances passe de 0,2555 à 0,2589 pour le flow et de 0,3145 à 0,3153 pour la régression. Le rappel de la bonne référence parmi les dix premières recule légèrement, de 9,90 % à 9,64 % pour le flow et de 10,38 % à 10,22 % pour la régression.
- La compatibilité mesurée par `f_eval_whisper` passe de 0,8275 à 0,8258 pour le flow et de 0,9003 à 0,9002 pour la régression. Les deux intervalles de différence incluent zéro. Ce juge a son propre entraînement mais partage les encodeurs du sélecteur.
- Aucune annotation humaine n’a servi à l’ajustement ni à la mesure. La préférence des personnes reste à établir. Une référence unique ne couvre pas toutes les ambiances plausibles pour une phrase.

## Vérifications et méthode

1. Les 64 phrases de développement proviennent de la validation S→A. Elles excluent les dix phrases du pilote initial. Pour chaque phrase, quatre tirages du flow et quatre de la régression utilisent les mêmes graines de synthèse. Le pilote emploie 24 pas AudioLDM. Le flow conserve 50 pas et un guidage de 1.
2. Les cinq indices sont la compatibilité non saturée de `f_es`, le cosinus avec le vecteur prédit par le MLP, le cosinus avec la transcription encodée, la similarité moyenne avec les trois autres candidats et la similarité avec le centre des ambiances d’entraînement. Ils utilisent les vecteurs Whisper et CLAP AudioLDM du projet. Aucun des cinq ne reçoit l’ambiance de référence ni les notes humaines.
3. Une régression Ridge ajuste les coefficients pour prédire les écarts de similarité CLAP AudioLDM à la vraie ambiance entre candidats d’une même phrase et d’une même méthode. La pénalité vaut 0,1 après standardisation. Les scores servent à classer les sons. Ils ne représentent ni des probabilités ni des appréciations sur cinq.
4. La validation croisée à quatre groupes conserve les deux séries d’une même phrase dans le même groupe. Le cosinus interne passe de 0,384 à 0,412 pour le flow et de 0,447 à 0,453 pour la régression. Cette validation concerne le sélecteur. Les modèles de départ ont déjà utilisé la validation pour choisir leurs points de sauvegarde.
5. Les coefficients ont été figés avant la mesure sur les 1 878 phrases du test. Ce test a déjà servi aux comparaisons antérieures du projet. Aucun de ses identifiants ne figure dans le lot d’ajustement du sélecteur ni dans les 15 033 entrées d’entraînement S→A. Les 15 024 fichiers d’origine ont été conservés. Le choix est enregistré avant le chargement de CLAP LAION et des références de test.
6. Les intervalles à 95 % utilisent 10 000 rééchantillonnages appariés par phrase avec la graine 42. Les modèles, les candidats et les coefficients sont fixes. Les deux méthodes utilisent les mêmes 1 878 phrases. Les 15 024 WAV ne sont pas des observations indépendantes.

### Contrôle du format audio

Le générateur initial classe les signaux en virgule flottante avant leur conversion en WAV PCM 16 bits. Après relecture, les scores de `f_es` restent très corrélés aux scores stockés (0,998 pour les deux méthodes), mais le premier choix change pour 84 phrases du flow et 132 de la régression. La quantification et les différences de calcul entre exécutions peuvent y contribuer. La comparaison principale conserve le candidat consigné dans le manifeste. La seconde comparaison recalcule `f_es` à partir des mêmes WAV que le nouveau sélecteur. L’option de génération avec le nouveau sélecteur reproduit la conversion PCM 16 bits avant de calculer les vecteurs.

### Retour sur les dix phrases du pilote initial

Le même sélecteur a été appliqué aux 160 fichiers antérieurs sur ces dix phrases de validation. Ce contrôle est exploratoire. Les ambiances ont été générées avec 50 pas AudioLDM.

| Méthode | Ancien cosinus LAION | Nouveau | Meilleur candidat trouvé, avant → après |
|---|---:|---:|---:|
| Flow | 0,432 | 0,447 | 4 → 5 |
| Régression MLP | 0,511 | 0,496 | 2 → 3 |
| MLP et flow à parts égales | 0,482 | 0,486 | 1 → 1 |
| MLP et Ridge à parts égales | 0,467 | 0,490 | 2 → 2 |

Le mélange MLP–flow conserve donc une marge d’amélioration. Sur ce lot, une sélection qui aurait accès à la référence atteindrait 0,593.

## Utilisation locale

Un essai de bout en bout a produit huit fichiers WAV sur deux phrases de validation, à 24 pas. Sur le CPU, les sons relus donnent les deux mêmes choix que le GPU. Chaque sortie retenue est identique au fichier candidat correspondant.

Le [fichier de coefficients](../configs/selector_s2a.json) inclut les empreintes des deux modèles requis. L’option `--selector` active les nouveaux scores. Le script conserve le comportement antérieur si cette option est absente. Il empêche d’écraser une génération existante avec le nouveau sélecteur.

Exemple PowerShell depuis la racine du dépôt, pour deux phrases de validation avec les modèles locaux.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:HF_HOME = 'D:\mlsp\hf'
$env:HF_HUB_OFFLINE = '1'
& $py -B scripts/generate_s2a.py --prior flow --selector configs/selector_s2a.json --split val --limit 2 --system flow_selector_exemple
```

Pour la régression, utiliser `--prior regression` et un nom de système distinct. Les chemins par défaut supposent que les fichiers de poids du projet sont dans les répertoires configurés. Les arguments `--selector-regression` et `--compat-checkpoint` permettent de fournir leur emplacement explicitement. Les empreintes sont vérifiées avant chargement.

### Réutiliser les calculs

Les [statistiques de test](../outputs/local_pilot/selector/test_summary.json), les [contrôles sur dix phrases](../outputs/local_pilot/selector/pilot_summary.json) et les [manifestes d’évaluation](../outputs/local_pilot/selector/manifests/s2a) résident dans le répertoire local ignoré par Git. Les manifestes pointent vers les WAV déjà présents sur le SSD. Ils permettent de lancer le panel séparément de la collecte humaine. Le code de l’étude du sélecteur est distinct.

```powershell
& $py -B scripts/selector_experiment.py test --compat-eval outputs/local_pilot/compat/f_eval_whisper/model.pt
& $py -B scripts/selector_experiment.py export
& $py -B scripts/selector_experiment.py pilot --device cpu --batch 4
```

Les étapes `test` et `pilot` réutilisent les vecteurs en cache. Pour réentraîner le sélecteur, `scripts/render_selector_dev.py` construit le lot de développement dans un répertoire neuf à partir des paramètres du pilote initial. Le lot existe déjà sur ce poste. `scripts/selector_experiment.py fit --out outputs/local_pilot/selector_bis` permet de refaire l’ajustement dans un autre dossier.
