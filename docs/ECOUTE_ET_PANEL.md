# Écoute et panel de juges

L’[analyse à trois juges](../results/juges/README.md) porte sur l’étude initiale. Elle ajoute les notes individuelles de Gemma 4 E2B aux notes de Qwen et de Voxtral.

## Étude 2 avec les sélections Ridge

Ouvrir [la page des participants](http://127.0.0.1:8770/) sur le PC. Le bouton **Obtenir mon code** crée un code à quatre chiffres propre à cette étude. Les anciens parcours restent disponibles dans l’étude 1. Pour lancer ou rouvrir l’étude 2 sous Windows, utiliser **Lancer_ecoute.cmd**. La commande équivalente depuis le dépôt est la suivante.

```powershell
.\.venv\Scripts\python.exe scripts/listening_test.py --ridge --admin-port 8771 --open
```

Les volontaires retrouvent les 12 scènes initiales dans un ordre aléatoire propre à leur code. Les extraits changent aussi de position. Les six scènes de parole à noter conservent leurs cinq réponses. Pour les six scènes d’ambiance, on compare la sélection initiale et [Ridge](SELECTEUR.md) sur les mêmes quatre candidats par générateur. Il reste deux systèmes des auteurs et une référence cachée. Les noms des systèmes sont masqués.

| Sorties à noter | Scènes | Réponses distinctes par scène | Notes réelles par parcours |
|---|---:|---:|---:|
| Parole | 6 | 5 | 30 |
| Ambiance, aucun choix modifié | 2 | 5 | 10 |
| Ambiance, un choix modifié | 2 | 6 | 12 |
| Ambiance, deux choix modifiés | 2 | 7 | 14 |
| Total | 12 | | 66 |

Le [tableau local](http://127.0.0.1:8771/admin) calcule les moyennes sur les seuls parcours complets. Le bouton de téléchargement fournit un bilan agrégé sans code individuel. Le bilan compare les mêmes personnes et les mêmes scènes. L’écart global mesure la variation de la note sur 100 sur les six scènes, en attribuant zéro écart aux fichiers identiques. L’autre écart porte sur les quatre scènes modifiées pour la régression et les deux pour le flow. Les décomptes de préférences comparent les notes moyennes par scène modifiée. Le petit effectif limite ces conclusions au pilote.

Les fichiers de collecte de l’étude 2 sont dans `$env:COSYNTH_OUTPUTS\listening_ridge`. Les deux études sont séparées. Les [300 évaluations de l’étude 1](../results/README.md) portent sur le sélecteur initial. Une même personne qui participe aux deux études reste une seule personne. Les codes de reprise ne permettent pas de faire le rapprochement entre les études.

Les sélections viennent de `outputs/local_pilot/selector/{regression,flow}_choices.jsonl`. Le serveur vérifie les WAV initiaux et inclut les empreintes des sons de l’étude dans son identifiant. Chaque fichier identique est joué une fois par scène, avec les systèmes qui partagent sa note dans le champ interne `shared_with`. Le bilan comporte 72 valeurs par système et scène issues de 66 écoutes distinctes par personne. Pour préparer les manifestes du panel, utiliser le dossier séparé ci-dessous. Les juges de l’étude 1 n’ont pas évalué les six nouvelles sorties.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_listening_panel.py --ridge --out outputs/listening_panel_ridge
```

## Étude 1 avec les sélections initiales

1. Brancher le SSD du projet. Dans le dossier du dépôt, exécuter `.\.venv\Scripts\python.exe scripts/listening_test.py`. Si le serveur tourne déjà, aller directement à [l’étude 1](http://127.0.0.1:8766/).
2. Faire choisir **Obtenir mon code**. Le participant garde ses quatre chiffres, y compris un éventuel zéro au début. Aucun nom, courriel ou enregistrement du micro n’est demandé. Le code suffit pour reprendre, il doit rester privé.
3. Le participant écoute le contexte, puis les réponses A à E. Le guide donne une explication et un exemple. Pour chaque extrait, il donne cinq notes de 1 à 5 et une appréciation globale de 0 à 100. Il peut revenir sur les extraits avant de valider.
4. Après **Enregistrer la scène**, le serveur conserve les cinq réponses. Les brouillons de la scène en cours restent dans l’onglet. Après fermeture ou changement d’appareil, le code reprend à la première scène non enregistrée.
5. Garder le serveur accessible pendant le test. Avec le lanceur, Ctrl+C dans la fenêtre arrête le serveur. Une nouvelle exécution relit les mêmes fichiers.

### Consigne à donner aux participants

> Tu entendras des phrases en anglais et des sons d’ambiance. Mets des écouteurs et règle le volume à un niveau confortable. Écoute le contexte puis chaque extrait. Demande-toi si les deux pourraient aller ensemble dans une scène réelle. Une phrase peut convenir sans nommer le bruit. Sépare la qualité du son de la plausibilité de la scène. Il peut y avoir plusieurs réponses crédibles. Tu peux réécouter, prendre une pause ou arrêter à tout moment. Garde ton code de quatre chiffres pour reprendre.

### Pour l’équipe

Par défaut, les participants évaluent les mêmes six scènes de chaque direction, soit 12 scènes et 60 extraits à noter. La sélection se fait parmi les 100 identifiants publics, avec la graine 42. Les scènes ne se répètent pas entre directions si le nombre d’entrées disponibles le permet. L’ordre des scènes et des cinq réponses varie selon le code. Les deux méthodes S→A sont la régression et le flow de la génération complète.

Pour modifier l’échantillon, utiliser les mêmes options `--per-direction` et `--seed` sur le serveur et l’export du panel. Figer les fichiers audio pendant l’étude. Pour une nouvelle étude, utiliser un autre chemin `--ratings` et un nouveau dossier du panel.

Depuis la racine du dépôt dans PowerShell, ces commandes ouvrent deux services distincts. La première est une alternative au lanceur pour des participants sur un **réseau privé de confiance**. La deuxième sert seulement à consulter les résultats sur le PC du projet.

```powershell
.\.venv\Scripts\python.exe scripts/listening_test.py --host 0.0.0.0 --port 8768
.\.venv\Scripts\python.exe scripts/listening_test.py --admin --port 8767
```

- Sur le même Wi-Fi, les volontaires utilisent `http://ADRESSE_LOCALE_DU_PC:8768/`. Exécuter une seule instance de collecte par fichier de notes. Arrêter les autres avant de changer d’adresse. Ne pas publier ce service sur Internet. Le code à quatre chiffres est un pseudonyme de reprise et peut être deviné.
- Sur le PC, [l’administration locale](http://127.0.0.1:8767/admin) donne les noms des systèmes, les extraits, les moyennes et le nombre de parcours terminés. Réserver cet accès à l’équipe. Les moyennes filtrent les anciennes études. Le téléchargement brut inclut toutes les lignes du fichier.
- Conserver ensemble `$env:COSYNTH_OUTPUTS\listening\ratings.jsonl` et `ratings.sessions.jsonl`. Le premier contient les notes, les positions, l’horodatage et les codes. Le second conserve les clés de reprise. Ne pas les publier. Le serveur ne journalise pas les adresses IP.
- Pour essayer sans toucher aux réponses des volontaires, ajouter `--ratings outputs/essai/ratings.jsonl --port 8772` et utiliser ce port. Le même fichier sert à la reprise après redémarrage.

## Panel sur les mêmes extraits

Pour utiliser les deux petits juges audio sur le PC du projet, suivre le [pilote local](PILOTE_LOCAL.md). Ce pilote permet de comparer les notes individuelles aux humains une fois la collecte terminée. Ses contrôles de contexte sont séparés de la collecte.

Les scripts intégrés viennent du travail de Yanis dans `eval` (439ce03). L’export ci-dessous prend les WAV indiqués par `configs/listening.yaml`, y compris la version de chaque système. Les juges automatiques n’ont pas besoin des codes des personnes.

### Préparer et compter les appels, sans envoyer d’audio

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/prepare_listening_panel.py --out outputs/listening_panel
$direction = 'a2s'
$dossier = "outputs/listening_panel/$direction"
$systemes = @()
foreach ($fichier in Get-ChildItem -LiteralPath $dossier -Filter '*.jsonl') {
    $systemes += '--system', "$($fichier.BaseName)=$($fichier.FullName)"
}
$resultats = "outputs/listening_panel/results/$direction"
& $py scripts/eval_new.py run --direction $direction @systemes --out $resultats --dry-run
```

Répéter à partir de `$direction = 's2a'` pour l’autre direction. Les arguments incluent quatre systèmes. La référence est ajoutée automatiquement. Le dossier de SpeechAudioLM est lu depuis `SPEECHAUDIOLM_ROOT`, sinon depuis `<cache>/src/SpeechAudioLM`.

Avec la configuration par défaut des 12 scènes, chaque direction représente 150 notes individuelles et 240 comparaisons par juge. Cela donne 390 appels locaux Qwen et 990 appels par fournisseur distant **par direction**, avant les éventuelles tentatives supplémentaires. Une deuxième passe indépendante ajoute le même budget de départ.

### Tester hors ligne

```powershell
$essai = "outputs/listening_panel/offline/$direction"
& $py scripts/eval_new.py run --direction $direction @systemes --out $essai --offline
& $py scripts/eval_new.py run --direction $direction @systemes --out $essai --offline --retest
& $py scripts/eval_new.py summarize --out $essai
```

Les trois juges de simulation produisent des nombres artificiels. Ils valident le parcours informatique uniquement. Ne pas utiliser ces scores dans le rapport. Les comparaisons aux humains et aux métriques du papier refusent les résultats simulés.

### Lancer une vraie mesure

Faire d’abord un plan limité à un exemple et un critère pour chiffrer un essai. Les paramètres de cette commande ne contactent aucun fournisseur.

```powershell
& $py scripts/eval_new.py run --direction $direction @systemes --out "outputs/listening_panel/pilote/$direction" --judges gemini,openai_audio --max-samples 1 --criteria scenario_plausibility --no-pairwise --dry-run
```

- `--judges` accepte `gemini`, `openai_audio` et `qwen3_omni` séparés par des virgules. Seul Qwen est local et nécessite les poids et une machine adaptée au modèle 30B. Le test hors ligne ne vérifie pas la mémoire disponible pour ce modèle.
- Pour un juge distant, les clés correspondantes sont `GEMINI_API_KEY` et `OPENAI_API_KEY` dans l’environnement ou le fichier local `.env`. Les variables du système ont priorité. Ne pas mettre de clé dans Git.
- Pour exécuter une commande planifiée avec des juges distants, remplacer `--dry-run` par `--allow-api` uniquement après vérification du budget et du droit de transmettre les extraits. Les WAV et la consigne partent aux fournisseurs sélectionnés. Pour Qwen seul, retirer `--dry-run` sans ajouter d’autorisation externe.
- Conserver les mêmes arguments et le même dossier pour reprendre les échecs. Réserver un nouveau dossier à une autre configuration. L’option `--retest` utilise un cache séparé après la première passe complète.
- Pour le panel complet, choisir les juges sur la commande de planification initiale avec `--out $resultats`. Les variantes sur un seul exemple se trouvent dans le dossier pilote.

### Analyser après la collecte

```powershell
& $py scripts/eval_new.py summarize --out $resultats
& $py scripts/compare_humans.py --out $resultats --ratings "$env:COSYNTH_OUTPUTS\listening\ratings.jsonl"
```

Le fichier `summary.json` indique la couverture, les échecs et les abstentions, les scores par juge, les comparaisons appariées et le test-retest si disponible. `human_agreement.json` compare les notes humaines moyennes aux juges et au panel, par critère et globalement, sans publier les codes. Inspecter le nombre d’entrées appariées et les exclusions. Les corrélations indéfinies restent nulles. Avec six entrées par direction, il s’agit d’un pilote exploratoire.
