# Rejouer le panel local de CoSynth

Le dépôt contient les consignes, les notes et les contrôles. Le calcul des corrélations utilise les [moyennes anonymisées](../moyennes.csv). Les fichiers audio et les poids des modèles sont conservés séparément.

## Résultats

Le pilote porte sur six scènes par direction et cinq extraits par scène, référence comprise. Les trois juges ont noté les mêmes 60 extraits selon cinq critères. Les 900 notes correspondent à 300 par juge. Les 36 contrôles de plausibilité utilisent un contexte décalé et sont traités séparément. Ce protocole ne couvre ni les duels A/B ni les nouvelles sélections de la deuxième étude d’écoute.

Le tableau donne les corrélations de rang de Spearman entre le score automatique et la moyenne des cinq notes globales humaines, sur 30 extraits par direction.

| Juge ou panel | Ambiance → parole | Parole → ambiance |
|---|---:|---:|
| Qwen2.5-Omni 3B | 0,254 | 0,541 |
| Voxtral Mini 3B | 0,438 | −0,192 |
| Gemma 4 E2B | 0,017 | −0,164 |
| Qwen et Voxtral | 0,396 | 0,311 |
| Les trois juges | 0,419 | 0,102 |

L’ajout de Gemma change peu l’accord observé pour la parole et le réduit pour les ambiances sur cet échantillon. Les cinq extraits d’une scène partagent le même contexte. Six scènes par direction ne permettent pas de conclure qu’un panel est généralement préférable.

Le modèle reçoit le critère, les cinq niveaux et un ou deux fichiers WAV. Il ne reçoit aucune note humaine. Le score utilise les probabilités des chiffres 1 à 5, renormalisées pour calculer leur moyenne pondérée. Le chiffre tiré avec la graine 42 n’est conservé que pour le diagnostic. Le panel standardise les scores de chaque juge par critère et par direction, puis les combine à poids égaux. Chaque juge pris seul est évalué sur la moyenne de ses cinq scores bruts. Gemma utilise la réponse directe avec `enable_thinking=false`. La prise en charge audio de cette version de llama.cpp est expérimentale.

## Vérifier les résultats

Depuis la racine du dépôt, avec Python 3.11 ou plus récent, NumPy et SciPy, exécuter `python scripts/analyze_audio_panel.py`. La sortie doit reproduire [accord.json](accord.json). Les champs `panel_2` et `panel_3` désignent respectivement Qwen avec Voxtral et les mêmes juges avec Gemma. Les champs `cases` de [protocole.json](protocole.json) permettent de relier les scènes du CSV à leurs identifiants.

Le [deuxième passage de Gemma](repetition_gemma.json) a reproduit les 300 scores et les 12 contrôles à l’identique. Dans les contrôles, Gemma donne une note de plausibilité supérieure au contexte d’origine dans trois cas sur six dans chaque direction. Une répétition à paramètres fixes vérifie la stabilité du calcul. Elle ne valide pas la pertinence des notes.

## Refaire les inférences

Utiliser le [serveur llama.cpp b13465](https://github.com/ggml-org/llama.cpp/releases/tag/b13465) et les fichiers GGUF indiqués dans `protocole.json`. Pour chaque modèle voulu, placer son fichier de poids et son projecteur dans le même répertoire. Les sources sont [Qwen](https://huggingface.co/ggml-org/Qwen2.5-Omni-3B-GGUF/tree/main), [Voxtral](https://huggingface.co/ggml-org/Voxtral-Mini-3B-2507-GGUF/tree/main) et [Gemma](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/main).

Avec les chemins du projet configurés selon le [guide d’installation](../../README.md), utiliser `python scripts/replay_audio_panel.py` pour contrôler les 72 fichiers WAV. Avec la petite archive de l’équipe, ajouter `--audio chemin/vers/CoSynth-juges/audio` aux commandes de vérification et d’inférence. Cette option évite le chargement de la configuration locale du projet.

Sur le poste initial, le serveur utilisait une RTX 4070 portable de 8 Go. Adapter les chemins et le nom du périphérique à la machine.

```text
llama-server.exe --list-devices
python scripts/replay_audio_panel.py --judge gemma4 --server ./llama-server.exe --models ./modeles --device Vulkan1
python scripts/analyze_audio_panel.py --replay outputs/panel_replay
```

Utiliser `--judge qwen25`, `--judge voxtral`, `--judge gemma4` ou `--judge all`. Les modèles s’exécutent successivement sur le poste local. Le script reprend les essais interrompus. Choisir un autre dossier avec `--out` pour un nouveau passage. L’analyse réutilise les scores archivés des juges absents du dossier de répétition.

Les empreintes des requêtes incluent les chemins des fichiers. Une copie dans un autre répertoire peut les modifier. Le script vérifie séparément les empreintes du contenu des WAV et des poids. Les scores peuvent varier selon le matériel et la version du serveur.
