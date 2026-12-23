# CoSynth · Guide du code

Ce projet étudie deux questions. Quelle ambiance pourrait accompagner une phrase parlée ? Et, à partir d’un son de fond, que pourrait dire quelqu’un dans cette scène ?

Les **212 fichiers** ci-dessous sont classés par rôle. Chaque ligne indique ce que fait le fichier et ce qu’il faut vérifier en le lisant. Les chemins partent de la racine du dépôt. Les données, les modèles téléchargés, les notes individuelles et les résultats locaux restent en dehors de cet inventaire.

## Par où commencer

1. **Repérer les entrées.** `scripts/build_manifests.py` décrit les scènes retenues. Chaque ligne d’un manifeste JSONL associe un identifiant à une scène. `scripts/cache_embeddings.py` convertit les fichiers audio en vecteurs numériques réutilisables.
2. **Comprendre ce qui est appris.** `src/cosynth/models/compat.py` estime si une parole et une ambiance vont ensemble. `src/cosynth/models/prior.py` propose une représentation de l’ambiance à partir de la parole. Les poids des grands modèles préentraînés restent fixes.
3. **Suivre une génération.** Lire `src/cosynth/pipelines/s2a.py` ou `src/cosynth/pipelines/a2s.py`, puis le script `generate_*.py` correspondant. Le module explique le calcul. Le script charge les modèles, découpe le travail en lots et enregistre les fichiers.
4. **Retrouver le résultat.** `src/cosynth/pipelines/outputs.py` écrit le son choisi et ses métadonnées. `src/cosynth/eval/io/manifest.py` les relit. `src/cosynth/eval/pipeline.py` vérifie qu’on compare les mêmes scènes.
5. **Vérifier l’évaluation.** `src/cosynth/eval/judges/prompts.py` prépare les consignes des juges. `src/cosynth/eval/listening.py` organise l’écoute humaine. `tests/test_s2a_selector.py` permet de suivre les décisions de Ridge sur de petits exemples.

## Une scène dans les deux sens

**Parole vers ambiance, ou S2A.** Imaginons la phrase « Le train arrive sur la voie deux ». Whisper extrait les caractéristiques de la voix et transcrit les mots. CLAP transforme aussi le texte en vecteur. La régression prédit un vecteur d’ambiance que l’on peut rendre plusieurs fois avec des graines différentes. Le flow peut proposer plusieurs vecteurs à partir de bruits distincts. AudioLDM produit quatre sons avec les réglages actuels. Le sélecteur les classe après les avoir réencodés.

**Ambiance vers parole, ou A2S.** Partons à présent du bruit d’une gare. CLAP cherche les cinq ambiances d’entraînement les plus proches. Les descriptions et les répliques associées servent d’exemples à Llama. Le réglage courant produit huit répliques. CosyVoice synthétise les voix. Le modèle de compatibilité aide à choisir la prise qui convient le mieux à l’ambiance. Les deux exemples sont illustratifs.

## Comment retrouver le choix final

Prenons une ligne fictive de `manifest.jsonl`. Si `model_extra.scores` vaut `[0.21, 0.47, 0.32, 0.11]`, le meilleur score est 0,47. L’indice `model_extra.chosen` vaut donc **1** puisque Python commence à zéro. Le deuxième chemin dans `model_extra.candidate_files` désigne ce candidat si les rendus ont été conservés. Le champ `output_file` donne le chemin du fichier final. Un score sert ici à classer les candidats d’une même scène.

**Sélecteur initial et Ridge.** Le score de compatibilité `f`, aussi appelé `f_es` dans les expériences, mesure l’accord entre la phrase et le son. Ridge le combine avec quatre autres signaux. Il mesure la proximité avec la prédiction de la régression, avec le texte transcrit, avec les autres candidats et avec l’ambiance moyenne d’entraînement. Ses poids sont ajustés en validation. La référence de test reste hors du choix.

**Juges et biais A/B.** Les juges peuvent donner une note par critère ou comparer deux sorties. Dans un duel, inverser les deux sons permet de vérifier si le juge suit le son ou la lettre. Une préférence systématique pour A rend ces duels peu fiables pour classer les systèmes. Elle ne modifie aucun son déjà retenu par le sélecteur. Les notes par critère et les notes humaines suivent leurs propres calculs.

**Écoute humaine.** Les lettres à l’écran désignent les positions des extraits dans une scène. Leur ordre dépend du participant et de la scène. La première étude comprend 60 extraits. La deuxième ajoute les choix de Ridge et présente 66 extraits distincts pour 72 associations entre scènes et systèmes. Un son commun à deux sélecteurs est joué une fois et sa note est attribuée aux deux. Les deux études ont des fichiers de réponses séparés.

## Ce qu’on peut conclure

Le test interne compte **1 878 entrées S2A et 2 197 entrées A2S**. Leur somme donne 4 075 entrées réparties sur deux tâches. Une même scène peut servir dans les deux sens. Pour comparer avec les rendus publiés des auteurs, les fichiers disponibles limitent le test à 100 scènes par direction.

Le score `f_eval` est entraîné sur d’autres paires que le sélecteur. La variante WavLM change l’encodeur de parole tout en conservant le même encodeur d’ambiance CLAP. Cette vérification est donc partiellement indépendante. Une meilleure similarité de vecteurs ne suffit pas à établir une préférence humaine.

## Reproduire une vérification

Après l’installation indiquée dans le README, ouvrir un terminal à la racine du dépôt avec l’environnement Python du projet activé.

```powershell
python main.py
python -m pytest -q tests/test_s2a_selector.py tests/eval/test_reliability.py
python -m pytest -q
```

Les vérifications de compatibilité avec SpeechAudioLM utilisent la copie locale indiquée par `SPEECHAUDIOLM_ROOT`. Les expériences complètes demandent aussi les données TTAS, les modèles et les fichiers de résultats indiqués dans les configurations. Les notes des participants restent sur le poste de collecte.

Pour l’étude Ridge, vérifier les fichiers `regression_choices.jsonl` et `flow_choices.jsonl` dans `outputs/local_pilot/selector/` et les WAV correspondants. Les étapes de préparation et d’export figurent dans `docs/SELECTEUR.md`. Pour reprendre la collecte, suivre `docs/ECOUTE_ET_PANEL.md`.

## Répertoire des fichiers

- [Prise en main](#part01) · 9 fichiers
- [Environnement](#part02) · 8 fichiers
- [Configuration](#part03) · 10 fichiers
- [Préparation des données](#part04) · 13 fichiers
- [Encodage audio et texte](#part05) · 6 fichiers
- [Modèles appris](#part06) · 5 fichiers
- [Chaînes de génération](#part07) · 8 fichiers
- [Entraînement et génération](#part08) · 4 fichiers
- [Sélecteur et variantes](#part09) · 9 fichiers
- [Pilotage de l’évaluation](#part10) · 5 fichiers
- [Mesures et statistiques](#part11) · 22 fichiers
- [Juges](#part12) · 17 fichiers
- [Contrôles des duels](#part13) · 12 fichiers
- [Écoute humaine](#part14) · 10 fichiers
- [Tests des modèles](#part15) · 13 fichiers
- [Tests de l’évaluation](#part16) · 28 fichiers
- [Tests des expériences](#part17) · 13 fichiers
- [Documentation](#part18) · 12 fichiers
- [Manuscrit de travail](#part19) · 8 fichiers

<a id="part01"></a>

### 01 · Prise en main

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`README.md`](../README.md) | Présente le projet, les auteurs, les prérequis et les commandes pour reproduire les expériences. | Commencer par l’installation et les chemins des données. Les deux sens de génération partagent une partie des modèles. |
| [`main.py`](../main.py) | Affiche les principales commandes et le chemin du guide. | Exécuter `python main.py` pour se repérer. Cette commande ne charge aucun modèle. |
| [`Lancer_ecoute.cmd`](../Lancer_ecoute.cmd) | Lance la deuxième étude d’écoute sous Windows et ouvre la page dans le navigateur. | Cherche Python dans .venv. L’interface utilise le port 8770 et la consultation des résultats le port 8771. |
| [`src/cosynth/__init__.py`](../src/cosynth/__init__.py) | Déclare le paquet principal cosynth. | Le fichier est vide. Importer le paquet seul ne charge aucun modèle. |
| [`.env.example`](../.env.example) | Donne les noms des variables d’environnement pour les données, les modèles et les accès facultatifs. | Faire une copie locale nommée .env pour ses propres chemins. Garder les clés privées hors de l’archive. |
| [`.gitattributes`](../.gitattributes) | Impose les fins de ligne Unix pour les scripts shell et les tâches Slurm. | Évite les erreurs de lancement sur le serveur Linux après une modification sous Windows. |
| [`.gitignore`](../.gitignore) | Écarte les environnements, les fichiers de travail, les données, les sorties lourdes et les secrets locaux du suivi Git. | Le dossier outputs/ contient les résultats locaux. Le répertoire output/pdf/ au singulier contient le manuscrit. |
| [`pyproject.toml`](../pyproject.toml) | Déclare le paquet Python cosynth, la version minimale de Python et les règles de formatage. | Setuptools inclut les pages HTML du test d’écoute. Pytest recherche les tests dans tests/. |
| [`requirements.txt`](../requirements.txt) | Liste les bibliothèques nécessaires à l’installation de base et installe le projet en mode modifiable. | La dernière ligne permet de tester les modifications dans src directement. CosyVoice a son propre environnement. |

<a id="part02"></a>

### 02 · Environnement

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`notebooks/colab_setup.ipynb`](../notebooks/colab_setup.ipynb) | Prépare une session Colab, monte Drive, récupère le dépôt et installe les dépendances. | Lit les jetons dans les secrets Colab. Termine par une vérification de Python, du GPU, des tests et des chemins. |
| [`scripts/check_clap_space.py`](../scripts/check_clap_space.py) | Compare les poids de deux versions de CLAP et les vecteurs produits pour les mêmes descriptions. | Le minimum des similarités cosinus doit dépasser 0,999 pour que la vérification réussisse. |
| [`scripts/check_hf_access.py`](../scripts/check_hf_access.py) | Vérifie si le compte Hugging Face configuré peut accéder aux modèles du projet. | Le diagnostic distingue les accès refusés des dépôts introuvables avant de télécharger les poids. |
| [`scripts/convert_audioldm_clap.py`](../scripts/convert_audioldm_clap.py) | Extrait les poids CLAP du modèle AudioLDM et les convertit au format Transformers. | Vérifie la somme de contrôle du fichier source puis enregistre le modèle, le prétraitement audio et le tokenizer. |
| [`scripts/setup_valeria.sh`](../scripts/setup_valeria.sh) | Prépare l’environnement Python de la grappe Valeria et installe les dépendances du projet. | Crée le dossier des journaux avant la soumission des tâches Slurm. |
| [`scripts/slurm/cpu.sbatch`](../scripts/slurm/cpu.sbatch) | Soumet une commande à Slurm sur la partition CPU et charge l’environnement commun. | Réserve huit processeurs et 32 Go pendant quatre heures au maximum. La sortie va dans le dossier logs. |
| [`scripts/slurm/env.sh`](../scripts/slurm/env.sh) | Charge les modules de Valeria et active l’environnement Python pour les tâches Slurm. | Les scripts CPU et GPU importent ce fichier. Les variables locales de .env sont chargées si le fichier existe. |
| [`scripts/slurm/gpu.sbatch`](../scripts/slurm/gpu.sbatch) | Exécute la commande demandée sur la partition GPU de Valeria après avoir affiché les ressources graphiques disponibles. | La réservation prévoit quatre processeurs, 16 Go de mémoire et une durée maximale de deux heures. |

<a id="part03"></a>

### 03 · Configuration

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/config.py`](../src/cosynth/config.py) | Charge le fichier .env et fusionne les paramètres avec OmegaConf. | La configuration de base est lue en premier. Les fichiers spécialisés puis les arguments de commande peuvent remplacer ses valeurs. |
| [`configs/a2s.yaml`](../configs/a2s.yaml) | Configure la production de parole à partir d’une ambiance. | Prévoit cinq voisins, huit phrases candidates, le modèle de rédaction en 4 bits et les voix disponibles pour CosyVoice. |
| [`configs/base.yaml`](../configs/base.yaml) | Définit les chemins, les modèles, les sources TTAS et les réglages communs aux expériences. | Centralise aussi les options des juges et les paramètres des intervalles de confiance. Un modèle déclaré ici n’a pas forcément été exécuté. |
| [`configs/compat.yaml`](../configs/compat.yaml) | Paramètre l’entraînement du modèle qui mesure la compatibilité entre parole et ambiance. | Définit les exemples négatifs difficiles, la température et le critère de validation R@10 parmi 100 candidats. |
| [`configs/embeddings.yaml`](../configs/embeddings.yaml) | Règle la taille des lots et la transcription Whisper. | Précise la langue anglaise, la précision des calculs et la longueur maximale de la transcription. |
| [`configs/listening.yaml`](../configs/listening.yaml) | Définit les scènes, les systèmes, la référence cachée et les questions de la première étude. | Six scènes par direction avec cinq réponses chacune, soit 60 extraits à noter. Le port par défaut est 8766. |
| [`configs/listening_ridge.yaml`](../configs/listening_ridge.yaml) | Adapte la configuration d’écoute pour inclure les sélections Ridge dans la deuxième étude. | Change le port et le fichier de notes. Le répertoire de choix Ridge doit exister pour lancer cette étude. |
| [`configs/prior.yaml`](../configs/prior.yaml) | Règle la taille des réseaux de régression et de flow ainsi que leur apprentissage. | Indique où lire les paires de vecteurs et combien de pas utiliser pour échantillonner le flow. |
| [`configs/s2a.yaml`](../configs/s2a.yaml) | Configure la production d’ambiances à partir d’une phrase parlée. | Prévoit quatre candidats de dix secondes et distingue les 50 pas du flow des 100 pas de génération AudioLDM. |
| [`configs/selector_s2a.json`](../configs/selector_s2a.json) | Conserve les cinq poids appris par Ridge, dans l’ordre exact attendu par le sélecteur. | Les 64 identifiants de validation et les empreintes des deux modèles permettent de contrôler les données et les poids utilisés. |

<a id="part04"></a>

### 04 · Préparation des données

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/data/__init__.py`](../src/cosynth/data/__init__.py) | Déclare le sous-paquet consacré aux données. | Le fichier vide permet d’importer chaque outil de lecture séparément. |
| [`src/cosynth/data/audio.py`](../src/cosynth/data/audio.py) | Charge un fichier audio, ramène ses canaux en mono et ajuste la fréquence au besoin. | Les encodeurs reçoivent ainsi un signal à la fréquence attendue, même si le fichier source a une autre fréquence. |
| [`src/cosynth/data/loading.py`](../src/cosynth/data/loading.py) | Fournit les ensembles d’entraînement et de validation aux scripts d’apprentissage. | Lit les fichiers de vecteurs en mode normal. En mode synthétique, les deux partitions sont tirées séparément dans le même univers simulé. |
| [`src/cosynth/data/manifests.py`](../src/cosynth/data/manifests.py) | Lit et écrit les listes JSONL et applique les décisions de filtrage du corpus TTAS. | La fonction `compat_half` attribue un identifiant à une seule des deux moitiés réservées à f et à f_eval. |
| [`src/cosynth/data/pairs.py`](../src/cosynth/data/pairs.py) | Réunit les identifiants, les vecteurs de parole et les vecteurs d’ambiance dans PairEmbeddings. | Une sélection réordonne ensemble les trois éléments. Un identifiant absent entraîne une erreur explicite. |
| [`src/cosynth/data/synthetic.py`](../src/cosynth/data/synthetic.py) | Simule des paires numériques de parole et d’ambiance qui partagent des scènes latentes. | Permet de vérifier un apprentissage sur des données contrôlées sans disposer des enregistrements TTAS. |
| [`scripts/build_manifests.py`](../scripts/build_manifests.py) | Croise les listes TTAS et le registre d’admissibilité pour retenir les scènes valides dans chaque sens. | Écrit six fichiers JSONL, un par tâche et par partition. Un écart avec les effectifs attendus signale un problème de données. |
| [`scripts/cache_embeddings.py`](../scripts/cache_embeddings.py) | Encode la parole et l’ambiance des scènes TTAS pour éviter de recalculer leurs vecteurs à chaque expérience. | Les fichiers .pt contiennent les paires de vecteurs. Avec Whisper, les transcriptions sont aussi disponibles en JSONL. |
| [`scripts/cache_wavlm_eval.py`](../scripts/cache_wavlm_eval.py) | Prépare les vecteurs de parole WavLM pour évaluer les systèmes avec un autre encodeur. | Aligne les identifiants avec les données Whisper, vérifie la séparation des partitions et réutilise les vecteurs CLAP disponibles. |
| [`scripts/derive_embeddings.py`](../scripts/derive_embeddings.py) | Découpe le cache commun en sous-ensembles S2A et A2S selon les identifiants des manifestes. | Sépare aussi les exemples d’entraînement destinés à f et à f_eval en conservant l’ordre des transcriptions. |
| [`scripts/download_paper_samples.py`](../scripts/download_paper_samples.py) | Récupère les extraits WAV publiés avec l’article à la révision GitHub indiquée dans la configuration. | L’option `--kind` détermine les extraits à récupérer. Les fichiers de la taille attendue sont réutilisés. |
| [`scripts/export_eval_manifests.py`](../scripts/export_eval_manifests.py) | Associe les WAV d’un système aux lignes TTAS dans le format attendu par l’évaluateur. | Signale les identifiants manquants avant d’écrire le JSONL. Un dossier témoin peut limiter l’export aux scènes communes. |
| [`scripts/plan_audiocaps.py`](../scripts/plan_audiocaps.py) | Sélectionne dans les métadonnées AudioCaps 100 vidéos de validation et 200 de test en excluant les sources déjà présentes dans TTAS. | Les 30 premières forment le pilote. candidates.jsonl et coverage.json décrivent le plan sans télécharger d’audio. |

<a id="part05"></a>

### 05 · Encodage audio et texte

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/embeddings/__init__.py`](../src/cosynth/embeddings/__init__.py) | Déclare le sous-paquet des encodeurs. | Le fichier est vide. Seul le module demandé importe les dépendances de l’encodeur. |
| [`src/cosynth/embeddings/cache.py`](../src/cosynth/embeddings/cache.py) | Associe les vecteurs Whisper au vecteur CLAP du texte transcrit, puis traite les paires par lots. | Renvoie les vecteurs appariés et les transcriptions dans le même ordre que les scènes d’entrée. |
| [`src/cosynth/embeddings/clap.py`](../src/cosynth/embeddings/clap.py) | Transforme du texte ou des sons en vecteurs comparables avec le modèle CLAP choisi. | Une comparaison doit employer des vecteurs du même espace. Les variantes AudioLDM et LAION ont des poids distincts. |
| [`src/cosynth/embeddings/clap_conversion.py`](../src/cosynth/embeddings/clap_conversion.py) | Convertit les noms et la structure des poids CLAP d’origine au format attendu par Transformers. | Cette conversion rend l’encodeur utilisé par AudioLDM accessible pour préparer les vecteurs cibles. |
| [`src/cosynth/embeddings/wavlm.py`](../src/cosynth/embeddings/wavlm.py) | Calcule une autre représentation acoustique de la parole à 16 kHz avec WavLM. | Sert à vérifier la sensibilité de l’évaluation au choix de l’encodeur. La transcription renvoyée est vide. |
| [`src/cosynth/embeddings/whisper.py`](../src/cosynth/embeddings/whisper.py) | Transcrit la parole et résume les états de Whisper par leur moyenne et leur écart type. | Le masque empêche les zones de remplissage d’un lot de modifier les statistiques des phrases courtes. |

<a id="part06"></a>

### 06 · Modèles appris

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/models/__init__.py`](../src/cosynth/models/__init__.py) | Déclare le sous-paquet des modèles. | Ce fichier vide laisse le choix du réseau aux scripts qui lancent les expériences. |
| [`src/cosynth/models/compat.py`](../src/cosynth/models/compat.py) | Apprend à rapprocher les paires parole et ambiance qui vont ensemble et à écarter les autres. | Deux réseaux projettent les entrées dans un espace commun. Le module sait choisir des contre-exemples proches et calibrer le score. |
| [`src/cosynth/models/layers.py`](../src/cosynth/models/layers.py) | Regroupe la standardisation des données, les blocs résiduels et l’encodage du temps pour le flow. | Les réseaux réutilisent ces composants. Une fonction compte aussi leurs paramètres. |
| [`src/cosynth/models/prior.py`](../src/cosynth/models/prior.py) | Propose un vecteur d’ambiance à partir de la parole par recherche de voisins, régression ou flow. | La régression répète sa prédiction pour chaque rendu. Le flow part de plusieurs tirages de bruit et les transforme progressivement. |
| [`src/cosynth/models/training.py`](../src/cosynth/models/training.py) | Entraîne les réseaux par lots avec AdamW, réduit le taux d’apprentissage et limite les gradients. | Évalue périodiquement le modèle puis remet en mémoire les poids qui ont donné la meilleure valeur de validation. |

<a id="part07"></a>

### 07 · Chaînes de génération

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/pipelines/__init__.py`](../src/cosynth/pipelines/__init__.py) | Déclare le sous-paquet qui assemble les modèles de génération. | Le fichier vide permet de charger le traitement d’une seule direction. |
| [`src/cosynth/pipelines/a2s.py`](../src/cosynth/pipelines/a2s.py) | Cherche des ambiances voisines, construit la consigne pour le rédacteur et classe les voix synthétisées. | Les méthodes de rédaction, de synthèse et de classement peuvent être exécutées séparément. La voix originale est conservée pour la sortie. |
| [`src/cosynth/pipelines/audioldm.py`](../src/cosynth/pipelines/audioldm.py) | Charge AudioLDM, vérifie son découpage du texte et génère des signaux à partir des vecteurs CLAP. | Chaque rendu reçoit une graine aléatoire distincte. Le chargement sait aussi utiliser les fichiers disponibles hors ligne. |
| [`src/cosynth/pipelines/cosyvoice_worker.py`](../src/cosynth/pipelines/cosyvoice_worker.py) | Exécute le modèle de synthèse dans son environnement Python dédié. | Reçoit les demandes du processus principal et lui transmet le résultat de la synthèse vocale. |
| [`src/cosynth/pipelines/outputs.py`](../src/cosynth/pipelines/outputs.py) | Écrit le WAV choisi, les autres candidats demandés et une ligne de manifeste par scène. | Le manifeste relie les fichiers aux identifiants. Le mode de reprise reconnaît les scènes déjà traitées. |
| [`src/cosynth/pipelines/s2a.py`](../src/cosynth/pipelines/s2a.py) | Transforme les vecteurs proposés en sons, réencode les rendus puis retient le meilleur score pour chaque phrase. | La méthode `_score_candidates` choisit la règle de classement. Sans modèle de sélection, tous les scores valent zéro et le premier rendu est conservé. |
| [`src/cosynth/pipelines/speakers.py`](../src/cosynth/pipelines/speakers.py) | Prépare les voix de référence et envoie les textes au processus de synthèse CosyVoice. | Pour chaque texte, associe l’enregistrement de la voix choisie à sa transcription de référence. |
| [`src/cosynth/pipelines/writers.py`](../src/cosynth/pipelines/writers.py) | Utilise Llama pour proposer plusieurs répliques à partir des exemples retrouvés. | Contrôle la diversité des textes, extrait la nouvelle réplique et permet un chargement en 4 bits. |

<a id="part08"></a>

### 08 · Entraînement et génération

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`scripts/generate_a2s.py`](../scripts/generate_a2s.py) | Retrouve des ambiances proches, fait rédiger des phrases par Llama, les vocalise avec CosyVoice et sélectionne une prise. | Les étapes `write`, `speak` et `judge` peuvent tourner séparément. Les textes, les WAV et les transcriptions permettent de retracer le choix. |
| [`scripts/generate_s2a.py`](../scripts/generate_s2a.py) | Produit des ambiances avec AudioLDM à partir d’une prédiction, d’un voisin, de la transcription ou de la cible connue. | Enregistre les WAV et l’indice retenu. L’option `--selector` fonctionne avec la régression et le flow et vérifie la séparation du test. |
| [`scripts/train_compat.py`](../scripts/train_compat.py) | Apprend à distinguer une paire parole et ambiance cohérente d’une paire mal assortie, puis calibre le score sur la validation. | Enregistre le modèle et ses métriques, dont les scores moyens des vraies paires et des paires décalées. |
| [`scripts/train_prior.py`](../scripts/train_prior.py) | Entraîne une régression ou un modèle de flow pour prédire un vecteur d’ambiance à partir de la parole. | Le mode `nearest` évalue le plus proche voisin sans entraîner de réseau. Les autres modes produisent aussi un fichier model.pt. |

<a id="part09"></a>

### 09 · Sélecteur et variantes

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/models/selector.py`](../src/cosynth/models/selector.py) | Calcule cinq mesures par candidat, ajuste leurs poids par régression Ridge puis classe les sons d’une même phrase. | Le centrage par phrase sert à apprendre les écarts entre candidats. Le classement à l’utilisation se fait sans le son de référence. |
| [`scripts/ablate_candidates.py`](../scripts/ablate_candidates.py) | Mesure le gain obtenu quand on augmente le nombre de candidats ou qu’on change la règle de sélection. | Compare le premier candidat, le hasard, le score f et un oracle qui connaît la référence. Réutilise les WAV en S2A et les transcriptions en A2S. |
| [`scripts/compare_prior_variants.py`](../scripts/compare_prior_variants.py) | Compare sur CPU les voisins, la régression, Ridge, le flow et plusieurs mélanges à partir des vecteurs de validation S2A. | Estime les écarts de similarité et de rappel à dix avec leurs intervalles de confiance sans générer de WAV. |
| [`scripts/pilot_hybrid_audio.py`](../scripts/pilot_hybrid_audio.py) | Génère sur la validation des ambiances issues de la régression, du flow et de leur mélange à parts égales, avec les mêmes graines aléatoires. | Les options `--score-only` et `--export-manifests` permettent de réévaluer les WAV ou de les préparer pour les juges. |
| [`scripts/pilot_ridge_audio.py`](../scripts/pilot_ridge_audio.py) | Génère le mélange à parts égales des prédictions du réseau MLP et de Ridge sur les mêmes scènes que le pilote hybride. | Reprend les paramètres du dossier matched50, mesure les WAV et exporte un manifeste pour le panel. |
| [`scripts/pilot_selection.py`](../scripts/pilot_selection.py) | Compare le choix par f_es, la similarité avec la prédiction du MLP et la moyenne de leurs rangs. | Réutilise quatre candidats par scène sur dix scènes de validation. Les écarts par rapport à f_es figurent dans selection.json. |
| [`scripts/render_selector_dev.py`](../scripts/render_selector_dev.py) | Génère quatre candidats pour chacun des modèles flow et MLP sur 64 entrées de validation distinctes du pilote. | Les 512 WAV et leurs paramètres servent à ajuster le sélecteur sans utiliser la partition de test. |
| [`scripts/selector_clap.py`](../scripts/selector_clap.py) | Prépare par lots les signaux à 16 kHz, les rééchantillonne et calcule les spectrogrammes attendus par CLAP. | La fonction `embed_batch` renvoie les vecteurs audio utilisés pour comparer les candidats du sélecteur. |
| [`scripts/selector_experiment.py`](../scripts/selector_experiment.py) | Ajuste le sélecteur sur la validation en regroupant les candidats par scène, puis compare ses décisions aux choix enregistrés de f_es. | Fige les choix sur le test avant de charger les références et CLAP de LAION. Les manifestes exportés renvoient aux WAV existants. |

<a id="part10"></a>

### 10 · Pilotage de l’évaluation

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/eval/__init__.py`](../src/cosynth/eval/__init__.py) | Expose les fonctions de calcul des notes, des classements et des intervalles de confiance. | Permet de les importer depuis cosynth.eval sans charger de modèle audio. |
| [`src/cosynth/eval/compare.py`](../src/cosynth/eval/compare.py) | Compare les notes du protocole SpeechAudioLM à celles du juge choisi, puis confronte les classements des systèmes. | Mesure les correspondances exactes et les corrélations de rang. Le classement tient compte des mesures à minimiser, comme le WER. |
| [`src/cosynth/eval/io/__init__.py`](../src/cosynth/eval/io/__init__.py) | Rassemble les types et fonctions de lecture des manifestes dans cosynth.eval.io. | Les scripts peuvent y importer EvalItem, les diagnostics de lecture et la fonction qui prépare les références. |
| [`src/cosynth/eval/io/manifest.py`](../src/cosynth/eval/io/manifest.py) | Convertit les manifestes SALM v1, SpeechAudioLM et Cosynth en exemples comparables. | Chaque exemple relie le contexte, la sortie et la référence à un identifiant. Les échecs de génération et les lignes invalides sont signalés séparément. |
| [`src/cosynth/eval/pipeline.py`](../src/cosynth/eval/pipeline.py) | Aligne les systèmes sur les identifiants communs et vérifie le contexte et la référence de chaque scène. | À partir des manifestes nommés, prépare les juges, recense les scènes écartées et estime le nombre d’appels. |

<a id="part11"></a>

### 11 · Mesures et statistiques

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/eval/metrics/__init__.py`](../src/cosynth/eval/metrics/__init__.py) | Identifie le sous-paquet des mesures objectives. | Les modules voisins couvrent le WER, les mesures SpeechAudioLM et la proximité des sons d’entraînement. |
| [`src/cosynth/eval/metrics/novelty.py`](../src/cosynth/eval/metrics/novelty.py) | Cherche, pour chaque son généré, le voisin le plus proche dans la banque d’entraînement à partir des vecteurs CLAP. | Renvoie l’indice du voisin et la distance cosinus. Une faible distance signale une ressemblance à vérifier. |
| [`src/cosynth/eval/metrics/speechaudiolm.py`](../src/cosynth/eval/metrics/speechaudiolm.py) | Construit les commandes du script d’évaluation de SpeechAudioLM et récupère les mesures produites. | Prépare la configuration des systèmes et lit les bilans ainsi que les notes G-Eval par exemple et par critère. |
| [`src/cosynth/eval/metrics/wer.py`](../src/cosynth/eval/metrics/wer.py) | Compare la phrase choisie pour la synthèse vocale à la transcription Whisper conservée dans le manifeste Cosynth. | Une transcription vide compte comme une série de suppressions. Les paires manquantes sont dénombrées à part. |
| [`src/cosynth/eval/retrieval.py`](../src/cosynth/eval/retrieval.py) | Classe les cibles par similarité cosinus et calcule le rappel parmi les premiers résultats. | Le rappel utilise le premier tirage. Les autres mesures comparent la moyenne et le meilleur tirage, la diversité et la proximité de la banque de référence. |
| [`src/cosynth/eval/scoring/__init__.py`](../src/cosynth/eval/scoring/__init__.py) | Délimite les fonctions qui transforment les réponses des juges en scores. | Les calculs de note attendue, d’accord, de score collectif et de préférence se trouvent dans les modules voisins. |
| [`src/cosynth/eval/scoring/agreement.py`](../src/cosynth/eval/scoring/agreement.py) | Calcule l’alpha de Krippendorff pour quantifier l’accord entre plusieurs évaluateurs. | Accepte une matrice évaluateurs par exemples, avec des notes manquantes. Chaque exemple doit avoir au moins deux notes pour contribuer. |
| [`src/cosynth/eval/scoring/expected_grade.py`](../src/cosynth/eval/scoring/expected_grade.py) | Calcule la note attendue à partir des probabilités ou des scores bruts du modèle. | En l’absence de probabilités, une autre fonction vérifie le nombre de notes échantillonnées avant de les moyenner. |
| [`src/cosynth/eval/scoring/panel.py`](../src/cosynth/eval/scoring/panel.py) | Centre et réduit les notes de chaque juge avant de les moyenner sur les mêmes exemples. | Un juge qui attribue une note constante produit des zéros. Retirer chaque juge à tour de rôle permet de vérifier la stabilité du classement. |
| [`src/cosynth/eval/scoring/win_rate.py`](../src/cosynth/eval/scoring/win_rate.py) | Convertit le verdict A ou B en points pour le système selon sa position, puis moyenne les deux ordres. | Une égalité vaut un demi-point. Un juge qui préfère toujours A donne aussi 50 % après inversion des extraits. |
| [`src/cosynth/eval/selector.py`](../src/cosynth/eval/selector.py) | Évalue deux sélecteurs sur la même matrice de scores LAION, avec un indice de candidat par phrase et par méthode. | Mesure les gains et les pertes, la fréquence du meilleur choix et les écarts par rapport à la sélection initiale. Le bootstrap rééchantillonne les phrases. |
| [`src/cosynth/eval/stats/__init__.py`](../src/cosynth/eval/stats/__init__.py) | Regroupe les outils statistiques utilisés dans les bilans d’évaluation. | Les intervalles, les corrélations et les tests appariés ont chacun leur module. |
| [`src/cosynth/eval/stats/bootstrap.py`](../src/cosynth/eval/stats/bootstrap.py) | Rééchantillonne avec remise les observations pour construire un intervalle de confiance par percentiles. | La statistique par défaut est la moyenne. Le résultat conserve l’estimation, les deux bornes et le nombre de tirages. |
| [`src/cosynth/eval/stats/correlation.py`](../src/cosynth/eval/stats/correlation.py) | Calcule les corrélations de rang de Spearman et de Kendall sur les paires de valeurs finies. | Renvoie le coefficient, la valeur p et le nombre de paires retenues. |
| [`src/cosynth/eval/stats/wilcoxon_holm.py`](../src/cosynth/eval/stats/wilcoxon_holm.py) | Applique le test de Wilcoxon à des séries appariées et corrige les comparaisons multiples par la méthode de Holm. | Chaque comparaison conserve sa valeur p brute, sa valeur corrigée et la décision au seuil choisi. |
| [`src/cosynth/eval/wer.py`](../src/cosynth/eval/wer.py) | Normalise les mots anglais, puis calcule la distance d’édition entre deux listes de mots. | Le taux d’erreur du corpus divise le total des insertions, suppressions et substitutions par le nombre de mots de référence. |
| [`scripts/audit_prior_filter.py`](../scripts/audit_prior_filter.py) | Mesure l’effet du filtrage TTAS sur les prédictions de la régression et du flow avant toute synthèse S2A. | Calcule une seule fois les vecteurs du test initial, puis compare les sous-ensembles retenus avec des intervalles par rééchantillonnage. |
| [`scripts/check_oracle.py`](../scripts/check_oracle.py) | Vérifie si AudioLDM reproduit mieux l’ambiance quand on lui donne son vrai vecteur CLAP que lorsqu’on permute les références. | Conserve les extraits et les scores de similarité et de rappel. Ce contrôle suppose que l’ambiance cible est connue. |
| [`scripts/compare_a2s.py`](../scripts/compare_a2s.py) | Transcrit les voix générées avec Whisper puis mesure si leur texte permet de retrouver l’ambiance de départ. | Le JSON conserve les transcriptions, la durée et les scores CLAP d’AudioLDM et de LAION pour chaque système. |
| [`scripts/compare_s2a.py`](../scripts/compare_s2a.py) | Compare chaque ambiance générée à toutes les références avec les encodeurs CLAP d’AudioLDM et de LAION. | Rapporte la similarité à la bonne référence et la fréquence à laquelle elle se classe première ou parmi les dix premières. |
| [`scripts/score_compat_pilot.py`](../scripts/score_compat_pilot.py) | Compare le score de compatibilité et les similarités CLAP du pilote avec le bon contexte puis avec tous les autres contextes de la même tâche. | Chaque entrée a le même poids dans le résumé. Ces scores mesurent la correspondance entre parole et ambiance indépendamment des notes humaines. |
| [`scripts/score_wavlm_eval.py`](../scripts/score_wavlm_eval.py) | Évalue avec WavLM l’effet du filtrage TTAS, les sorties publiques et les décisions du sélecteur sur des exemples déjà produits. | Sépare les résultats sur les références, les comparaisons publiques et la sélection afin de vérifier les conclusions obtenues avec Whisper. |

<a id="part12"></a>

### 12 · Juges

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/eval/judges/__init__.py`](../src/cosynth/eval/judges/__init__.py) | Déclare le sous-paquet des juges automatiques. | Fichier vide. Chaque juge se charge depuis son propre module. |
| [`src/cosynth/eval/judges/api_base.py`](../src/cosynth/eval/judges/api_base.py) | Gère les appels aux juges distants, les nouvelles tentatives et la mise en cache des réponses valides. | Une note individuelle est la moyenne d’un nombre fixé de réponses valides. Les comparaisons retiennent le premier verdict valide. |
| [`src/cosynth/eval/judges/gemini.py`](../src/cosynth/eval/judges/gemini.py) | Prépare la requête Gemini avec la consigne et les extraits WAV numérotés, puis lit le texte de la réponse. | Si ce juge est activé, les extraits sont transmis à Google. La clé peut provenir de GEMINI_API_KEY. |
| [`src/cosynth/eval/judges/llama_local.py`](../src/cosynth/eval/judges/llama_local.py) | Lance temporairement un serveur llama.cpp local et limite sa réponse à un chiffre de 1 à 5. | Exige les probabilités des cinq chiffres pour calculer la note attendue. Ce pilote ne prend en charge que les notes individuelles. |
| [`src/cosynth/eval/judges/openai_audio.py`](../src/cosynth/eval/judges/openai_audio.py) | Adapte les extraits et la consigne au format audio de l’API Chat Completions et extrait la réponse textuelle. | Si ce juge est activé, les WAV sont transmis à OpenAI. La clé peut provenir de OPENAI_API_KEY. |
| [`src/cosynth/eval/judges/parsing.py`](../src/cosynth/eval/judges/parsing.py) | Extrait la justification et lit le résultat après la dernière balise [RESULT]. | Accepte une note de 1 à 5 ou une abstention pour un extrait, et A, B ou TIE pour une paire. Un format invalide est signalé. |
| [`src/cosynth/eval/judges/prompts.py`](../src/cosynth/eval/judges/prompts.py) | Reprend les cinq critères de SpeechAudioLM selon le sens de génération et construit les consignes pour un ou deux extraits. | La grille détermine si le juge reçoit aussi le contexte. A et B désignent les positions des sorties jointes. |
| [`src/cosynth/eval/judges/protocol.py`](../src/cosynth/eval/judges/protocol.py) | Définit les requêtes, les réponses et les deux opérations communes aux juges, noter et comparer. | Une note non numérique ou un verdict sans ordre de présentation valide entraîne un échec au contrôle des résultats. |
| [`src/cosynth/eval/judges/qwen3_omni.py`](../src/cosynth/eval/judges/qwen3_omni.py) | Exécute Qwen3-Omni et repère le chiffre de la note dans la réponse générée. | Conserve la note écrite, la moyenne pondérée des cinq notes possibles et la masse de probabilité attribuée à ces chiffres. |
| [`src/cosynth/eval/judges/reliability.py`](../src/cosynth/eval/judges/reliability.py) | Teste la sensibilité des juges à un contexte déplacé ou à du bruit ajouté et mesure la stabilité de deux passages. | Les comparaisons apparient les notes par identifiant pour estimer la baisse moyenne ou la variabilité entre passages. |
| [`src/cosynth/eval/judges/runner.py`](../src/cosynth/eval/judges/runner.py) | Soumet les exemples aux juges et, si demandé, compare chaque sortie à sa référence dans les deux ordres. | Le journal JSONL permet de reprendre les requêtes manquantes ou en échec. Un changement de modèle ou de consigne impose un nouveau journal. |
| [`src/cosynth/eval/judges/stub.py`](../src/cosynth/eval/judges/stub.py) | Simule un juge dont la sévérité, le bruit, les abstentions et la préférence pour la première position sont réglables. | La graine et la requête déterminent la réponse. Permet de vérifier le calcul des scores sans modèle ni service externe. |
| [`src/cosynth/eval/judges/summary.py`](../src/cosynth/eval/judges/summary.py) | Regroupe les jugements par critère et système, calcule le classement pondéré et mesure l’accord des juges. | Le taux de choix de la première position exclut les égalités. La cohérence après inversion indique si le même extrait reste préféré. |
| [`scripts/check_local_judges.py`](../scripts/check_local_judges.py) | Examine la dispersion des notes, la réaction à un changement de contexte et la stabilité entre deux passages. | Lit les jugements et les contrôles des essais locaux. Le fichier diagnostics.json présente les résultats sans identifiant de scène. |
| [`scripts/eval_new.py`](../scripts/eval_new.py) | Organise les notes individuelles et les duels de plusieurs juges sur des générations déjà enregistrées. | Les commandes `run`, `summarize` et `compare` produisent les votes, leur synthèse et la comparaison avec l’article. Les API exigent `--allow-api`. |
| [`scripts/eval_paper.py`](../scripts/eval_paper.py) | Prépare et lance les commandes de l’évaluateur original de SpeechAudioLM sur les manifestes du projet. | La commande `plan` affiche les appels prévus. Après `run`, la commande `collect` rassemble les mesures et les critères G-Eval dans paper_results.json. |
| [`scripts/run_local_audio_panel.py`](../scripts/run_local_audio_panel.py) | Fait noter séparément les extraits par Qwen et Voxtral avec les critères de l’article sur un serveur local. | Pour contrôler la plausibilité, garde les sorties de référence et décale les contextes. Les contrôles sont enregistrés dans control.jsonl. |

<a id="part13"></a>

### 13 · Contrôles des duels

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`scripts/audit_duels.py`](../scripts/audit_duels.py) | Relit les votes des duels publics en tenant compte de la lettre associée à chaque fichier et de l’ordre d’écoute. | Le tableau paired.csv rapproche les deux présentations. Le bilan summary.json sépare les choix ordinaires des contrôles à lettres inversées. |
| [`scripts/diagnose_prompt_bias.py`](../scripts/diagnose_prompt_bias.py) | Vérifie que les essais sur les consignes utilisent bien les mêmes fichiers puis compte les changements de réponse. | Le bilan dans prompt_probe/summary.json permet d’examiner séparément la légende, l’ordre des fichiers et les consignes directes. |
| [`scripts/lancer_duels.ps1`](../scripts/lancer_duels.ps1) | Lance les duels locaux en arrière-plan sous Windows et reprend les comparaisons inachevées. | Les options `-Status` et `-Pause` servent à suivre et à suspendre le calcul. Vérifier les chemins des modèles et le périphérique Vulkan. |
| [`scripts/own_duel_plan.py`](../scripts/own_duel_plan.py) | Répartit les scènes entre trois comparaisons par tâche et alterne l’attribution des lettres aux sorties du projet. | Vérifie les fichiers et les choix archivés. Le contrôle initial réserve douze scènes inédites par direction. |
| [`scripts/own_duel_stats.py`](../scripts/own_duel_stats.py) | Distingue les juges qui répètent une lettre de ceux qui retrouvent le même fichier après permutation. | Regroupe les duels complets par juge et par tâche puis met les résultats en forme pour le bilan Markdown. |
| [`scripts/pilot_local_duels.py`](../scripts/pilot_local_duels.py) | Compare à l’aveugle chaque système à la référence sur les douze scènes du pilote dans les deux ordres d’écoute. | Des duels entre deux copies de la référence vérifient si les juges répondent à égalité lorsque les extraits sont identiques. |
| [`scripts/probe_duel_prompt.py`](../scripts/probe_duel_prompt.py) | Teste sur six scènes si les lettres, leur ordre dans la consigne ou la contrainte de réponse influencent Qwen et Voxtral. | Présente chaque paire dans les deux ordres et conserve les réponses brutes, y compris les essais avec chiffres ou réponse imposée. |
| [`scripts/probe_gemma_local.py`](../scripts/probe_gemma_local.py) | Rejoue les essais de consignes avec Gemma 4 E2B sur les mêmes extraits en local. | Les modes `--direct` et `--direct-repeat` désactivent le raisonnement explicite de Gemma et comparent les réponses libres et contraintes. |
| [`scripts/probe_panel_rubric.py`](../scripts/probe_panel_rubric.py) | Reprend les duels du pilote avec la grille complète du panel et laisse le juge expliquer sa décision. | Extrait le verdict après le marqueur `[RESULT]` pour le comparer aux réponses limitées à une lettre. |
| [`scripts/replicate_duel_prompt.py`](../scripts/replicate_duel_prompt.py) | Répète sur 24 nouvelles scènes l’essai qui inverse l’ordre des lettres dans la légende de la consigne. | Conserve l’ordre des WAV entre les deux formulations et équilibre l’attribution des lettres pour isoler l’effet du texte. |
| [`scripts/replicate_duels.py`](../scripts/replicate_duels.py) | Étend les duels aux 100 scènes publiques de chaque direction, avec 25 scènes par système face à la référence. | Présente chaque paire dans les deux ordres et inverse aussi la correspondance des lettres sur cinq scènes par système. |
| [`scripts/run_own_duels.py`](../scripts/run_own_duels.py) | Exécute les duels locaux entre sorties du projet, en commençant par les 24 scènes de contrôle avant la suite du test. | Vérifie les votes déjà terminés avant de reprendre. SUIVI.md indique la progression et RESULTATS.md contient le bilan par lots. |

<a id="part14"></a>

### 14 · Écoute humaine

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`src/cosynth/eval/listening.html`](../src/cosynth/eval/listening.html) | Présente le contexte et les extraits à l’aveugle, explique les critères et recueille les notes. | Chaque critère vaut de 1 à 5 et la note globale de 0 à 100. Le brouillon reste dans l’onglet jusqu’à la validation de la scène. |
| [`src/cosynth/eval/listening.py`](../src/cosynth/eval/listening.py) | Attribue un code à quatre chiffres et mélange les scènes et les extraits pour chaque personne. | La reprise conserve l’ordre initial. Le serveur valide les notes, retrouve le système derrière chaque lettre et enregistre les réponses en JSONL. |
| [`src/cosynth/eval/listening_admin.html`](../src/cosynth/eval/listening_admin.html) | Permet à l’équipe de rechercher les scènes, d’écouter les systèmes identifiés et de consulter les résultats. | Propose un téléchargement JSON. La vue Ridge distingue les écarts sur toutes les scènes de ceux sur les seules scènes modifiées. |
| [`src/cosynth/eval/listening_ridge.py`](../src/cosynth/eval/listening_ridge.py) | Ajoute à l’écoute les ambiances choisies par Ridge pour la régression et le modèle Flow. | Vérifie les choix parmi quatre candidats. Deux fichiers WAV identiques pour une même scène ne demandent qu’une seule écoute. |
| [`src/cosynth/eval/ridge_summary.py`](../src/cosynth/eval/ridge_summary.py) | Compare la sélection initiale et Ridge à partir des parcours terminés, en réutilisant la note des sons identiques. | Rapporte les écarts moyens sur toutes les scènes et sur celles qui changent. Les victoires sont comptées par scène modifiée. |
| [`scripts/build_listening_page.py`](../scripts/build_listening_page.py) | Crée une page HTML statique pour écouter la parole, l’ambiance de référence et les propositions S2A. | On peut masquer les noms des systèmes et afficher les candidats. Cette page ne recueille aucune note. |
| [`scripts/compare_humans.py`](../scripts/compare_humans.py) | Mesure l’accord des auditeurs avec chaque juge et avec le panel sur les mêmes scènes et systèmes. | Filtre les notes par étude et écrit les corrélations de Spearman et de Kendall dans human_agreement.json. |
| [`scripts/listening_snapshot.py`](../scripts/listening_snapshot.py) | Résume les grilles complètes de la première étude de 60 extraits et compare le bilan à celui des deux premiers parcours. | Écrit aggregate.json et BILAN.md sans publier de vote individuel. Ce script reste lié à l’étude initiale. |
| [`scripts/listening_test.py`](../scripts/listening_test.py) | Démarre le serveur du test à l’aveugle, sert les extraits et enregistre les notes avec reprise par code. | L’option `--ridge` ouvre l’étude avec les deux sélecteurs Ridge. Le suivi peut utiliser un port d’administration local distinct. |
| [`scripts/prepare_listening_panel.py`](../scripts/prepare_listening_panel.py) | Exporte pour les juges les extraits exacts de l’étude humaine, avec un manifeste par système et par tâche. | L’option `--ridge` utilise la seconde étude. Les fichiers transmis au panel contiennent les références aux WAV et excluent les réponses humaines. |

<a id="part15"></a>

### 15 · Tests des modèles

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`tests/__init__.py`](../tests/__init__.py) | Déclare le paquet Python des tests à la racine du dépôt. | Les scénarios d’écoute peuvent importer les fonctions communes de tests.test_listening. |
| [`tests/test_a2s.py`](../tests/test_a2s.py) | Suit la génération de parole à partir d’une ambiance, de la recherche de voisins au choix de la voix. | Rédiger la phrase puis la synthétiser en deux étapes doit produire le même résultat qu’une seule exécution. |
| [`tests/test_clap_conversion.py`](../tests/test_clap_conversion.py) | Vérifie la correspondance entre les paramètres du modèle CLAP source et ceux de la version convertie. | La projection d’attention groupée doit être séparée en requêtes, clés et valeurs. |
| [`tests/test_compat.py`](../tests/test_compat.py) | Teste la sélection de contre-exemples pour apprendre la compatibilité entre parole et ambiance. | Un exemple et ses quasi-doublons sont exclus des mauvais appariements utilisés à l’entraînement. |
| [`tests/test_config.py`](../tests/test_config.py) | Contrôle la fusion de la configuration de base avec les réglages propres à chaque étape. | Une valeur déjà définie dans le terminal garde la priorité sur le fichier .env. |
| [`tests/test_embeddings.py`](../tests/test_embeddings.py) | Vérifie le calcul des vecteurs de parole et d’ambiance ainsi que leur association par paire. | Le remplissage ajouté en fin de séquence doit être ignoré dans la moyenne. |
| [`tests/test_manifests.py`](../tests/test_manifests.py) | Teste l’écriture et la relecture des manifestes JSONL ainsi que les filtres par ensemble et par direction. | Les lignes conservées après filtrage doivent rester dans leur ordre d’origine. |
| [`tests/test_pairs.py`](../tests/test_pairs.py) | Teste la conservation des identifiants de paires, leur sélection et les jeux synthétiques reproductibles. | Une demande de sous-ensemble contenant un identifiant inconnu est rejetée. |
| [`tests/test_prior.py`](../tests/test_prior.py) | Teste la standardisation des vecteurs et les prédictions par voisins, régression et modèle de flot. | Sur une distribution à plusieurs modes, le test distingue les tirages du flot de la prédiction moyenne. |
| [`tests/test_retrieval.py`](../tests/test_retrieval.py) | Évalue la recherche de correspondances entre vecteurs sur des cas dont on connaît le résultat attendu. | Des vecteurs identiques donnent un rappel parfait alors que des vecteurs indépendants approchent le hasard. |
| [`tests/test_s2a.py`](../tests/test_s2a.py) | Suit la génération d’ambiance à partir de la parole, le choix du candidat et la sauvegarde des résultats. | Sans score de compatibilité, le premier candidat est retenu. Avec ce score, le meilleur est conservé. |
| [`tests/test_s2a_selector.py`](../tests/test_s2a_selector.py) | Vérifie la stabilité du sélecteur d’ambiance, ses paramètres enregistrés et ses données de validation. | Toutes les variantes d’une même phrase doivent rester ensemble lors de la séparation des données. |
| [`tests/test_selector_clap.py`](../tests/test_selector_clap.py) | Compare les caractéristiques CLAP calculées par lots à la méthode standard. | Un mode non pris en charge doit revenir à la méthode standard et un son vide doit être détecté. |

<a id="part16"></a>

### 16 · Tests de l’évaluation

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`tests/eval/__init__.py`](../tests/eval/__init__.py) | Regroupe les tests de la chaîne d’évaluation dans le sous-paquet tests.eval. | Les tests du panel peuvent réutiliser les utilitaires de tests.eval.conftest. |
| [`tests/eval/conftest.py`](../tests/eval/conftest.py) | Prépare de petits fichiers WAV et des manifestes temporaires pour les tests partagés. | Les comparaisons avec SpeechAudioLM utilisent une copie locale quand elle est disponible. |
| [`tests/eval/test_agreement.py`](../tests/eval/test_agreement.py) | Mesure l’accord entre annotateurs avec l’alpha de Krippendorff pour trois types de notes. | Une matrice de quatre juges et douze exemples contient des notes manquantes et des valeurs de référence connues. |
| [`tests/eval/test_api_judges.py`](../tests/eval/test_api_judges.py) | Simule les réponses de Gemini et d’OpenAI pour contrôler les requêtes, les reprises et le cache. | Remplacer le son sans changer son chemin doit invalider la réponse enregistrée. |
| [`tests/eval/test_compare.py`](../tests/eval/test_compare.py) | Contrôle la comparaison avec les scores publiés et le classement des systèmes sur leurs données communes. | Une distance FAD plus faible doit améliorer le rang du système. |
| [`tests/eval/test_expected_grade.py`](../tests/eval/test_expected_grade.py) | Calcule la note moyenne attendue à partir des probabilités des notes de 1 à 5 ou des réponses répétées. | Une masse égale sur 4 et 5 doit donner 4,5. |
| [`tests/eval/test_gemini3.py`](../tests/eval/test_gemini3.py) | Inspecte les paramètres de la requête destinée à Gemini 3. | Les anciens réglages d’échantillonnage doivent être absents. |
| [`tests/eval/test_llama_local.py`](../tests/eval/test_llama_local.py) | Contrôle les cinq probabilités de note et la présentation des extraits au juge local Llama. | Un contrôle peut remplacer le contexte tout en conservant le son évalué et sans afficher son chemin. |
| [`tests/eval/test_local_judge_diagnostics.py`](../tests/eval/test_local_judge_diagnostics.py) | Teste les diagnostics du juge local sur des scènes appariées et des répétitions à l’identique. | Une série de notes constantes ne permet pas de conclure à une préférence. |
| [`tests/eval/test_manifest.py`](../tests/eval/test_manifest.py) | Valide le rôle des fichiers audio dans les deux sens de génération et le traitement des entrées incomplètes. | Inverser parole et ambiance change le fichier présenté au juge comme contexte. |
| [`tests/eval/test_metrics_adapter.py`](../tests/eval/test_metrics_adapter.py) | Vérifie les commandes de mesure de SpeechAudioLM, la lecture des résultats et la recherche de copies. | Une copie dont le vecteur est multiplié par 2,5 retrouve le même voisin après normalisation. |
| [`tests/eval/test_panel.py`](../tests/eval/test_panel.py) | Teste la mise à l’échelle des notes, leur moyenne et le classement obtenu en retirant chaque juge. | Deux juges aux classements opposés annulent leurs écarts une fois leurs notes centrées et réduites. |
| [`tests/eval/test_panel_integration.py`](../tests/eval/test_panel_integration.py) | Parcourt la chaîne qui relie les manifestes de génération, les juges simulés et l’export pour écoute. | Une reprise recalcule une note invalide du cache sans dédoubler les résultats. |
| [`tests/eval/test_panel_runner.py`](../tests/eval/test_panel_runner.py) | Simule des juges de sévérités différentes et mesure l’effet de l’ordre des extraits sur les duels. | Avec deux sorties de même qualité, un biais en faveur du premier extrait doit donner environ 50 % de victoires après inversion. |
| [`tests/eval/test_parsing.py`](../tests/eval/test_parsing.py) | Compare la lecture des notes, des gagnants et des réponses invalides aux règles de SpeechAudioLM. | Deux marqueurs de résultat sur une ligne rendent le verdict ambigu. |
| [`tests/eval/test_pipeline.py`](../tests/eval/test_pipeline.py) | Contrôle les arguments de la commande d’évaluation, les scènes communes aux systèmes et le nombre de requêtes prévu. | La simulation permet de compter les appels avant de solliciter les juges. |
| [`tests/eval/test_prompts.py`](../tests/eval/test_prompts.py) | Compare les consignes et les critères aux modèles de texte de SpeechAudioLM quand ils sont disponibles. | L’ordre des extraits doit suivre la consigne sans révéler quel système les a produits. |
| [`tests/eval/test_qwen3_omni_logic.py`](../tests/eval/test_qwen3_omni_logic.py) | Vérifie la lecture de la note de Qwen et la normalisation de ses probabilités avec un décodeur simplifié. | Les chiffres dans la justification du juge ne doivent pas être pris pour sa note finale. |
| [`tests/eval/test_reliability.py`](../tests/eval/test_reliability.py) | Teste la réaction des juges à un son bruité, à un mauvais contexte et à des évaluations répétées. | La permutation des contextes doit déplacer chaque scène afin qu’aucune ne garde son contexte initial. |
| [`tests/eval/test_selector.py`](../tests/eval/test_selector.py) | Compare les scores et les choix des sélecteurs sur les mêmes exemples avec NumPy et PyTorch. | Le calcul des écarts par rééchantillonnage conserve les paires et les tableaux d’origine. |
| [`tests/eval/test_stats.py`](../tests/eval/test_stats.py) | Vérifie les intervalles de confiance, la correction de Holm et les tests de rang par comparaison avec SciPy. | Deux séries identiques donnent une valeur p de 1 pour le test apparié. |
| [`tests/eval/test_summary_integration.py`](../tests/eval/test_summary_integration.py) | Contrôle la synthèse des mesures automatiques et des notes humaines par étude, scène et sens de génération. | Les notes de deux études portant le même identifiant de scène doivent rester séparées. |
| [`tests/eval/test_win_rate.py`](../tests/eval/test_win_rate.py) | Combine les verdicts des deux ordres de présentation pour calculer le taux de victoire. | Un juge qui choisit toujours la première position donne un demi-point à chaque sortie. |
| [`tests/test_listening.py`](../tests/test_listening.py) | Teste l’interface d’écoute par requêtes HTTP, des codes anonymes à la reprise d’une session. | Un participant peut reprendre une grille incomplète sans accéder aux informations d’administration. |
| [`tests/test_listening_ridge.py`](../tests/test_listening_ridge.py) | Contrôle le partage des extraits entre les systèmes de l’étude Ridge et leur rattachement aux notes. | Deux sélecteurs qui retiennent le même WAV partagent une seule écoute et une seule observation de corrélation. |
| [`tests/test_ridge_summary.py`](../tests/test_ridge_summary.py) | Teste la synthèse des notes humaines complètes de l’étude Ridge et les écarts par scène. | Un même choix des deux systèmes donne un écart nul et aucune victoire en duel. |
| [`tests/test_wavlm_eval.py`](../tests/test_wavlm_eval.py) | Contrôle l’alignement par identifiant des extraits de parole et le calcul des performances après filtrage. | Regrouper les sons par durée pour le calcul doit préserver l’ordre final du manifeste. |
| [`tests/test_wer.py`](../tests/test_wer.py) | Teste la normalisation des transcriptions et le calcul du taux d’erreur sur les mots. | La casse et la ponctuation sont neutralisées avant de compter les ajouts, les suppressions et les substitutions. |

<a id="part17"></a>

### 17 · Tests des expériences

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`tests/test_check_oracle.py`](../tests/test_check_oracle.py) | Vérifie les erreurs de saisie du contrôle qui utilise la vraie ambiance comme cible. | Couvre les nombres de clips et de lots invalides, une validation trop courte et un dossier de références vide. |
| [`tests/test_compat_pilot.py`](../tests/test_compat_pilot.py) | Valide la comparaison d’une sortie avec son contexte réel et plusieurs contextes de contrôle. | Seule l’entrée est remplacée et une égalité compte pour un demi-point. |
| [`tests/test_own_duel_plan.py`](../tests/test_own_duel_plan.py) | Vérifie la répartition des duels entre les sorties du projet et la séparation du pilote. | Deux WAV aux en-têtes différents sont écartés du duel si leurs signaux décodés sont identiques. |
| [`tests/test_own_duel_stats.py`](../tests/test_own_duel_stats.py) | Contrôle les statistiques des duels par juge, direction et paire de systèmes comparés. | Un duel incomplet ne doit pas entrer dans une comparaison qui exige les deux ordres. |
| [`tests/test_pilot_hybrid_audio.py`](../tests/test_pilot_hybrid_audio.py) | Contrôle le classement hybride des ambiances à partir des mêmes tirages du modèle de flot. | Les scores des sélecteurs déterminent le choix sans consulter la cible de référence. |
| [`tests/test_pilot_local_duels.py`](../tests/test_pilot_local_duels.py) | Simule les duels locaux et les contrôles sur extraits identiques pour distinguer préférence et biais de position. | À la reprise, une réponse invalide peut être réévaluée sans relancer les duels déjà valides. |
| [`tests/test_pilot_ridge_audio.py`](../tests/test_pilot_ridge_audio.py) | Vérifie l’apprentissage de la régression Ridge et l’export des ambiances retenues pour le pilote. | La régression apprend sur les seules données d’entraînement et l’export conserve le contexte de départ. |
| [`tests/test_plan_audiocaps.py`](../tests/test_plan_audiocaps.py) | Contrôle l’échantillonnage reproductible de vidéos AudioCaps et le regroupement de leurs légendes. | Exclure une vidéo retire toutes ses légendes et empêche sa réapparition sous une autre description. |
| [`tests/test_prior_variants.py`](../tests/test_prior_variants.py) | Compare les voisins pondérés et la régression Ridge à des calculs directs sur des cibles communes. | Un identifiant présent à la fois en entraînement et en évaluation doit provoquer une erreur. |
| [`tests/test_prompt_checks.py`](../tests/test_prompt_checks.py) | Vérifie les variantes de consignes à audio constant et la façon de compter les changements de verdict. | Le passage d’un gagnant à une égalité est distingué d’une victoire du concurrent. |
| [`tests/test_render_selector_dev.py`](../tests/test_render_selector_dev.py) | Teste la préparation reproductible des sons de développement pour comparer les sélecteurs. | Les scènes du pilote sont exclues et les méthodes comparées partagent les mêmes graines aléatoires. |
| [`tests/test_replicate_duels.py`](../tests/test_replicate_duels.py) | Contrôle la répétition des duels publics avec les lettres inversées et les mêmes extraits. | Le résumé doit retrouver le fichier gagnant malgré le changement de lettre et garder les égalités. |
| [`tests/test_run_own_duels.py`](../tests/test_run_own_duels.py) | Contrôle l’enregistrement et la reprise des duels du projet entre pilote et exécution complète. | Après une interruption, un verdict déjà enregistré ne doit pas être redemandé. |

<a id="part18"></a>

### 18 · Documentation

| Fichier | Rôle | Point à retenir |
|---|---|---|
| [`docs/CONTROLES_EVALUATION.md`](../docs/CONTROLES_EVALUATION.md) | Présente les contrôles sur l’encodeur de parole et la sélection des données TTAS. | Indique ce qui reste commun entre les systèmes et l’évaluateur WavLM, dont l’encodeur CLAP des ambiances. |
| [`docs/DIAGNOSTIC_CONSIGNES.md`](../docs/DIAGNOSTIC_CONSIGNES.md) | Montre comment la formulation de la consigne change les réponses des juges pour des sons identiques. | Explique pourquoi les duels sensibles à la lettre sont écartés du classement des générateurs. |
| [`docs/DUELS_INTERNES.md`](../docs/DUELS_INTERNES.md) | Étend la vérification aux deux options produites en interne sur les 4 075 entrées de test. | Donne les commandes de suivi et de reprise et précise comment compter les deux ordres d’une paire. |
| [`docs/ECOUTE_ET_PANEL.md`](../docs/ECOUTE_ET_PANEL.md) | Explique comment lancer les deux études, donner les consignes et comparer les notes aux juges. | Décrit le masquage des systèmes et le traitement des sons identiques entre les deux sélecteurs. |
| [`docs/EVAL_PHASE2.md`](../docs/EVAL_PHASE2.md) | Décrit la comparaison entre le protocole SpeechAudioLM et la nouvelle évaluation sur des sorties identiques. | Recense les modules, les paramètres du protocole et les commandes de vérification. |
| [`docs/EVAL_SCOPE.md`](../docs/EVAL_SCOPE.md) | Délimite le travail consacré à l’évaluation et distingue les outils repris des contributions du projet. | Donne les étapes prévues pour cette partie du travail. |
| [`docs/GUIDE_DU_CODE.md`](../docs/GUIDE_DU_CODE.md) | Relie chaque fichier du dépôt à sa fonction dans l’expérience. | Le parcours de lecture explique les deux directions et indique où retrouver la décision du sélecteur et les évaluations. |
| [`docs/PILOTE_LOCAL.md`](../docs/PILOTE_LOCAL.md) | Décrit les modèles locaux, leur exécution sur la carte graphique et le premier essai du panel. | Précise comment les deux juges ont produit les notes par critère sur les extraits de la première étude. |
| [`docs/PLAN_CORPUS.md`](../docs/PLAN_CORPUS.md) | Prépare un nouveau corpus à partir des descriptions AudioCaps et recherche les doublons avec TTAS. | La présélection d’identifiants est une étape préparatoire. Les enregistrements restent à acquérir et à valider. |
| [`docs/Project_proposal_MLSP.pdf`](../docs/Project_proposal_MLSP.pdf) | Présente la proposition initiale du projet de cours. | Point de départ pour comparer les objectifs de départ aux expériences effectivement documentées. |
| [`docs/SELECTEUR.md`](../docs/SELECTEUR.md) | Compare le choix initial et celui de Ridge sur les mêmes candidats d’ambiance. | Les résultats distinguent régression et flow. Les intervalles de confiance permettent de juger la précision du gain. |
| [`docs/VERIFICATION_DUELS.md`](../docs/VERIFICATION_DUELS.md) | Documente les comparaisons sur les scènes publiques et le contrôle qui inverse l’ordre des réponses. | Permet de distinguer le choix d’un son du choix répété d’une lettre. |

<a id="part19"></a>

### 19 · Manuscrit de travail

Ces huit fichiers se trouvent dans le dépôt de travail. L’archive du code les laisse de côté pour éviter de confondre le brouillon avec le rapport final.

| Fichier | Rôle | Point à retenir |
|---|---|---|
| `output/pdf/figures.py` | Dessine le schéma des deux systèmes et le graphique des gains avec ReportLab. | Les chiffres du graphique sont inscrits dans le script. Les polices utilisées viennent de Windows. |
| `output/pdf/gains.pdf` | Trace le gain moyen de la sélection par rapport à la première phrase candidate. | Les barres indiquent l’incertitude associée aux valeurs définies dans figures.py. |
| `output/pdf/ngoenkoh.pdf` | Permet de lire la version compilée du manuscrit au format ICASSP. | Les chiffres de cette version de travail doivent être revérifiés après la clôture des évaluations. |
| `output/pdf/ngoenkoh.tex` | Contient le texte scientifique, les tableaux, les renvois aux figures et la bibliographie. | C’est la source à modifier avant de recompiler le rapport. |
| `output/pdf/README.md` | Explique la compilation du manuscrit, les fichiers nécessaires et les sections à actualiser. | Consulter les points de contrôle sur les résultats humains, les duels et la pagination avant le dépôt du rapport. |
| `output/pdf/sources-icassp.zip` | Regroupe les éléments de compilation du manuscrit pour un transfert vers un éditeur LaTeX. | Il faut refaire cette archive après une modification des sources ou des figures. |
| `output/pdf/spconf.sty` | Fournit les règles de mise en page LaTeX du modèle ICASSP. | Conserver cette feuille de style avec la source et les figures pour compiler le manuscrit. |
| `output/pdf/systems.pdf` | Illustre les étapes allant d’une ambiance à une réplique ou d’une phrase à une ambiance. | La source LaTeX incorpore cette figure vectorielle dans la présentation de la méthode. |
