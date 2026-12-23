# Pilote local de génération et de jugement audio

Le pilote ci-dessous décrit le premier passage avec deux juges. Le [complément avec Gemma 4 E2B](../results/juges/README.md) conserve ces notes et ajoute un troisième juge sur les mêmes extraits.

**La collecte humaine reste indépendante.** Les juges reçoivent les fichiers WAV dans l’ordre prévu par le critère. Ils ignorent le nom du système, la lettre affichée, les codes et les notes des participants. Le serveur d’écoute utilise ses propres fichiers. Les documents de synthèse par système restent dans les répertoires de calcul pour préserver l’écoute à l’aveugle.

## Vérification des juges sur les extraits de l’étude

Le lot comprend six entrées par direction, cinq sorties par entrée, référence comprise, et cinq critères. Les 60 sorties représentent 12 scènes. Les 600 notes produites par deux modèles ont été enregistrées sans erreur. Les juges de ce pilote sont [Qwen2.5-Omni 3B](https://huggingface.co/ggml-org/Qwen2.5-Omni-3B-GGUF/tree/main) et [Voxtral Mini 3B](https://huggingface.co/ggml-org/Voxtral-Mini-3B-2507-GGUF/tree/main) en Q4_K_M avec projecteurs audio Q8_0. [llama.cpp b13465](https://github.com/ggml-org/llama.cpp/releases/tag/b13465) les exécute successivement sur la RTX 4070 portable de 8 Go.

Chaque juge évalue la plausibilité de chaque référence deux fois. On garde la sortie et on décale le contexte d’une place dans la liste triée des six scènes, avec retour au début. Un autre contexte peut aussi être crédible. Ces contrôles indiquent donc une sensibilité au contexte, avec une grande incertitude.

| Juge | Ambiance → parole, contexte attendu préféré | Parole → ambiance, contexte attendu préféré | Écart moyen sur l’échelle de 1 à 5 |
|---|---:|---:|---:|
| Qwen2.5-Omni | 5/6 | 4/6 | +0,137 |
| Voxtral Mini | 3/6 | 4/6 | +0,018 |

Pour les 30 sorties parole → ambiance, les corrélations de rang de Spearman entre les deux juges vont de −0,254 pour la plausibilité à +0,275 pour le détail. L’accord acoustique donne +0,079. Dans l’autre direction, la plausibilité atteint +0,257. Les cinq sorties d’une même scène partagent une entrée. Les 30 observations par direction ne sont donc pas indépendantes. **Éviter de choisir un système sur la seule moyenne de ce panel.**

Le diagnostic agrégé (`outputs/local_pilot/audio_panel/diagnostics.json`) ne révèle aucun classement par système. Les résultats du panel sont prêts à être comparés aux notes humaines après la collecte, avec le même identifiant d’étude.

### Méthode et limites

- Le protocole local `local_audio_grade_v1` conserve l’instruction, la délimitation du critère, les cinq niveaux et l’ordre des pièces audio de SpeechAudioLM. Il abrège le texte, impose une note sans justification ni abstention, et évalue chaque sortie individuellement. Ce pilote ne reproduit ni le G-Eval de Qwen3-Omni 30B, ni le panel avec services distants ou les duels A/B.
- La note retenue est la somme des cinq notes pondérées par leurs probabilités, renormalisées sur les chiffres 1 à 5. Une distribution incomplète déclenche une erreur. Le chiffre unique tiré avec la graine 42 est conservé pour le diagnostic. Seule l’espérance sert à l’analyse. La prise en charge audio de cette version de llama.cpp est expérimentale.
- La synthèse normalise les notes par juge et critère avant d’en faire la moyenne. Cette opération peut amplifier de très petits écarts, surtout chez Voxtral. Les comparaisons futures avec les humains doivent inclure chaque juge séparément.
- Le juge de compatibilité `f_eval_whisper` a été entraîné sur les 8 912 paires réservées à cette fin. Il partage les encodeurs Whisper et CLAP AudioLDM du sélecteur. Sa meilleure époque est la deuxième, avec un rappel à 10 sur 100 de 66,62 % sur la validation. Il ne constitue donc qu’une vérification partiellement indépendante.
- Sur les 60 sorties, le score de compatibilité moyen vaut 0,752 avec le contexte attendu et 0,243 avec les autres. Le score attendu dépasse la moyenne des cinq autres dans 54 cas. Pour le cosinus CLAP LAION entre transcription Whisper et ambiance, les chiffres sont 0,246, 0,077 et 46 cas. Ces mesures utilisent les cinq autres contextes pour chaque sortie, tandis que les deux juges audio utilisent un seul contexte permuté pour chaque référence. Les taux de réussite de ces deux contrôles ne sont pas directement comparables.

## Variantes parole → ambiance sur la validation

Les neuf variantes (`outputs/local_pilot/prior_val/COMPARAISON.md`) ont été évaluées sur 1 887 entrées de validation, avec 15 033 entrées d’apprentissage distinctes. Le rappel à 10 mesure la fréquence à laquelle le premier vecteur prédit retrouve la véritable ambiance dans les dix premières sur 1 887. Le mélange à poids égaux du réseau MLP et d’une régression linéaire régularisée Ridge passe de 11,02 % pour le MLP à 12,40 %. L’intervalle bootstrap apparié à 95 % du gain va de +0,58 à +2,23 points à banque de cibles fixe. Le cosinus moyen change à peine, de 0,542 à 0,543. Ce choix parmi plusieurs essais reste exploratoire.

### Après synthèse

Dix phrases tirées au hasard dans la validation, graine 42, ont chacune quatre propositions par méthode. Les 160 fichiers durent dix secondes et utilisent AudioLDM à 50 pas avec les mêmes graines entre méthodes. Le sélecteur `f_es` choisit un son sans voir la référence. On calcule ensuite le cosinus entre le son et l’ambiance de référence dans CLAP LAION. Plusieurs ambiances peuvent être valables pour une phrase.

| Méthode | Cosinus après sélection | Meilleur des quatre avec la référence | Diversité | Sélecteur ayant trouvé le meilleur |
|---|---:|---:|---:|---:|
| Régression MLP | 0,511 | 0,564 | 0,109 | 2/10 |
| Flow | 0,432 | 0,545 | 0,506 | 4/10 |
| Moitié MLP, moitié flow | 0,482 | 0,593 | 0,277 | 1/10 |
| Moitié MLP, moitié Ridge | 0,467 | 0,548 | 0,147 | 2/10 |

La diversité est la distance cosinus moyenne entre les quatre sons d’une même phrase. La colonne du meilleur des quatre utilise la référence pour choisir, ce qui donne une borne optimiste inaccessible en production. La différence après sélection entre MLP–flow et MLP est de −0,030, avec un intervalle bootstrap apparié à 95 % de −0,087 à +0,028. Les trois intervalles de différence par rapport au MLP incluent zéro. Les mesures et intervalles (`outputs/local_pilot/validation_audio.json`) portent sur les dix phrases, avec 10 000 rééchantillonnages et la graine 42.

L’essai de deux autres sélecteurs (`outputs/local_pilot/hybrid_audio/matched50/selection.json`) conserve les mêmes fichiers pour les trois premières méthodes. En sélectionnant le son le plus proche de la prédiction MLP dans l’espace AudioLDM, le mélange MLP–flow atteint 0,490 contre 0,482 pour `f_es`. Trois cas s’améliorent, deux se dégradent et cinq sont identiques. La moyenne des rangs des deux sélecteurs donne 0,465. Ces résultats justifient de conserver le MLP et `f_es` comme point de comparaison et de travailler sur la sélection des candidats diversifiés.

### Notes des deux juges sur les dix phrases de validation

Pour chaque phrase, les deux modèles ont noté les quatre sorties retenues et l’ambiance de référence sur cinq critères. Le rapport de validation (`outputs/local_pilot/prior_panel/s2a/summary.json`) comprend 500 notes. Les 20 contrôles restent séparés. Ces dix phrases sont distinctes des douze scènes d’écoute.

| Méthode | Qwen, moyenne sur 5 | Voxtral, moyenne sur 5 | Panel standardisé |
|---|---:|---:|---:|
| Régression MLP | 2,916 | 3,558 | +0,104 |
| Flow | 2,888 | 3,542 | −0,177 |
| Moitié MLP, moitié flow | 2,936 | 3,549 | +0,048 |
| Moitié MLP, moitié Ridge | 2,893 | 3,562 | +0,081 |
| Référence | 2,912 | 3,544 | −0,056 |

Qwen place le mélange MLP–flow en tête, Voxtral place MLP–Ridge en tête. Sur ces dix références, Qwen préfère le contexte d’origine six fois et Voxtral trois fois. Aucun des 60 écarts testés par Wilcoxon apparié ne passe la correction de Holm à 5 %. Le classement change quand on retire un juge, pour chacun des cinq critères. Aucune de ces différences ne permet de déclarer une méthode gagnante.

**Prochaine expérience proposée.** Conserver quatre générations par phrase et comparer quatre tirages MLP à deux tirages MLP et deux tirages MLP–flow, en gardant le même sélecteur. Une comparaison à budget fixe sur davantage de phrases permettra de vérifier si la diversité apporte un gain après sélection. Réserver les notes humaines de l’étude en cours à la validation des juges.

## Relancer sur ce PC

Les poids et les projecteurs vérifiés par SHA-256 occupent environ 6,83 Go dans `D:\mlsp\cache\models\local_judges`. Pour les commandes suivantes, se placer à la racine du dépôt avec le SSD branché. Le serveur temporaire de chaque modèle utilise une clé aléatoire et une adresse de boucle locale. Il s’arrête à la fin du calcul. L’étude d’écoute peut rester ouverte.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:SPEECHAUDIOLM_ROOT = 'D:\mlsp\cache\src\SpeechAudioLM'
$modeles = 'D:\mlsp\cache\models\local_judges'
$serveur = Join-Path $modeles 'llama-b13465\llama-server.exe'
& $serveur --list-devices
$local = @('--models', $modeles, '--server', $serveur, '--device', 'Vulkan1')
& $py -B scripts/run_local_audio_panel.py @local
& $py -B scripts/check_local_judges.py --out outputs/local_pilot/audio_panel
```

Sur ce PC, `Vulkan1` correspondait à la NVIDIA. Vérifier ce numéro si la configuration change. Les notes déjà enregistrées sont réutilisées. Un nouveau dossier avec `--out` permet de refaire le calcul. L’option `--only qwen25` ou `--only voxtral` exécute une moitié du panel prévu. Le diagnostic complet exige les deux. En cas d’échec, consulter les journaux locaux, puis relancer avec la même configuration.

### Produire les rapports détaillés

À consulter une fois l’écoute terminée, car ils identifient les systèmes.

```powershell
foreach ($d in 'a2s','s2a') {
    & $py -B scripts/eval_new.py summarize --out "outputs/local_pilot/audio_panel/$d" --n-bootstrap 2000
}
& $py -B scripts/run_local_audio_panel.py @local --directions s2a --manifests outputs/local_pilot/prior_manifests --out outputs/local_pilot/prior_panel
& $py -B scripts/check_local_judges.py --direction s2a --out outputs/local_pilot/prior_panel
& $py -B scripts/eval_new.py summarize --out outputs/local_pilot/prior_panel/s2a --n-bootstrap 2000
```

La comparaison humaine se fait uniquement sur les deux sous-dossiers de `audio_panel`, selon le [guide d’écoute](ECOUTE_ET_PANEL.md#analyser-après-la-collecte). Le lot `prior_panel` regroupe des phrases distinctes de validation. Les rapports de ce lot ne doivent pas être joints aux notes des volontaires.

### Retrouver les calculs

Les manifestes, enregistrements, scores et modèles locaux restent hors de Git. Les commandes ci-dessous décrivent la production dans un espace de résultats neuf. Les scripts de synthèse protègent les fichiers existants.

- [Comparaison des vecteurs](../scripts/compare_prior_variants.py) avec `--threads 4`.
- [Synthèse MLP, flow et mélange](../scripts/pilot_hybrid_audio.py) avec `--steps 50 --out outputs/local_pilot/hybrid_audio/matched50`. Reprendre ce chemin avec `--export-manifests outputs/local_pilot/hybrid_manifests` pour exporter la sélection, puis [comparer les sélecteurs](../scripts/pilot_selection.py).
- [Synthèse MLP et Ridge](../scripts/pilot_ridge_audio.py) avec les mêmes entrées, puis copie des trois manifestes de `hybrid_manifests/s2a` et de celui de `ridge_manifests/s2a` sous `prior_manifests/s2a`. L’option `--reuse-from outputs/local_pilot/hybrid_panel` réutilise les notes des trois premières variantes et de la référence si les fichiers et le protocole correspondent.
- [Compatibilité](../scripts/score_compat_pilot.py) avec le modèle `outputs/local_pilot/compat/f_eval_whisper/model.pt` et les manifestes de l’écoute. L’entraînement a utilisé `all_train_f_eval.pt`, `all_val.pt`, la graine 42, 50 époques et une validation à chaque époque.
