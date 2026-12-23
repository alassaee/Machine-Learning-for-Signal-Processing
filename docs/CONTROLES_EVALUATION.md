# Contrôles de l’évaluation · 20 décembre 2026

## Que change l’encodeur de parole ?

Le modèle `f_eval_wavlm` remplace Whisper et le texte transcrit par WavLM-large, avec moyenne et écart-type sur les trames de parole valides. Les 8 912 paires d’entraînement de cet évaluateur sont disjointes des 8 911 du sélecteur. L’encodeur d’ambiance CLAP d’AudioLDM reste commun. Le contrôle est donc partiellement indépendant. La troisième époque sur 50 maximise le rappel de validation parmi 100 candidats sur 2 229 paires (53,16 %).

Pour les 2 220 paires de test retenues dans au moins une direction, chaque requête est comparée à sa cible et à 99 autres possibilités. Les deux évaluateurs ont les mêmes candidats, avec la graine 0. Le hasard donne 10 % de rappel parmi les dix premiers.

| Évaluateur | Retrouver l’ambiance à partir de la parole | Retrouver la parole à partir de l’ambiance |
|---|---:|---:|
| WavLM | 54,01 % | 53,11 % |
| Whisper avec transcription | 65,27 % | 65,32 % |

Ces rappels mesurent la recherche de la paire TTAS d’origine. Ils ne permettent pas d’attribuer une préférence aux auditeurs. Les moyennes de compatibilité ci-dessous utilisent le score calibré de WavLM entre 0 et 1. Chaque note mesure l’association entre parole et ambiance, sans comparer le contenu à une phrase unique.

## Quel effet a le filtrage des références ?

Les 2 277 paires d’origine sont disponibles avant application des deux filtres d’éligibilité. Leur compatibilité moyenne vaut 0,6719. Chaque paire a été évaluée une seule fois puis regroupée selon le registre. Le bootstrap de 10 000 tirages rééchantillonne les identifiants et recalcule les deux moyennes sur le même tirage pour respecter le recouvrement.

| Filtre | Retenues | Écartées | Moyenne retenues | Moyenne écartées | Retenues moins test brut, IC à 95 % |
|---|---:|---:|---:|---:|---:|
| Ambiance → parole | 2 197 | 80 | 0,6745 | 0,5995 | +0,0026 [+0,0006 à +0,0047] |
| Parole → ambiance | 1 878 | 399 | 0,6888 | 0,5925 | +0,0169 [+0,0118 à +0,0219] |

Dans le second sens, 367 exclusions ont une note finale et 32 sont sans note. Parmi ces 32 cas, 23 ambiances durent moins de 100 ms. En restreignant la comparaison aux 2 245 paires notées, l’écart reste positif à +0,0140 [+0,0093 à +0,0189]. Le filtrage sélectionne donc des paires que ce modèle juge plus compatibles en moyenne. Les références TTAS gardent leur origine synthétique. Ce contrôle ne remplace pas un nouveau jeu indépendant de Qwen et ne démontre pas à lui seul un biais en faveur d’un générateur.

### Effet sur les deux générateurs avant la synthèse

On applique les modèles déjà entraînés aux 2 277 phrases, puis on restreint les mêmes prédictions aux 1 878 phrases gardées. La mesure est le cosinus entre le vecteur prédit et le vecteur de l’ambiance cible dans CLAP AudioLDM. Pour le flow, on prend la moyenne des quatre tirages par phrase (50 pas, guidage 1, graine 42). La régression est déterministe.

| Modèle | Test brut | Retenues | Écartées | Retenues moins test brut, IC à 95 % |
|---|---:|---:|---:|---:|
| Régression | 0,5213 | 0,5467 | 0,4018 | +0,0254 [+0,0214 à +0,0296] |
| Flow | 0,3648 | 0,3850 | 0,2695 | +0,0202 [+0,0169 à +0,0238] |

La régression garde l’avantage pour cet objectif. En retirant les 32 cas sans note, le décalage est encore de +0,0196 pour la régression et +0,0161 pour le flow. Le calcul concerne uniquement les vecteurs avant AudioLDM. Les 399 cas écartés n’ont pas fait l’objet d’une nouvelle synthèse.

Les vecteurs de parole Whisper des 2 220 paires déjà disponibles sont repris à l’identique. Les 57 autres ont été encodées localement avec le code du projet. Transformers a signalé l’absence de masque d’attention explicite lors de cette transcription par lots, ce qui peut affecter le texte de ces 57 entrées. En les excluant du calcul, les décalages restent positifs (+0,0211 et +0,0170). Le score WavLM des références se calcule directement sur le signal et demeure indépendant de ces transcriptions.

## Compatibilité sur les 100 exemples publics par direction

Le protocole couvre les quatre systèmes et la référence par direction, soit 1 000 couples de fichiers sur 100 identifiants. Les moyennes sont calculées avec le contexte attendu. Les comparaisons sont appariées par identifiant. Les tests de Wilcoxon bilatéraux sont corrigés ensemble selon Holm pour les sept contrastes ci-dessous. Les intervalles bootstrap à 95 % sont ponctuels. Cette analyse reste exploratoire.

| Comparaison | Différence moyenne | IC à 95 % | p corrigé |
|---|---:|---:|---:|
| Parole, notre sélection à 8 − cascade | +0,0379 | [−0,0106 à +0,0858] | 0,2275 |
| Parole, notre sélection à 8 − direct plat | +0,1998 | [+0,1460 à +0,2530] | < 0,0001 |
| Parole, notre sélection à 8 − direct hiérarchique | +0,2073 | [+0,1533 à +0,2602] | < 0,0001 |
| Ambiance, régression − cascade | +0,1153 | [+0,0658 à +0,1654] | < 0,0001 |
| Ambiance, régression − direct | +0,0681 | [+0,0254 à +0,1111] | 0,0053 |
| Ambiance, flow − cascade | +0,0636 | [+0,0119 à +0,1167] | 0,0723 |
| Ambiance, flow − direct | +0,0164 | [−0,0270 à +0,0603] | 0,4982 |

Le score de la régression est de 0,765 contre 0,650 pour la cascade et 0,697 pour le direct. Le flow vaut 0,713. Pour la parole, notre système vaut 0,599 et la cascade 0,562. L’évaluation porte sur les sorties historiques avec le sélecteur initial. La métrique partage le même encodeur d’ambiance que la régression et le flow. L’écart de compatibilité ne permet donc pas de conclure que la qualité perçue est meilleure.

## Le nouveau sélecteur confirme-t-il son gain ?

Chaque modèle conserve ses quatre candidats d’origine pour chacune des 1 878 phrases. Les choix sont ceux enregistrés avant l’évaluation. Le score porte sur la parole d’entrée et l’ambiance choisie. Le rééchantillonnage apparié porte sur les phrases.

| Méthode | Choix initial | Nouveau choix | Écart WavLM et IC à 95 % |
|---|---:|---:|---:|
| Flow | 0,7296 | 0,7249 | −0,0047 [−0,0112 à +0,0015] |
| Régression | 0,7904 | 0,7933 | +0,0029 [−0,0008 à +0,0065] |

Les deux intervalles contiennent zéro. Le [gain CLAP LAION du flow](SELECTEUR.md) reste propre à la similarité audio avec la référence. L’évaluateur WavLM ne confirme pas de gain de compatibilité avec la phrase. Garder le choix initial pour les écoutes en cours.

**Proximité des données d’entraînement.** On mesure 1 moins le plus grand cosinus avec les 15 033 ambiances d’entraînement dans CLAP AudioLDM. La distance moyenne vaut 0,2390 pour les références. Avec le nouveau sélecteur, elle passe de 0,2614 à 0,2446 pour le flow et de 0,2298 à 0,2193 pour la régression. Les sorties se rapprochent en moyenne des exemples d’entraînement selon ce critère. Cette mesure ne prouve ni copie ni originalité.

## Que se passe-t-il si on inverse les réponses ?

**Mise à jour.** La [réplication sur les 100 scènes publiques](VERIFICATION_DUELS.md) intervertit aussi les lettres sur 20 scènes par direction. Pour les ambiances, les réponses restent B chez Qwen et A chez Voxtral même quand ces lettres désignent les positions opposées. Le pilote ci-dessous confondait encore les lettres et les positions.

Les deux juges comparent la plausibilité de chaque sortie à celle de la référence, avec le contexte en premier. Pour chaque juge, 12 scènes × 4 sorties × 2 ordres donnent 96 décisions. Les 12 contrôles supplémentaires par juge opposent la référence à elle-même. La consigne abrégée impose une seule lettre pour la première réponse, la seconde ou une égalité. La température vaut zéro. Les 216 requêtes ont abouti sans troncature signalée par le serveur.

| Juge | Premier extrait | Second extrait | Égalité | Même gagnant dans les deux ordres | Égalités sur extraits identiques |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Omni 3B | 8 | 68 | 20 | 2 sur 34 duels décisifs dans les deux ordres | 5/12 |
| Voxtral Mini 3B | 96 | 0 | 0 | 0 sur 48 | 0/12 |

Pour les **ambiances à partir de la parole**, Qwen choisit systématiquement la seconde réponse sur les 48 présentations et Voxtral la première sur les 48. Une moyenne de 50 % après inversion des positions serait trompeuse. Sur les deux directions, même en comptant les doubles égalités, seules 8 comparaisons sur 48 sont cohérentes pour Qwen et aucune pour Voxtral. Écarter ce classement. Le constat concerne cette consigne, les modèles quantifiés, le décodage et la prise en charge expérimentale des trois fichiers audio par llama.cpp. Les notes individuelles sur cinq critères suivent un protocole différent.

## Les notes individuelles sont-elles reproductibles ?

Les deux modèles ont été rechargés, puis le protocole individuel a été rejoué dans un dossier vide, sans réutiliser les réponses. Les plans des deux passages, les empreintes des fichiers audio, les consignes et les modèles concordent. Les 300 notes de Qwen et les 300 de Voxtral sont exactement identiques d’un passage à l’autre. Les 24 contrôles avec un contexte permuté se reproduisent eux aussi.

On compare l’espérance de la note sur les cinq chiffres possibles, avec la même graine, les mêmes instructions et le même matériel. Cela vérifie la répétabilité numérique dans cette configuration. La sensibilité à une reformulation, la validité perceptive et l’accord avec les humains restent des questions distinctes. Le second passage ne double pas l’effectif.

### Résultats locaux

Les liens vers les sorties dépendent des dossiers de calcul locaux, exclus de Git. Les tableaux ci-dessus résument les mesures utiles.

- [Références et filtre](../outputs/local_pilot/wavlm_eval/reference_summary.json) et [contrôle avant synthèse](../outputs/local_pilot/wavlm_eval/prior_filter.json)
- [Systèmes publics](../outputs/local_pilot/wavlm_eval/summary.json), [comparaisons appariées](../outputs/local_pilot/wavlm_eval/public_contrasts.json) et [sélecteur](../outputs/local_pilot/wavlm_eval/selector_summary.json)
- [Contrôles de position](../outputs/local_pilot/duels/summary.json) et [deuxième passage individuel](../outputs/local_pilot/audio_panel_retest/diagnostics.json)

## Reproduire les contrôles

Les scripts ci-dessous partent des sorties existantes du projet et des manifestes utilisés par le [pilote local](PILOTE_LOCAL.md). Les fichiers de résultats sont rangés sous `outputs/local_pilot/`, hors Git. Aucune de ces commandes ne lit les réponses humaines ni ne change les extraits présentés. Les résultats individuels par système peuvent révéler les sources des extraits et doivent rester hors de l’interface de collecte.

### Évaluateur WavLM

Placer les fichiers `config.json`, `preprocessor_config.json` et `pytorch_model.bin` de [microsoft/wavlm-large](https://huggingface.co/microsoft/wavlm-large/tree/c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c) dans `outputs/local_pilot/wavlm_large/`. Le script vérifie l’empreinte SHA-256 des poids. Les fichiers d’entrée incluent les manifestes TTAS et leur registre d’éligibilité, les dossiers `audio` et `speech` du corpus original, les caches `all_train_f`, `all_train_f_eval`, `all_val`, `all_test`, `s2a_train` et `s2a_test`, les poids de la régression et du flow, les sorties publiques et les [choix archivés](SELECTEUR.md). La comparaison de rappel utilise également le point de sauvegarde `compat/f_eval_whisper/model.pt` du pilote local.

Depuis la racine du dépôt sous PowerShell, avec les variables du [README](../README.md) et les modèles déjà en cache, exécuter ces commandes pour une nouvelle expérience. L’étape d’entraînement écrit dans `compat/f_eval_wavlm`. Garder le premier modèle pour reproduire ses scores à l’identique.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '3'
& $py -B -u scripts/cache_wavlm_eval.py --batch 16
if (-not (Test-Path outputs/local_pilot/compat/f_eval_wavlm/model.pt)) {
    & $py -B -u scripts/train_compat.py --run-name f_eval_wavlm data.train=outputs/local_pilot/wavlm_eval/train_f_eval.pt data.val=outputs/local_pilot/wavlm_eval/val.pt paths.outputs=outputs/local_pilot train.seed=42 train.epochs=50 train.eval_every=1
}
& $py -B -u scripts/score_wavlm_eval.py
& $py -B -u scripts/audit_prior_filter.py
```

### Juges locaux

Les chemins de cette machine reprennent ceux du premier pilote. Les processus temporaires de llama.cpp n’écoutent que sur la boucle locale. Le script des duels vérifie les empreintes des WAV et des manifestes. Les commandes de jugement peuvent reprendre après interruption. Pour obtenir une nouvelle répétition, choisir un dossier de résultats vide et conserver le dossier initial.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:SPEECHAUDIOLM_ROOT = 'D:\mlsp\cache\src\SpeechAudioLM'
$modeles = 'D:\mlsp\cache\models\local_judges'
$serveur = Join-Path $modeles 'llama-b13465\llama-server.exe'
$local = @('--models', $modeles, '--server', $serveur, '--device', 'Vulkan1')
& $py -B -u scripts/pilot_local_duels.py @local
& $py -B -u scripts/run_local_audio_panel.py @local --out outputs/local_pilot/audio_panel_retest
& $py -B scripts/check_local_judges.py --out outputs/local_pilot/audio_panel_retest --initial outputs/local_pilot/audio_panel
```
