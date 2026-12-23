# Pourquoi les juges choisissent-ils toujours la même lettre ?

**La formulation influence le verdict.** Avec les mêmes fichiers audio dans le même ordre, le simple fait de citer B avant A dans la dernière phrase change entre 26 et 40 réponses sur 48 selon le juge. Dans ces conditions, les duels servent à mesurer la fiabilité des juges. On les exclut du classement des générateurs.

## Où intervient le duel ?

1. **Génération et sélection.** Le système reçoit un contexte sonore ou une phrase. Le sélecteur initial `f` choisit parmi huit candidats de parole ou quatre candidats d’ambiance. Les sorties de l’étude humaine sont déjà enregistrées quand les juges interviennent.
2. **Évaluation des fichiers.** Les métriques de compatibilité et de qualité, l’écoute humaine, les notes individuelles du panel et les duels sont calculés séparément. Les réponses A/B/T ne modifient aucun WAV, aucune sélection, aucune note humaine et aucune des 600 notes automatiques par critère.
3. **Duel.** Le juge reçoit le contexte et deux extraits. Il désigne celui qui convient le mieux à la situation ou répond T pour une égalité. Les lettres sont des étiquettes temporaires, sans lien avec les positions A à E, réordonnées pour les volontaires. Sur les [100 scènes publiques](VERIFICATION_DUELS.md), on compare une génération et la référence. Dans les [duels internes](DUELS_INTERNES.md), on compare deux de nos générations.

**Exemple.** Au premier passage, A désigne la régression et B le flow. Le juge dit A. On échange les fichiers, A désigne maintenant le flow et le juge dit encore A. Chaque méthode reçoit une victoire et une défaite. La [moyenne des deux passages](../src/cosynth/eval/scoring/win_rate.py) donne 50 % à chacune, exactement comme deux égalités. Ici le juge a changé de gagnant. Conserver le même fichier aurait exigé de répondre A puis B.

Le [bilan humain](../results/README.md) utilise la note globale donnée directement sur 100. Le [panel individuel](PILOTE_LOCAL.md) utilise les probabilités des notes 1 à 5, une normalisation par juge et critère, puis cinq critères de même poids. Les corrélations de rang avec cinq parcours complets valent 0,396 pour la parole et 0,311 pour l’ambiance. Ce panel comprend Qwen et Voxtral. Gemma a participé uniquement au diagnostic des duels. Il n’existe pas de note finale unique qui additionne ces mesures.

## Ce qui a changé dans la consigne

Dans [le script du duel](../scripts/pilot_local_duels.py), les trois fichiers précèdent le texte. La consigne de plausibilité indique explicitement quelle lettre correspond à chaque extrait. Dans le test principal, on conserve cette correspondance et on change seulement l’ordre des deux premières propositions de la dernière phrase.

```diff
- A for option A, B for option B, or T
+ B for option B, A for option A, or T
```

Après six scènes pilotes, on a retenu 24 autres scènes hors du pilote et du jeu public, sans consulter les votes pour les choisir. Il y a 12 scènes par direction, avec deux scènes pour chaque combinaison de type de comparaison et d’attribution des lettres. Chaque scène est présentée dans les deux ordres. Les **48 décisions par consigne** d’un juge portent donc sur **24 scènes**. Le tableau compare toujours deux consignes à ordre des fichiers identique.

| Juge local | Consigne A puis B | Consigne B puis A | Verdict modifié | Gagnant inversé | Choix devenu égalité |
|---|---|---|---:|---:|---:|
| Voxtral Mini 3B | 48 A | 12 A, 36 B | 36/48 | 36 | 0 |
| Qwen2.5-Omni 3B | 40 B, 8 T | 21 A, 27 T | 40/48 | 21 | 19 |
| Gemma 4 E2B | 48 A | 22 A, 26 B | 26/48 | 26 | 0 |

En comptant chaque scène une seule fois, au moins une des deux réponses change sur 18 scènes pour Voxtral, 21 pour Qwen et 15 pour Gemma, sur 24 dans chaque cas. Les huit égalités initiales de Qwen restent des égalités. Pour la parole puis l’ambiance, le nombre de verdicts modifiés sur 24 est respectivement de 24 et 12 pour Voxtral, 16 et 24 pour Qwen, 10 et 16 pour Gemma.

**Que se passe-t-il quand on échange les fichiers ?** Avec la consigne initiale, Voxtral et Gemma changent de gagnant sur les 24 scènes. Qwen change de gagnant sur 19 scènes, donne une égalité pour un des deux ordres sur deux scènes et deux égalités sur trois scènes. Aucun des trois ne conserve le même gagnant explicite. Avec la nouvelle énumération, seul Gemma conserve un même gagnant sur 4 des 24 scènes. Inverser l’énumération ne suffit donc pas à corriger le protocole.

## Contrôles complémentaires

- **Couverture.** Le [calcul complet](../results/bilan.html#juges) porte sur 4 075 entrées, correspondant à 2 220 identifiants distincts. Il comprend 16 300 décisions principales et 96 contrôles. Voxtral a choisi A dans 8 150 cas sur 8 150. Pour les ambiances, Qwen a choisi B dans 3 753 cas sur 3 756. Seuls ces deux modèles ont passé ce test complet. La variante de consigne et Gemma ont été testés sur les échantillons décrits ici.
- **Lecture des réponses.** Sur les six scènes pilotes dans les deux ordres, les trois modèles produisent B dans 12/12 cas et T dans 12/12 cas quand on leur demande explicitement de répondre ainsi en ignorant les sons. Le programme accepte donc les trois lettres. Pour Qwen et Voxtral, inverser l’ordre de la grammaire de décodage ou retirer la contrainte de lettre reproduit les résultats initiaux du pilote. Remplacer A, B et T par 1, 2 et 0 conduit ces deux juges à répondre 1 dans 12/12 cas chacun.
- **Égalités connues.** Avec deux copies du même fichier, Gemma choisit A dans 6/6 cas, malgré la mention explicite des extraits identiques. Les douze réponses libres de Gemma avec les paramètres par défaut s’arrêtent à la limite de 24 jetons sans lettre visible. Elles restent invalides.
- **Un zéro dans les votes.** Le décodage à température nulle retient le meilleur jeton autorisé. Dans un contrôle distinct à température 1, les poids de Voxtral renormalisés sur les lettres valent en moyenne 79,4 % pour A, 15,9 % pour B et 4,7 % pour T. On observe 8 A, 2 B et 2 T sur 12 tirages. Ces poids décrivent le contrôle. Ils ne mesurent ni l’exactitude du juge ni les probabilités historiques des 8 150 réponses.
- **Justification libre.** Avec la grille longue du projet, le lecteur automatique valide 1 réponse de Voxtral sur 18 et 0 de Qwen sur 18. Quatre réponses atteignent la limite de 256 jetons. Les 35 réponses hors format restent invalides. Plusieurs éléments ont changé ensemble, dont la présentation des fichiers et le format attendu.

## Gemma avec réponse directe

Un contrôle supplémentaire fixe explicitement `enable_thinking=false` dans le gabarit de conversation du serveur. Sur les six scènes pilotes, la consigne initiale donne 10 B et 2 A au lieu de 12 A. Les six paires identiques donnent 4 B et 2 A, soit encore zéro égalité.

| Réglage sur les 24 autres scènes | Réponses sur 48 | Même gagnant dans les deux ordres | Gagnant différent |
|---|---|---:|---:|
| Par défaut, A cité en premier | 48 A | 0/24 | 24/24 |
| Par défaut, B cité en premier | 22 A, 26 B | 4/24 | 20/24 |
| Réponse directe, A cité en premier | 16 A, 32 B | 4/24 | 20/24 |
| Réponse directe, B cité en premier | 48 B | 0/24 | 24/24 |

En réponse directe, chaque verdict est le même avec une lettre imposée par la grammaire ou une réponse libre limitée à 24 jetons, sur 96 présentations appariées et 30 contrôles pilotes. **Changer ce réglage déplace la préférence vers B sans rendre les choix fiables.** Les 426 requêtes locales de Gemma comprennent 174 requêtes initiales et 252 contrôles supplémentaires. Le serveur ne signale aucune troncature de l’entrée audio. La limite de longueur d’une réponse libre est une question distincte.

## Portée et recommandation pour le rapport

L’[évaluation individuelle sur cinq critères](../results/juges/README.md) utilise les trois modèles locaux. Le [panel prévu](EVAL_PHASE2.md) regroupait Qwen3-Omni, Gemini et OpenAI audio. Ces trois juges restent à évaluer. Le diagnostic local porte sur Qwen2.5-Omni 3B et Voxtral Mini 3B en Q4_K_M et [Gemma 4 E2B](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/main) en Q4_0, avec projecteurs Q8_0 dans llama.cpp b13465. Le serveur signale que sa prise en charge de l’audio est expérimentale. Les observations sont propres à ces modèles, à leur quantification, au moteur et à la tâche de plausibilité.

La modification du texte produit un effet à données constantes. Le test ne permet pas de déterminer ce que chaque modèle a compris des sons, ni de séparer entièrement l’effet du modèle de celui du moteur d’inférence. Une amélioration du taux de réponses valides ne suffit pas à valider le jugement.

**Pour la remise**, présenter les duels dans la section sur la fiabilité des juges. Conserver les notes humaines et les mesures automatiques séparées. Vérifier un futur protocole sur des extraits identiques, des cas où une réponse est manifestement plus plausible et des duels humains indépendants. Faire varier séparément l’ordre des fichiers, l’attribution des lettres et l’ordre des choix dans le texte. Publier aussi les égalités, les réponses illisibles et la proportion de scènes avec le même gagnant dans les deux ordres.

## Vérifications locales

Les pilotes de [consigne courte](../scripts/probe_duel_prompt.py) et de [consigne avec justification](../scripts/probe_panel_rubric.py), la [réplication](../scripts/replicate_duel_prompt.py) et le [test Gemma](../scripts/probe_gemma_local.py) utilisent les générations figées. Les empreintes SHA-256 des WAV, des modèles et du serveur sont contrôlées. Pour les deux premiers modèles, les réponses de référence des 24 scènes viennent du calcul complet. Celles des six scènes pilotes ont aussi été reproduites à l’identique. Les variantes de Gemma sont calculées localement dans un ordre mélangé sur les 24 scènes.

Pour recalculer le [résumé chiffré](../results/bilan.html#juges) à partir des journaux existants, sans lancer de modèle, exécuter depuis la racine du dépôt.

```powershell
.\.venv\Scripts\python.exe -B scripts/diagnose_prompt_bias.py
```

Le script reconstruit les empreintes des consignes d’origine avec les chemins audio ordonnés et contrôle l’appariement des demandes entre juges. Les données brutes de l’écoute humaine ne sont pas nécessaires. Les contrôles supplémentaires de Gemma correspondent aux options `--direct` et `--direct-repeat`.
