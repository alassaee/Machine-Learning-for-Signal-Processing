# Les juges gardent-ils la même lettre quand les deux options viennent de chez nous ?

**Calcul terminé.** Les [résultats complets](../outputs/local_pilot/duels_own/RESULTATS.md) couvrent les 4 075 entrées de Qwen et Voxtral. Le [diagnostic de la consigne](DIAGNOSTIC_CONSIGNES.md) examine aussi Gemma 4 E2B sur six scènes pilotes et 24 scènes supplémentaires. Il explique pourquoi les choix A/B restent exclus du classement des systèmes.

Le [test sur les 100 scènes publiques](VERIFICATION_DUELS.md) opposait une génération à une référence. Ici, on garde la consigne de plausibilité et les options A, B et T (égalité). Seul le contexte initial vient de TTAS. Les deux réponses possibles viennent de nos fichiers générés. L’interface d’écoute humaine et les annotations restent indépendantes de cette expérience.

## Suivre le calcul sur ce poste

- Le [suivi local](../outputs/local_pilot/duels_own/SUIVI.md) indique l’heure de mise à jour, la progression et une estimation de la durée restante. La vitesse varie selon le juge et la charge du GPU.
- Le [contrôle initial](../outputs/local_pilot/duels_own/CONTROLE.md) porte sur 24 scènes absentes des 100 publiques. Il est terminé. Les 192 décisions sont valides, sans troncature signalée.
- Le [tableau de résultats](../outputs/local_pilot/duels_own/RESULTATS.md) est actualisé par lots de 250 requêtes et à la fin de chaque juge. Les paires incomplètes attendent la deuxième présentation. Qwen passe avant Voxtral, donc leurs effectifs peuvent différer pendant l’exécution.
- Le [résumé détaillé](../outputs/local_pilot/duels_own/summary.json) donne les comptages par type de sortie, convention de lettres et sous-ensemble. Attendre que `complete` vaille `true` pour le bilan final.

Depuis la racine du dépôt dans PowerShell, chacune des commandes s’utilise séparément.

```powershell
# Lire le dernier état enregistré
.\scripts\lancer_duels.ps1 -Status

# Demander une pause après la requête en cours
.\scripts\lancer_duels.ps1 -Pause

# Lancer ou reprendre en arrière-plan après la pause
.\scripts\lancer_duels.ps1
```

Laisser le poste éveillé et le disque D connecté. La reprise vérifie les empreintes des WAV, les modèles, les requêtes et le plan. Elle conserve les décisions déjà valides. Les journaux des tentatives restent dans les sous-dossiers `pilot`, `controls` et `rest` de `outputs/local_pilot/duels_own`. Le prérequis est la présence des générations archivées, des choix du sélecteur et du [pilote local](CONTROLES_EVALUATION.md) avec ses paramètres de modèles.

## Plan fixé avant les réponses

Il y a **4 075 entrées pour 2 220 identifiants distincts**. Une scène peut servir dans les deux directions. Chaque entrée reçoit une des trois comparaisons prévues pour sa direction. Les graines 7031 et 7032 répartissent les entrées entre ces comparaisons et les deux correspondances entre lettres et positions. Pour une entrée donnée, les deux juges reçoivent les mêmes fichiers. Les 12 225 WAV ont été vérifiés. Les deux sorties de chaque paire diffèrent après décodage en mono.

| Sortie | Deux options en concurrence | Entrées |
|---|---|---:|
| Ambiance | Régression et flow, sélection initiale par f | 626 |
| Ambiance | Régression et flow, nouveau sélecteur | 626 |
| Ambiance | Premier candidat de chaque modèle | 626 |
| Parole | Meilleur candidat de chaque groupe de quatre | 733 |
| Parole | Premier candidat de chaque groupe de quatre | 732 |
| Parole | Candidat le mieux noté et candidat le moins bien noté parmi huit | 732 |

Pour la parole, les huit candidats viennent du même générateur. Les sélections archivées à quatre et à huit candidats retiennent exactement le même WAV dans 1 111 des 2 197 cas. Les groupes disjoints permettent de varier les choix. Les termes « meilleur » et « moins bien noté » décrivent le score de sélection automatique, sans présumer du jugement humain.

Chaque juge entend chaque paire dans **les deux ordres**. Environ la moitié des entrées nomment le premier extrait A, l’autre moitié B. Cette convention reste fixe pendant l’échange des sons. Sur les 24 scènes du contrôle, on répète ensuite les deux présentations en inversant uniquement les noms A et B. Les 96 décisions supplémentaires servent à isoler l’effet des lettres et restent hors du comptage principal. Le total attendu est de **16 300 décisions principales et 96 décisions supplémentaires**. Les 192 décisions du contrôle initial sont incluses dans ce total.

Dans 37 entrées de parole, au moins un fichier dure moins de 100 ms. L’analyse principale les conserve. Le champ `without_short_clips` permet de vérifier séparément les résultats sans ces entrées. Le champ `non_public` écarte les 100 scènes publiques dans chaque direction.

## Lecture du contrôle

Sur les ambiances, Qwen2.5-Omni 3B répond B dans les 48 présentations et Voxtral Mini 3B répond A dans les 48, en comptant les deux conventions de lettres. Sur les voix, Voxtral répond A dans les 48 présentations. Qwen répond B 28 fois et signale 20 égalités.

Si le juge choisit A, puis A quand les extraits changent de place, le fichier choisi change. Si le juge conserve aussi A lorsque seuls les noms changent, le premier ou le second emplacement ne suffit pas à expliquer ce comportement. Une préférence pour la lettre et une difficulté à suivre la consigne restent possibles.

Cette vérification porte sur deux juges locaux quantifiés, la plausibilité et une réponse contrainte à un jeton. Elle ne permet pas de classer les générateurs, de conclure pour d’autres juges ou de prédire les choix humains. Les deux présentations sont appariées. Elles ne doublent pas le nombre de scènes indépendantes.
