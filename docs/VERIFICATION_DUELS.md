# Vérification des juges sur les 100 scènes publiques

La [vérification sur nos propres sorties](DUELS_INTERNES.md) étend le test à 4 075 entrées en remplaçant les deux options par nos générations.

## Protocole

Le [premier pilote](CONTROLES_EVALUATION.md) présentait les quatre systèmes face à la référence sur six scènes par direction. Pour la réplication du 20 décembre, le tirage est figé avant l’observation des nouvelles réponses. Chaque scène publique a un système à comparer à la référence. Les quatre systèmes couvrent chacun 25 scènes par direction, selon les graines 7030 et 7031. Les deux juges entendent les mêmes paires.

- **Ordre des fichiers.** On présente le contexte suivi de la génération et de la référence. Puis on présente le même contexte en inversant les deux fichiers. La première option s’appelle A, la seconde B et T représente l’égalité. Si le juge répond deux fois A ou deux fois B, il a choisi deux fichiers différents. Si sa réponse passe de A à B ou de B à A, il a conservé le même gagnant.
- **Lettres.** Sur 20 scènes par direction hors des 12 scènes du pilote, cinq par système, on refait les deux présentations en renommant les options B puis A. Ce contrôle change une phrase de la consigne. Les fichiers gardent le même ordre à chaque comparaison entre les deux variantes. Répéter une lettre dans ce contrôle ne permet pas de savoir si le modèle ignore la nouvelle consigne ou si le décodage favorise une lettre.
- **Unité d’analyse.** Chaque direction utilise les mêmes 100 identifiants publics. Il y a 94 scènes nouvelles dans chaque direction, dont 88 absentes des deux volets du premier pilote. L’unité pertinente est la paire de décisions par scène. Le calcul standard couvre 100 des 400 duels système–référence possibles dans chaque direction. Le pilote précédent reste séparé et ne gonfle pas l’effectif.
- **Portée.** Le juge reçoit trois WAV, une consigne abrégée en anglais sur la plausibilité, le choix entre trois lettres et un seul jeton à température nulle. Ce contrôle porte sur les deux petits modèles quantifiés en local avec cette version de llama.cpp. Les résultats ne caractérisent ni les autres modèles des mêmes familles, ni les cinq notes individuelles, ni l’écoute humaine.

## Résultats

**Les votes A/B locaux ne permettent pas de classer les générateurs.** Les 960 décisions ont été enregistrées, sans échec ni troncature signalée. Il y a 800 décisions avec la convention habituelle et 160 avec les lettres interverties.

| Sortie à juger | Juge | A | B | Égalités | Gagnant différent | Même gagnant | Une égalité | Deux égalités |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ambiance | Qwen2.5-Omni | 0 | 200 | 0 | 100 | 0 | 0 | 0 |
| Ambiance | Voxtral Mini | 200 | 0 | 0 | 100 | 0 | 0 | 0 |
| Parole | Qwen2.5-Omni | 12 | 99 | 89 | 45 | 2 | 17 | 36 |
| Parole | Voxtral Mini | 200 | 0 | 0 | 100 | 0 | 0 | 0 |

Les trois premières colonnes numériques comptent les **200 présentations** de chaque ligne. Les quatre dernières comptent les **100 scènes**. Sur les ambiances, le gagnant change à chaque inversion, y compris pour les 88 scènes totalement absentes du premier pilote. Les 48 décisions répétées à l’identique depuis le pilote ont toutes été reproduites.

### Que se passe-t-il quand on change seulement les lettres ?

| Sortie | Juge | Même lettre, autre position | Même position, autre lettre | Une égalité | Deux égalités |
|---|---|---:|---:|---:|---:|
| Ambiance | Qwen2.5-Omni | 40 | 0 | 0 | 0 |
| Ambiance | Voxtral Mini | 40 | 0 | 0 | 0 |
| Parole | Qwen2.5-Omni | 12 | 0 | 12 | 16 |
| Parole | Voxtral Mini | 40 | 0 | 0 | 0 |

Chaque ligne compare les réponses avec et sans inversion des lettres pour 20 scènes et deux ordres fixes par scène. Sur les ambiances, Qwen répond encore B et Voxtral encore A alors que ces lettres désignent désormais les extraits opposés. Cela exclut une explication par la seule position du son. C’est un comportement observé avec cette consigne. Une préférence de décodage et une difficulté à interpréter la consigne ou les trois extraits restent possibles.

**Exemple de lecture.** La génération vient en premier et la référence en second. Qwen répond B, donc choisit la référence. Quand les deux fichiers changent de place, il répond B et choisit la génération. Un score corrigé de 50 % masquerait l’absence de choix cohérent.

## Vérifications et reproduction

Les [résultats appariés](../outputs/local_pilot/duels_public/paired.csv) donnent, pour chaque scène et chaque juge, les lettres émises quand la génération vient en premier et quand elle vient en second. Les deux colonnes de contrôle sont vides si l’expérience d’inversion des lettres n’était pas prévue sur cette scène. Les numéros de scène suivent l’ordre des identifiants publics. Les lettres n’ont aucun lien avec l’interface des volontaires. Le [résumé](../outputs/local_pilot/duels_public/summary.json) distingue les scènes nouvelles et les sous-groupes par système.

Depuis la racine du dépôt, une fois le premier pilote reproduit, utiliser les mêmes chemins que dans les [contrôles locaux](CONTROLES_EVALUATION.md). Les scripts vérifient les empreintes des WAV, les versions des modèles, le plan, la consigne et la cohérence entre chaque lettre et l’extrait choisi. Une relance dans le même dossier reprend les requêtes manquantes.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$modeles = 'D:\mlsp\cache\models\local_judges'
$serveur = Join-Path $modeles 'llama-b13465\llama-server.exe'
& $py -B scripts/replicate_duels.py --models $modeles --server $serveur --device Vulkan1
& $py -B scripts/audit_duels.py
```

## Panel à trois familles

Le [panel configuré](../configs/base.yaml) associe Qwen3-Omni 30B, Gemini et OpenAI audio. L’ancien plan mentionnait aussi Audio Flamingo 3. Ce modèle n’a pas d’adaptateur actif dans la fabrique de juges. Le chargement local de Qwen3-Omni est prévu en BF16 sur GPU, soit environ 60 Go pour 30 milliards de poids avant surcoûts. Les 8 Go de la carte locale ne suffisent pas à le charger en entier dans ce format. Un autre format ou une exécution partagée avec le processeur demanderait une validation séparée.

Le mode `--dry-run` a vérifié les manifestes des 100 scènes par direction. Aucune entrée n’est écartée. Les cinq critères, cinq systèmes en incluant la référence, deux ordres et quatre systèmes opposés à la référence donnent, pour les deux directions réunies, 5 000 notes et 8 000 décisions par juge. Les API sont configurées pour cinq tirages par note. L’estimation avant reprise est de 13 000 appels Qwen locaux, 33 000 appels Gemini et 33 000 appels OpenAI audio. Le plan ne confirme ni disponibilité, ni prix, ni compatibilité effective des services. Aucun fichier n’a été envoyé à ces services.

Pour vérifier d’abord le comportement d’autres juges, un essai sur les 20 scènes de contrôle d’une seule direction, un critère, deux ordres et deux conventions de lettres représenterait 80 appels par juge. C’est une proposition d’essai distincte du protocole complet.
