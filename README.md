# hakka-tts : convertisseur pinyin hakka → audio

Objectif : saisir du pinyin hakka (ex. `ngai2 hok6`) et obtenir l'audio
correspondant. Le modèle est entraîné sur un corpus d'environ 1500 audios
étiquetés.

## Principe : partir du mandarin, puis affiner

Le pinyin hakka est proche du pinyin mandarin. Plutôt que d'entraîner un modèle
à partir de zéro (impossible avec environ 1 à 2 h d'audio), on reprend un
**modèle de synthèse mandarin déjà entraîné** et on l'**affine** sur le corpus
hakka :

1. **Phonèmes communs** (b, p, m, an, ang…) : on réutilise directement ceux du
   modèle mandarin.
2. **Phonèmes propres au hakka** (`v`, `ng-` en initiale, finales en `-m`,
   finales occlusives `-p -t -k`, `ii`…) : on crée de nouveaux symboles, et
   chacun est initialisé avec le phonème mandarin le plus proche (colonne
   `mandarin` de `config/phonemes.yaml`).
3. **Tons** : le hakka en a 6 (dont 2 tons d'entrée) contre 4 (+ neutre) en
   mandarin. On ajoute des embeddings de ton, chacun initialisé à partir du ton
   mandarin dont le contour est le plus proche.
4. **Affinage** : on entraîne sur le corpus, avec un taux d'apprentissage
   faible.

Modèle de départ conseillé : **MeloTTS (voix ZH)**. Il représente déjà le
chinois comme *initiale + finale + ton par phonème*, exactement la sortie de
`scripts/hakka_g2p.py`, et il se prête à l'affinage. Autre option :
VITS/Piper, qu'on peut exporter en ONNX pour une utilisation dans le navigateur
(site Vercel).

## Étapes

| # | Étape | État |
|---|-------|------|
| 1 | Inventaire phonologique (`config/phonemes.yaml`) | fait d'après le tableau du site ; contours des tons à valider |
| 2 | Découpe pinyin → initiale/finale/ton (`scripts/hakka_g2p.py`) | fait, testé |
| 3 | Inventaire du corpus + rapport de couverture (`scripts/prepare_dataset.py`) | fait, lit les exports e_reo |
| 4 | Conversion audio (`scripts/convert_audio.py`) | fait |
| 5 | Ajout des symboles et tons hakka au modèle mandarin (`colab/`) | fait, testé hors GPU |
| 6 | Affinage sur Google Colab (`colab/hakka_tts_colab.ipynb`) | lancé une première fois : modèle à 1 000 pas, tons peu fiables |
| 7 | Démo web : saisie de pinyin → audio (`space/`, Space Docker) | prête, testée avec un modèle factice ; pas encore en ligne |

## Utilisation

```bash
pip install -r requirements.txt
python -m pytest -q

# Tester la découpe
python scripts/hakka_g2p.py "ngai2 hok6"

# Analyser le corpus de l'application e_reo (export le plus récent)
python scripts/prepare_dataset.py --ereo-dir ../hakka/e_reo_json/01_11_2026

# ...ou un autre corpus, étiquettes dans un CSV fichier,pinyin
python scripts/prepare_dataset.py --audio-dir ~/ws/corpus --labels ~/ws/corpus/labels.csv
# ...ou étiquette = nom du fichier (ngai2_hok6.wav)
python scripts/prepare_dataset.py --audio-dir ~/ws/corpus
```

Puis convertir les audios (wav mono 16 bits 44,1 kHz, silences de début et de
fin coupés avec 0,1 s de marge, crête normalisée à -1 dBFS) :

```bash
python scripts/convert_audio.py   # lit data/metadata.csv
```

On obtient `data/wavs/` et `data/train.csv` (liste d'entraînement), plus
`data/audio_report.txt` (audios saturés, trop courts ou trop faibles).

Le rapport `data/coverage.txt` indique les initiales, finales et tons absents
du corpus. Le fichier `data/errors.csv` liste les étiquettes à corriger avant
l'entraînement.

## Entraînement sur Google Colab

1. Sur l'ordinateur : `python scripts/export_colab.py` produit
   `data/hakka_colab.zip` (wavs + `train.csv`, environ 140 Mo).
2. Déposer l'archive dans **Mon Drive/hakka-tts/**.
3. Ouvrir `colab/hakka_tts_colab.ipynb` dans Colab (Fichier > Importer, ou
   depuis GitHub), choisir un GPU, exécuter les cellules dans l'ordre.

Ce que fait le notebook :

- `colab/patch_melo.py` ajoute la langue `HAK` à MeloTTS (commit figé
  `2091453`) : 74 symboles `HK_*` ajoutés en fin de liste, 7 tons (0 = pause,
  1 à 6), une langue de plus, et le module `colab/hakka.py` (pinyin → phonèmes).
- `colab/init_checkpoint.py` fabrique le point de départ à partir du modèle
  chinois `myshell-ai/MeloTTS-Chinese`. Le chargeur de MeloTTS remettrait au
  hasard les tables dont la taille change ; ici chaque phonème hakka reprend
  la ligne de son équivalent mandarin, chaque ton celle du ton mandarin indiqué
  dans `phonemes.yaml`.
- Entraînement (`train.py` de MeloTTS), points de contrôle sur Drive : une
  session interrompue reprend où elle en était.
  Si la reprise échoue alors que des `G_*.pth` existent, l'entraînement
  s'arrête au lieu de repartir de l'étape 0 ; seuls les 3 points de contrôle
  les plus avancés sont gardés (tri par numéro d'étape, pas par date).
- Place sur Drive : une sauvegarde (G + D + DUR, avec l'état de l'optimiseur)
  pèse de l'ordre de 1 Go ; on en garde 2, tous les 1 000 pas. Les fichiers
  supprimés passent par la corbeille de Drive, qui compte dans le quota :
  l'étape « 5 bis » du notebook mesure la place et vide de la corbeille les
  seuls points de contrôle du projet.
- `colab/infer.py` : pinyin → wav avec le dernier point de contrôle.
- Réglage `SAVE_ON_DRIVE` (première cellule) : `False` entraîne sur le disque
  de Colab, sans rien écrire sur Drive, mais tout est perdu si la session
  s'arrête.
- Étape 7 : télécharge `hakka_model.zip` (générateur sans l'optimiseur +
  `config.json`), suffisant pour la synthèse, pas pour reprendre l'entraînement.

Choix : **BERT est désactivé** (`disable_bert`). À l'usage on saisit du
pinyin sans caractères chinois ; entraîner avec BERT puis l'utiliser sans
dégraderait le résultat.

## Démo web (Hugging Face Space)

Le dossier `space/` est une app Gradio : pinyin → audio, sur CPU, empaquetée
en **Space Docker** (le matériel « CPU basic » est gratuit ; un Space
« Static » ne peut pas lancer Python). Le site hakka-tahiti l'appelle depuis sa
page « Synthèse vocale » (API `/synthesize`).

1. Créer un Space sur huggingface.co : SDK **Docker** (modèle vierge),
   matériel **CPU basic**, visibilité **publique**. Un Space déjà créé en
   « Static » passe en Docker en remplaçant son `README.md` par celui de
   `space/` (ligne `sdk: docker`).
2. Y déposer `space/Dockerfile`, `space/app.py`, `space/requirements.txt`,
   `space/README.md`, et un dossier `model/` avec `G_hakka.pth` et
   `config.json` (le `hakka_model.zip` de l'étape 7 du notebook, décompressé).
   Ou bien mettre ces deux fichiers dans un dépôt de modèle Hugging Face et
   donner son nom dans la variable `MODEL_REPO` des réglages du Space.
3. Construction de l'image (onglet Logs, 5 à 10 min) : dépendances, puis
   `python app.py --setup-only` récupère ce dépôt et MeloTTS (commit figé) et
   applique `patch_melo.py`. Au démarrage, l'app charge seulement le modèle.
4. Sur Vercel (projet hakka-tahiti) : variable `HAKKA_TTS_SPACE` =
   `utilisateur/nom-du-space`.

Versions figées : Python 3.12, torch 2.11.0 (torch 2.16 n'a plus
`torch.jit.script`, utilisé par MeloTTS), Gradio 6.34, `@gradio/client` 2.9.0
côté site. Testé avec un modèle aux poids aléatoires : environ 0,4 s de
calcul par courte phrase sur CPU.

L'entraînement, lui, reste sur Colab (ou Kaggle) : le Space gratuit n'a pas de
GPU et son disque est effacé à chaque redémarrage.

## Voix du site sur Vercel (`vercel_voix/`)

Autre hébergement que le Space : un petit service HTTP (`GET /synthesize?texte=…&vitesse=1`
→ wav), dans un **projet Vercel à part** du site, pour qu'un plafond de dépenses
puisse mettre la voix en pause sans couper le site. Les réponses sont gardées
par le CDN : une réécoute ne refait pas le calcul.

1. Copier `G_hakka.pth` et `config.json` dans `model/` à la racine (hors git).
2. Variable `HAKKA_TTS_SECRET` : une longue clé au hasard, la même sur ce projet
   et sur hakka-tahiti.
3. `vercel --prod` depuis ce dossier : `Dockerfile.vercel` est détecté.
4. Sur le projet hakka-tahiti : variable `HAKKA_TTS_URL` = adresse du service.

Le service ne répond qu'aux adresses signées par le site, qui demande une
connexion et limite les écoutes par jour (`synthese.py`). Il refuse les autres
sans charger le modèle.

**Voix de Hong Kong.** Avec `voix=hk-femme` ou `voix=hk-homme`, la phrase est lue par
les modèles de l'association [HKILANG](https://hkilang.org) (香港本土語言保育協會), licence MIT :
[TTS-models](https://github.com/hkilang/TTS-models) et le dictionnaire de
[TTS](https://github.com/hkilang/TTS), téléchargés à la construction de l'image. Le site
envoie les caractères et leur pinyin de Tahiti (`我 食|ngai1 shit6`) ; `hkilang.py` lit les
caractères avec le dictionnaire de Hong Kong. Le pinyin départage seulement leurs
lectures multiples, et sert pour un caractère absent chez eux.
Déployer ce service **avant** le site : l'ancien service refuse le paramètre `voix`.

Mesuré sur PC, un seul fil de calcul : environ 1,6 s de processeur par courte
phrase, 8 s au démarrage, 950 Mo de mémoire. L'image Docker n'a pas encore été
construite.

## Corpus e_reo

Chaque dossier daté de `~/ws/hakka/e_reo_json/` est un export complet de
l'application : `wordCorpus.json`, `expressionCorpus.json`, `themeCorpus.json`
et les audios (wav mono 48 kHz, nommés par leur UUID, **sans extension**).
Les exports se recouvrent : n'en utiliser qu'un, le plus récent.

Une entrée du corpus relie un audio à son pinyin :

```json
{"audio": "f47ec58a-…", "translations": {"target": "a¹kiu¹ 阿舅", …}}
```

`HakkaG2P` lit directement cette notation : tons en exposant, syllabes collées,
hanzi et ponctuation ignorés.

Les corrections d'étiquettes et les entrées écartées sont dans
`config/corpus_overrides.yaml` (clé : UUID de l'audio) ; l'export n'est pas
modifié.

État de l'export du 01/11/2026 : 1476 audios (28 min), 4 écartés (phrases avec
prénoms : Jean, Teva, René, Édouard Chan), 1472 analysés sans erreur, 712
syllabes distinctes. `gok³` (牛角包) est corrigé en `gok⁵`.

Après conversion : 26,5 min de parole (138 Mo). Avertissements : 6 audios
d'une syllabe de moins de 0,3 s dès l'origine (e³ ×3, fat⁶, am⁴, bak⁵) et un
audio saturé (一九九六年, `0ea752bd-…`), à réenregistrer si possible.

## Statistiques du dictionnaire du site

`python scripts/site_stats.py` lit les données de la page
[dictionnaire-caracteres](https://hakka-tahiti.vercel.app/dictionnaire-caracteres)
(lecture Wenfa du lexique, ou déduite des correspondances pour les autres
caractères) et les compare au corpus audio. Sorties : `data/site_stats.txt` et
`data/recording_priorities.csv` (syllabes sans audio, avec des caractères
d'exemple, du plus courant au plus rare).

Constat au 29/11/2026 : toutes les lectures du site sont reconnues par
`phonemes.yaml`. Le lexique est couvert à 99 % par les syllabes enregistrées,
mais les 7 253 caractères hors lexique (confiance ≥ 50 %) seulement à 54 %.
606 syllabes n'ont aucun audio, dont 158 jamais enregistrées même avec un autre
ton (ngao, piao, kun, pao, tap…).

Les correspondances mandarin → Wenfa (569 caractères) ne servent **pas** à
initialiser les phonèmes : elles relient des sons qui ont la même origine
historique, pas des sons qui se ressemblent (hakka k ↔ mandarin q ou j).
Le modèle a besoin de la seconde chose.

## Conventions


- Tons notés par un **chiffre de 1 à 6** en fin de syllabe ; les tons 5 et 6
  (d'entrée) n'apparaissent que sur les finales en `-p -t -k`.
- Syllabes séparées par des espaces, des tirets ou des apostrophes.
- Tons en exposant (¹…⁶) acceptés, ainsi que les syllabes collées (`a1kiu1`).
- `ü` (zü, sü, cü) est noté `v` en interne.

## Licence

Le **code** est sous [GNU AGPL v3](LICENSE) (`AGPL-3.0-only`), au nom de
[tahitoaa](https://github.com/tahitoaa) : vous pouvez le réutiliser et le modifier, à
condition de garder les mentions d'auteur et de publier le code de votre version,
même si elle n'est accessible qu'en ligne.

**Les audios, les modèles entraînés avec eux et le lexique Wen Fa en sont exclus** : aucun
droit de réutilisation n'est accordé sans l'accord de leurs ayants droit.
Le détail est dans [NOTICE.md](NOTICE.md).
