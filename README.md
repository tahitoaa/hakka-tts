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
| 5 | Ajout des symboles et tons hakka au modèle mandarin | à faire |
| 6 | Affinage (GPU nécessaire : Colab, ou une carte de 12 Go ou plus) | à faire |
| 7 | Démo web : saisie de pinyin → audio | à faire |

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

## Conventions


- Tons notés par un **chiffre de 1 à 6** en fin de syllabe ; les tons 5 et 6
  (d'entrée) n'apparaissent que sur les finales en `-p -t -k`.
- Syllabes séparées par des espaces, des tirets ou des apostrophes.
- Tons en exposant (¹…⁶) acceptés, ainsi que les syllabes collées (`a1kiu1`).
- `ü` (zü, sü, cü) est noté `v` en interne.
