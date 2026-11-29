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
| 1 | Inventaire phonologique (`config/phonemes.yaml`) | brouillon, **à corriger d'après le tableau du site** |
| 2 | Découpe pinyin → initiale/finale/ton (`scripts/hakka_g2p.py`) | fait, testé |
| 3 | Inventaire du corpus + rapport de couverture (`scripts/prepare_dataset.py`) | fait |
| 4 | Conversion audio (wav mono 44,1 kHz, découpe des silences) | à faire |
| 5 | Ajout des symboles et tons hakka au modèle mandarin | à faire |
| 6 | Affinage (GPU nécessaire : Colab, ou une carte de 12 Go ou plus) | à faire |
| 7 | Démo web : saisie de pinyin → audio | à faire |

## Utilisation

```bash
pip install -r requirements.txt
python -m pytest -q

# Tester la découpe
python scripts/hakka_g2p.py "ngai2 hok6"

# Analyser le corpus (étiquettes dans un CSV fichier,pinyin)
python scripts/prepare_dataset.py --audio-dir ~/ws/corpus --labels ~/ws/corpus/labels.csv
# ...ou étiquette = nom du fichier (ngai2_hok6.wav)
python scripts/prepare_dataset.py --audio-dir ~/ws/corpus
```

Le rapport `data/coverage.txt` indique les initiales, finales et tons absents
du corpus. Le fichier `data/errors.csv` liste les étiquettes à corriger avant
l'entraînement.

## Conventions actuelles (à ajuster)

- Tons notés par un **chiffre de 1 à 6** en fin de syllabe ; les tons 5 et 6
  (d'entrée) n'apparaissent que sur les finales en `-p -t -k`.
- Syllabes séparées par des espaces, des tirets ou des apostrophes.
- Si le site note les tons avec des **diacritiques**, il faudra ajouter la
  conversion vers les chiffres dans `HakkaG2P.normalize`.
