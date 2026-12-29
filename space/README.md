---
title: Synthèse vocale hakka
emoji: 🗣️
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: agpl-3.0
---

# Synthèse vocale hakka (pinyin → audio)

Démo du modèle de [hakka-tts](https://github.com/tahitoaa/hakka-tts) :
MeloTTS (voix chinoise) affiné sur un corpus hakka de Tahiti.

Space Docker (matériel « CPU basic », gratuit). Fichiers du Space :
`Dockerfile`, `app.py`, `requirements.txt`, `README.md` (ce fichier, copiés
depuis le dossier `space/` du dépôt), et le modèle :

- soit un dossier `model/` avec `G_hakka.pth` et `config.json`
  (`hakka_model.zip` de l'étape 7 du notebook, décompressé) ;
- soit la variable `MODEL_REPO` (réglages du Space) qui désigne un dépôt de
  modèle Hugging Face contenant ces deux fichiers.

API utilisée par le site : `/synthesize` (texte, vitesse) → audio.
