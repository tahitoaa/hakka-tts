---
title: Synthèse vocale hakka
emoji: 🗣️
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Synthèse vocale hakka (pinyin → audio)

Démo du modèle de [hakka-tts](https://github.com/tahitoaa/hakka-tts) :
MeloTTS (voix chinoise) affiné sur un corpus hakka de Tahiti.

Fichiers du Space : `app.py`, `requirements.txt`, `README.md` (ce fichier,
copiés depuis le dossier `space/` du dépôt), et le modèle :

- soit un dossier `model/` avec `G_hakka.pth` et `config.json`
  (`hakka_model.zip` de l'étape 7 du notebook, décompressé) ;
- soit la variable `MODEL_REPO` (réglages du Space) qui désigne un dépôt de
  modèle Hugging Face contenant ces deux fichiers.

API utilisée par le site : `/synthesize` (texte, vitesse) → audio.
