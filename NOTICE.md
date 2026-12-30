# Ce que couvre la licence

Copyright (C) 2026 [tahitoaa](https://github.com/tahitoaa)

Le **code** de hakka-tts est un logiciel libre, sous **GNU Affero General Public
License, version 3** seulement (`AGPL-3.0-only`). Le texte complet, qui seul fait
foi, est dans [LICENSE](LICENSE). Le code est fourni sans aucune garantie, dans
les limites prévues par la licence.

## En bref

Vous pouvez utiliser, étudier, modifier et redistribuer le code, y compris à
des fins commerciales, à condition de :

- conserver les mentions de copyright et de licence ;
- signaler vos modifications ;
- placer sous la même licence les versions modifiées que vous distribuez ;
- proposer le code source de votre version à ses utilisateurs, **même si elle
  n'est accessible qu'en ligne**, comme un site web.

## Ce que la licence couvre

Le code Python, le notebook, la démo (`space/`), les fichiers de configuration, les
tests et la documentation de ce dépôt, sauf les exclusions ci-dessous.

## Ce que la licence ne couvre pas

- **Les audios** : aucun enregistrement audio n'est sous AGPL, ni le corpus
  d'entraînement ni ses versions converties ou découpées. Les audios d'e-reo
  appartiennent à l'association Wen Fa. Aucun droit de les copier, de les rediffuser
  ou d'en entraîner une voix n'est accordé ici : demandez l'accord de leurs ayants
  droit.
- **Les modèles entraînés sur ces audios** (`G_hakka.pth`, points de contrôle) et les
  voix qu'ils produisent. Ils ne sont pas dans ce dépôt et demandent le même accord.
- **Le lexique Wen Fa** : mots, traductions et transcriptions des exports e-reo.
- **[MeloTTS](https://github.com/myshell-ai/MeloTTS)** et son modèle chinois, téléchargés
  puis modifiés par `colab/patch_melo.py` : licence MIT de leurs auteurs.
- **[Modèles](https://github.com/hkilang/TTS-models) et [dictionnaire](https://github.com/hkilang/TTS) de HKILANG** (voix de Hong Kong), téléchargés dans
  l'image du service de voix, et le calcul de `vercel_voix/hkilang.py`, réécrit d'après
  [hkilang/TTS](https://github.com/hkilang/TTS) : licence MIT, Copyright (c) 2024 香港本土語言保育協會
  (texte : `vercel_voix/LICENSE-HKILANG`). Modèle VITS2 de [hon9kon9ize](https://hon9kon9ize.com).
- **`node_modules/`** : `@gradio/client` (ISC) et `fetch-event-stream` (MIT).

## Contributions

En proposant un changement, vous acceptez qu'il soit distribué sous la même
licence (`AGPL-3.0-only`) et vous confirmez avoir le droit de le proposer.
N'ajoutez ni audio ni donnée sous droits.
