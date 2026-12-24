# Space Hugging Face, SDK Docker, matériel « CPU basic » (gratuit).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face lance le conteneur avec l'utilisateur 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    WORK_DIR=/home/user/work \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt "gradio==6.34.0"

# Code : hakka-tts (GitHub) et MeloTTS au commit figé, modifié par patch_melo.py.
COPY --chown=user app.py .
RUN python app.py --setup-only

# Le modèle (dossier model/ : G_hakka.pth + config.json), s'il est dans le Space.
COPY --chown=user . .

EXPOSE 7860
CMD ["python", "app.py"]
