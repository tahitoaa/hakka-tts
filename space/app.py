"""Démo web : pinyin hakka -> audio (Hugging Face Space, Gradio).

Au démarrage :
1. récupère hakka-tts (ce dépôt) et MeloTTS au commit figé, applique patch_melo.py ;
2. charge le modèle : dossier ./model (G_hakka.pth + config.json, issus de
   l'étape 7 du notebook) ou, à défaut, le dépôt de modèle Hugging Face
   indiqué par la variable MODEL_REPO.

L'API `/synthesize` (texte, vitesse) -> audio est appelée par la page
« Synthèse vocale » du site hakka-tahiti.

`python app.py --setup-only` fait seulement l'étape 1 : le Dockerfile l'appelle
pendant la construction de l'image, pour que le Space démarre plus vite.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WORK_DIR", "/tmp/hakka"))
HAKKA_TTS_URL = "https://github.com/tahitoaa/hakka-tts.git"
HAKKA_TTS_REV = os.environ.get("HAKKA_TTS_REV", "main")
MELO_URL = "https://github.com/myshell-ai/MeloTTS.git"
MELO_REV = "2091453"  # même commit que l'entraînement
EXAMPLES = ["sap⁵mi³ ngan³", "ngai² hok⁶", "a¹kiu¹"]
MAX_CHARS = 300  # environ 50 syllabes : limite le temps de calcul sur CPU


def run(*cmd: str) -> None:
    subprocess.run(cmd, check=True)


def setup_code() -> tuple[Path, Path]:
    """Dépôt hakka-tts local (si l'app tourne depuis lui) ou cloné, et MeloTTS modifié."""
    WORK.mkdir(parents=True, exist_ok=True)
    repo = HERE.parent if (HERE.parent / "colab" / "patch_melo.py").exists() else WORK / "hakka-tts"
    if not (repo / "colab").exists():
        run("git", "clone", "-q", "--depth", "1", "--branch", HAKKA_TTS_REV, HAKKA_TTS_URL, str(repo))
    melo = WORK / "MeloTTS"
    if not melo.exists():
        run("git", "clone", "-q", MELO_URL, str(melo))
        run("git", "-C", str(melo), "checkout", "-q", MELO_REV)
        run(sys.executable, str(repo / "colab" / "patch_melo.py"), str(melo))
    return repo, melo


def model_files() -> tuple[Path, Path]:
    local = Path(os.environ.get("MODEL_DIR", HERE / "model"))
    if (local / "config.json").exists():
        ckpt = local / "G_hakka.pth"
        return local / "config.json", ckpt
    repo_id = os.environ.get("MODEL_REPO")
    if not repo_id:
        raise SystemExit("Pas de modèle : dossier ./model absent et variable MODEL_REPO non définie.")
    from huggingface_hub import hf_hub_download
    return (Path(hf_hub_download(repo_id, "config.json")),
            Path(hf_hub_download(repo_id, "G_hakka.pth")))


repo, melo = setup_code()
if "--setup-only" in sys.argv:
    print(f"Code prêt : {repo}, {melo}")
    sys.exit(0)
sys.path.insert(0, str(repo / "colab"))
from infer import HakkaTTS  # noqa: E402

config, ckpt = model_files()
tts = HakkaTTS(config, ckpt, melo / "melo", device="cpu")


def synthesize(text: str, speed: float = 1.0):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Saisir du pinyin hakka, par exemple : ngai² hok⁶")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Texte trop long (au plus {MAX_CHARS} caractères).")
    try:
        return tts(text, speed=float(speed))
    except Exception as e:  # syllabe inconnue, ton manquant...
        raise gr.Error(f"Pinyin non reconnu : {e}") from e


with gr.Blocks(title="Synthèse vocale hakka") as demo:
    gr.Markdown("# Synthèse vocale hakka\nSaisir du pinyin hakka, tons en chiffres ou en exposant "
                "(`ngai2 hok6` ou `ngai² hok⁶`).")
    with gr.Row():
        text = gr.Textbox(label="Pinyin hakka", value=EXAMPLES[0], scale=4)
        speed = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="Vitesse", scale=1)
    button = gr.Button("Écouter", variant="primary")
    audio = gr.Audio(label="Audio", type="numpy", autoplay=True)
    gr.Examples(EXAMPLES, inputs=text)
    button.click(synthesize, [text, speed], audio, api_name="synthesize")
    text.submit(synthesize, [text, speed], audio)

if __name__ == "__main__":
    # Docker : écoute sur toutes les interfaces, port 7860 (app_port du README).
    demo.queue(max_size=20).launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                                   server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
