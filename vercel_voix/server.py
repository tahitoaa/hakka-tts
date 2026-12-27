"""Service de voix : pinyin hakka -> audio wav, pour la page « Synthèse vocale » du site.

GET /synthesize?texte=ngai²%20hok⁶&vitesse=1  ->  audio/wav
GET /                                         ->  « prêt »

Une même demande donne une réponse gardée par le CDN de Vercel : la réécoute ne
refait aucun calcul, donc ne coûte presque rien. Serveur de la bibliothèque
standard : pas de Gradio, dont les files d'attente en mémoire ne conviennent
pas à un service qui s'éteint et se multiplie tout seul.

Réglages (variables d'environnement) : PORT (80), MODEL_DIR (./model),
MELO_DIR (./MeloTTS/melo), SITE_ORIGIN (site autorisé à lire les réponses).
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "colab"))
from infer import HakkaTTS  # noqa: E402

MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
MELO_DIR = Path(os.environ.get("MELO_DIR", ROOT / "MeloTTS" / "melo"))
SITE_ORIGIN = os.environ.get("SITE_ORIGIN", "https://hakka-tahiti.vercel.app")
MAX_CHARS = 120  # une phrase : borne le temps de calcul, donc le coût, d'une demande
SPEEDS = (0.5, 1.5)
CACHE = "public, max-age=86400, s-maxage=31536000"

tts = HakkaTTS(MODEL_DIR / "config.json", MODEL_DIR / "G_hakka.pth", MELO_DIR, device="cpu")
g2p = sys.modules["melo.text.hakka"]
lock = threading.Lock()  # un calcul à la fois : une instance a un seul processeur


def parse(query: str) -> tuple[str, float]:
    """(texte, vitesse) de la demande ; ValueError, message pour le visiteur, si elle ne va pas."""
    q = parse_qs(query)
    text = " ".join(q.get("texte", [""])[0].split())
    if not text:
        raise ValueError("Saisir du pinyin hakka, par exemple : ngai² hok⁶")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Texte trop long (au plus {MAX_CHARS} caractères).")
    try:
        speed = float(q.get("vitesse", ["1"])[0])
    except ValueError:
        raise ValueError("Vitesse illisible.") from None
    if not SPEEDS[0] <= speed <= SPEEDS[1]:
        raise ValueError(f"Vitesse entre {SPEEDS[0]} et {SPEEDS[1]}.")
    try:
        g2p.g2p(g2p.text_normalize(text))
    except g2p.G2PError as e:  # syllabe inconnue, ton manquant...
        raise ValueError(f"Pinyin non reconnu : {e}") from e
    return text, speed


def to_wav(text: str, speed: float) -> bytes:
    with lock:
        rate, audio = tts(text, speed=speed)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((audio * 32767).astype("<i2").tobytes())
    return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, status: int, kind: str, body: bytes, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("Access-Control-Allow-Origin", SITE_ORIGIN)
        self.end_headers()
        self.wfile.write(body)

    def error(self, status: int, message: str) -> None:
        self.reply(status, "application/json; charset=utf-8",
                   json.dumps({"error": message}, ensure_ascii=False).encode())

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/":
            return self.reply(200, "text/plain; charset=utf-8", "prêt".encode())
        if url.path != "/synthesize":
            return self.error(404, "Adresse inconnue.")
        try:
            text, speed = parse(url.query)
        except ValueError as e:
            return self.error(400, str(e))
        try:
            body = to_wav(text, speed)
        except Exception as e:
            print(f"synthèse en échec pour {text!r} : {e!r}", file=sys.stderr, flush=True)
            return self.error(500, "La synthèse a échoué.")
        self.reply(200, "audio/wav", body, CACHE)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "80"))
    print(f"Voix prête sur le port {port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
