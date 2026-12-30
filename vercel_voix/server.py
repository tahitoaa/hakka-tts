"""Service de voix : pinyin hakka -> audio wav, pour la page « Synthèse vocale » du site.

GET /synthesize?texte=…&vitesse=1.00&exp=…&sig=…  ->  audio/wav
    … &voix=hk-femme (ou hk-homme)            ->  voix de Hong Kong ; texte : caractères|pinyin
GET /                                         ->  « prêt »

Sans « voix », c'est celle de Tahiti (model/). Les voix de Hong Kong sont celles de
l'association HKILANG (hkilang.py) ; l'en-tête X-Lecture donne la lecture de Hong Kong.

L'adresse est signée par le site (hakkadbapp/synthese.py), qui la donne aux
utilisateurs connectés et limite leur nombre d'écoutes. Sans signature valable,
le service refuse avant même de charger PyTorch et le modèle.

Une même demande donne une réponse gardée par le CDN de Vercel : la réécoute ne
refait aucun calcul, donc ne coûte presque rien. Serveur de la bibliothèque
standard : pas de Gradio, dont les files d'attente en mémoire ne conviennent
pas à un service qui s'éteint et se multiplie tout seul.

Réglages (variables d'environnement) : HAKKA_TTS_SECRET (obligatoire, la même
clé que le site), PORT (80), MODEL_DIR (./model),
MELO_DIR (./MeloTTS/melo), HKILANG_DIR (./hkilang), SITE_ORIGIN (site autorisé à lire les réponses).
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import sys
import threading
import time
import wave
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
MELO_DIR = Path(os.environ.get("MELO_DIR", ROOT / "MeloTTS" / "melo"))
HKILANG_DIR = Path(os.environ.get("HKILANG_DIR", ROOT / "hkilang"))
SITE_ORIGIN = os.environ.get("SITE_ORIGIN", "https://hakka-tahiti.vercel.app")
MAX_CHARS = 120  # une phrase : borne le temps de calcul, donc le coût, d'une demande
SPEEDS = (0.5, 1.5)
HK_MAX_CHARS = 200  # les caractères en plus de leur pinyin
PARAMS = {"texte", "vitesse", "exp", "sig"}
HK_VOICES = {"hk-femme": "female", "hk-homme": "male"}  # voix= ; absente : la voix de Tahiti
CACHE = "public, max-age=86400, s-maxage=31536000"

SECRET = os.environ.get("HAKKA_TTS_SECRET", "").strip()
lock = threading.Lock()  # un calcul à la fois : une instance a un seul processeur


@lru_cache(maxsize=1)
def model():
    """(synthèse, module hakka), chargés à la première demande signée (sous lock)."""
    sys.path.insert(0, str(ROOT / "colab"))
    from infer import HakkaTTS

    tts = HakkaTTS(MODEL_DIR / "config.json", MODEL_DIR / "G_hakka.pth", MELO_DIR, device="cpu")
    return tts, sys.modules["melo.text.hakka"]


_hk: dict = {}


def hk_model(voice: str):
    """Une voix de Hong Kong, chargée à sa première demande signée (sous lock).
    Une seule des deux en mémoire, l'autre libérée avant : l'instance porte aussi
    la voix de Tahiti."""
    if voice not in _hk:
        from hkilang import HkilangTTS

        _hk.clear()
        _hk[voice] = HkilangTTS(HKILANG_DIR / "models" / HK_VOICES[voice])
    return _hk[voice]


@lru_cache(maxsize=1)
def hk_lexicon():
    from hkilang import Lexicon

    return Lexicon(HKILANG_DIR / "dictionary")


def signature(secret: str, texte: str, vitesse: str, exp: str, voix: str = "") -> str:
    """La même que dans hakkadbapp/synthese.py du site. Sans voix, la signature
    d'avant les voix de Hong Kong : le site et le service se déploient séparément."""
    message = f"{exp}\n{vitesse}\n{texte}"
    if voix:
        message = f"{voix}\n{message}"
    return hmac.new(secret.encode(), message.encode(), hashlib.sha256).hexdigest()


def signed(query: str, secret: str, now: float) -> dict[str, str] | None:
    """Les paramètres d'une adresse signée par le site et encore valable, sinon None.
    Un paramètre en trop ou en double est refusé : il contournerait le cache."""
    try:
        q = parse_qs(query, keep_blank_values=True, max_num_fields=len(PARAMS) + 1)
    except ValueError:
        return None
    if set(q) - {"voix"} != PARAMS or any(len(v) != 1 for v in q.values()):
        return None
    q = {k: v[0] for k, v in q.items()}
    if "voix" in q and q["voix"] not in HK_VOICES:
        return None
    expected = signature(secret, q["texte"], q["vitesse"], q["exp"], q.get("voix", ""))
    if not hmac.compare_digest(expected.encode(), q["sig"].encode()):
        return None
    return q if q["exp"].isdigit() and int(q["exp"]) > now else None


def parse(q: dict[str, str]) -> tuple[str, float]:
    """(texte, vitesse) de la demande ; ValueError, message pour le visiteur, si elle ne va pas."""
    text = " ".join(q["texte"].split())
    if not text:
        raise ValueError("Saisir du pinyin hakka, par exemple : ngai² hok⁶")
    limit = HK_MAX_CHARS if q.get("voix") else MAX_CHARS
    if len(text) > limit:
        raise ValueError(f"Texte trop long (au plus {limit} caractères).")
    try:
        speed = float(q["vitesse"])
    except ValueError:
        raise ValueError("Vitesse illisible.") from None
    if not SPEEDS[0] <= speed <= SPEEDS[1]:
        raise ValueError(f"Vitesse entre {SPEEDS[0]} et {SPEEDS[1]}.")
    return text, speed


@lru_cache(maxsize=64)
def to_wav(text: str, speed: float, voice: str = "") -> tuple[bytes, str]:
    """Le wav, et la lecture de Hong Kong pour ses voix ; ValueError si le texte
    n'est pas reconnu. À appeler sous lock."""
    if voice:
        from hkilang import G2PError, shown

        try:
            read = hk_lexicon().read(text)
        except G2PError as e:
            raise ValueError(f"Texte non reconnu : {e}") from e
        rate, audio = hk_model(voice)(read, speed=speed)
        return wav(rate, audio), shown(read)
    tts, g2p = model()
    try:
        g2p.g2p(g2p.text_normalize(text))
    except g2p.G2PError as e:  # syllabe inconnue, ton manquant...
        raise ValueError(f"Pinyin non reconnu : {e}") from e
    return wav(*tts(text, speed=speed)), ""


def wav(rate: int, audio) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((audio * 32767).astype("<i2").tobytes())
    return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60  # une connexion muette ne reste pas ouverte

    def reply(self, status: int, kind: str, body: bytes, cache: str = "no-store", reading: str = "") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("Access-Control-Allow-Origin", SITE_ORIGIN)
        if reading:
            self.send_header("X-Lecture", reading)
            self.send_header("Access-Control-Expose-Headers", "X-Lecture")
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
        q = signed(url.query, SECRET, time.time())
        if q is None:
            return self.error(403, "Écoute à demander depuis le site.")
        try:
            text, speed = parse(q)
            with lock:
                body, reading = to_wav(text, speed, q.get("voix", ""))
        except ValueError as e:
            return self.error(400, str(e))
        except Exception as e:
            print(f"synthèse en échec pour {q['texte']!r} : {e!r}", file=sys.stderr, flush=True)
            return self.error(500, "La synthèse a échoué.")
        self.reply(200, "audio/wav", body, CACHE, reading)


if __name__ == "__main__":
    if not SECRET:
        sys.exit("HAKKA_TTS_SECRET manque : le service refuserait tout, ou serait ouvert à tous.")
    port = int(os.environ.get("PORT", "80"))
    print(f"Voix prête sur le port {port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
