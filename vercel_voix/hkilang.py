"""Voix de Hong Kong de HKILANG : caractères chinois -> audio.

SOURCE : 香港本土語言保育協會 (Association for Conservation of Hong Kong Indigenous
Languages, HKILANG), « 香港圍頭話及客家話文字轉語音 », https://hkilang.org
- modèles ONNX : https://github.com/hkilang/TTS-models
- dictionnaire (chars.csv, hakka_words.csv) et calcul d'origine (infer.ts, g2p.ts,
  réécrits ici avec NumPy) : https://github.com/hkilang/TTS
Licence MIT, Copyright (c) 2024 香港本土語言保育協會. Modèles et dictionnaire
viennent avec l'image Docker, avec leur licence, pas avec ce dépôt.

Le site envoie les caractères saisis et leur pinyin de Tahiti, séparés par « | »
(« 我 愛 屋家|ngai1 oi4 wuk5 ga1 »). Les caractères sont lus avec le dictionnaire
de Hong Kong : c'est du hakka de Hong Kong. Le pinyin de Tahiti ne sert qu'à
choisir entre plusieurs lectures (話 va4 / fa4) et à lire un caractère absent de
leur dictionnaire.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from hakka_g2p import G2PError, HakkaG2P  # noqa: E402

RATE = 44100
SEED = 42  # la même demande donne toujours le même son, gardé par le cache
PARTS = ("emb", "enc", "sdp", "flow", "dec")

# Numéros des symboles du modèle (hakkaSymbolToID dans g2p.ts). NO_MEDIAL : sans i médian.
NO_MEDIAL = "∅"
SYMBOLS = {
    "b": 20, "p": 63, "m": 50, "f": 35, "v": 75, "d": 22, "t": 68, "l": 49,
    "z": 81, "c": 21, "s": 64, "y": 77, "g": 36, "k": 47, "ng": 52, "h": 38, "": 1,
    NO_MEDIAL: 91,
    "a": 2, "ai": 12, "au": 19, "am": 14, "an": 15, "ang": 16, "ap": 17, "at": 18, "ak": 13,
    "e": 23, "ei": 24, "eu": 34, "em": 26, "en": 27, "eng": 28, "ep": 32, "et": 33, "ek": 25,
    "i": 39, "iu": 46, "im": 41, "in": 42, "ing": 43, "ip": 44, "it": 45, "ik": 40,
    "o": 53, "oi": 57, "ou": 62, "on": 59, "ong": 60, "ot": 61, "ok": 58,
    "u": 69, "ui": 70, "un": 72, "ung": 73, "ut": 74, "uk": 71,
    ".": 86, ",": 85, "!": 82, "?": 83,
}
INITIALS = {"zh": "z", "ch": "c", "sh": "s", "j": "z", "q": "c", "x": "s", "n": "l", "w": "v"}
FINALS = {"ao": "au", "iao": "iau", "v": "u", "uo": "o", "uong": "ong"}  # v : le ü, noté ainsi par HakkaG2P

_g2p = HakkaG2P()


def phones(syl) -> list[str]:
    """Une syllabe de Tahiti -> [initiale, i médian, finale] du modèle, qui n'a ni zh/ch/sh
    (lus z/c/s), ni ü (lu u), ni n en initiale (lu l)."""
    if syl.final in ("m", "n", "ng"):  # nasale syllabique : ng2 (« ne pas »)
        return ["", NO_MEDIAL, "m" if syl.final == "m" else "ng"]
    initial = INITIALS.get(syl.initial, syl.initial)
    final = FINALS.get(syl.final, syl.final)
    if re.match(r"i[aeou]", final):
        return [initial, "i", final[1:]]
    return [initial, "i" if initial == "y" else NO_MEDIAL, final]


def hk_phones(reading: str) -> list[str]:
    """Une lecture du dictionnaire de HKILANG (« vuk5 ») -> ses symboles (hakka() de g2p.ts)."""
    m = re.fullmatch(r"(zh|ch|sh|ng|[bpmfvdtnlzcsygkh])?([aeiou][a-z]*)?([1-6])", reading)
    if not m:
        raise G2PError(f"lecture de Hong Kong non reconnue : {reading!r}")
    initial, final = m[1] or "", m[2] or ""
    if not final:
        return ["", NO_MEDIAL, initial]
    initial = "l" if initial == "n" else initial  # le modèle n'a pas n en initiale
    if re.match(r"i[aeou]", final):
        return [initial, "i", final[1:]]
    return [initial, "i" if initial == "y" else NO_MEDIAL, final]


class Lexicon:
    """Le dictionnaire de HKILANG : caractères et mots -> lectures de Hong Kong."""

    def __init__(self, folder: Path):
        self.entries: dict[str, list[list[str]]] = {}
        for name, column in (("chars.csv", "hakka"), ("hakka_words.csv", "pron")):
            with open(folder / name, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    readings = (row[column] or "").split()
                    if len(readings) == len(row["char"]):
                        known = self.entries.setdefault(row["char"], [])
                        if readings not in known:
                            known.append(readings)
        self.longest = max(map(len, self.entries))

    def best(self, chars: str, hints: list) -> list[str]:
        """Parmi les lectures de `chars`, la plus proche du pinyin de Tahiti ; à égalité, la première."""
        def score(readings):
            total = 0
            for reading, hint in zip(readings, hints):
                same = hk_phones(reading) == phones(hint)
                total += 2 * same + (int(reading[-1]) == hint.tone)
            return total

        return max(self.entries[chars], key=score)

    def read(self, text: str) -> list[tuple[str, list[str], int, bool]]:
        """« caractères|pinyin » -> [(écrit, symboles, ton, d'après le pinyin de Tahiti)].
        Les mots d'abord, du plus long au plus court, sans dépasser une espace."""
        hanzi, _, pinyin = text.partition("|")
        hints = _g2p.syllables(re.sub(r"[!?,.]", " ", pinyin))
        if len(hints) != sum(map(is_han, hanzi)):
            raise G2PError("il faut une syllabe de pinyin par caractère")
        out, i, n = [], 0, 0
        while i < len(hanzi):
            c = hanzi[i]
            if c in "!?,.":
                out.append((c, [c], 0, False))
            elif is_han(c):
                size = next((k for k in range(min(self.longest, len(hanzi) - i), 0, -1)
                             if hanzi[i:i + k] in self.entries), 0)
                if size:
                    readings = self.best(hanzi[i:i + size], hints[n:n + size])
                    out += [(r, hk_phones(r), int(r[-1]), False) for r in readings]
                else:
                    size, hint = 1, hints[n]
                    out.append((f"{hint.initial}{hint.final}{hint.tone}", phones(hint), hint.tone, True))
                i, n = i + size, n + size
                continue
            elif not c.isspace():
                raise G2PError(f"caractère inattendu {c!r}")
            i += 1
        if not n:
            raise G2PError("aucun caractère à lire")
        return out


def is_han(c: str) -> bool:
    return "\u3400" <= c <= "\u9fff" or c >= "\U00020000"


def sequence(read) -> tuple[list[int], list[int]]:
    """Lexicon.read() -> numéros des symboles et tons, un blanc (0) entre deux."""
    ids, tones = [0, 0, 0], [0, 0, 0]
    for _, symbols, tone, _ in read:
        for p in symbols:
            ids += [SYMBOLS[p], 0]
            tones += [0 if p == NO_MEDIAL else tone, 0]
    return ids + [0, 0], tones + [0, 0]


def shown(read) -> str:
    """La lecture montrée sur la page : « ngo1 oi4 vuk5 ga1 » ; * : d'après le pinyin de Tahiti."""
    return " ".join(f"{written}{'*' if adapted else ''}" for written, _, tone, adapted in read if tone)


class HkilangTTS:
    """Une voix (« female » ou « male ») : Lexicon.read() -> (fréquence, son)."""

    def __init__(self, folder: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # une instance a un seul processeur
        options.enable_cpu_mem_arena = False  # rend la mémoire après chaque phrase
        # Les gros fichiers sont publiés en morceaux : dec_chunk_0.onnx, dec_chunk_1.onnx…
        self.part = {p: ort.InferenceSession(self.read(folder, p), options, providers=["CPUExecutionProvider"])
                     for p in PARTS}

    @staticmethod
    def read(folder: Path, part: str) -> bytes:
        files = sorted(folder.glob(f"{part}_chunk_*.onnx"), key=lambda f: int(f.stem.rsplit("_", 1)[1]))
        return b"".join(f.read_bytes() for f in files or [folder / f"{part}.onnx"])

    def __call__(self, read, speed: float = 1.0):
        import numpy as np

        def run(part, **inputs):
            session = self.part[part]
            return dict(zip([o.name for o in session.get_outputs()], session.run(None, inputs)))

        ids, tones = sequence(read)
        row = lambda values: np.array([values], dtype=np.int64)  # noqa: E731
        noise = np.random.default_rng(SEED)
        g = run("emb", sid=np.array([0], dtype=np.int64))["g"][..., None]
        enc = run("enc", x=row(ids), t=row(tones), language=row([0] * len(ids)), g=g)
        x, x_mask = enc["xout"], enc["x_mask"]
        zin = (noise.normal(size=(1, 2, x.shape[2])) * 0.6).astype(np.float32)
        logw = run("sdp", x=x, x_mask=x_mask, zin=zin, g=g)["logw"]
        # Durée de chaque symbole, puis ses valeurs répétées d'autant.
        frames = np.ceil(np.exp(logw) * x_mask / speed)[0, 0].astype(int)
        mean, logs = (np.repeat(enc[k], frames, axis=2) for k in ("m_p", "logs_p"))
        z_p = (mean + noise.normal(size=mean.shape) * np.exp(logs) * 0.8).astype(np.float32)
        z = run("flow", z_p=z_p, y_mask=np.ones((1, 1, z_p.shape[2]), np.float32), g=g)["z"]
        audio = run("dec", z_in=z, g=g)["o"].ravel()
        return RATE, np.clip(audio, -1, 1)
