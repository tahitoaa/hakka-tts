"""Découpe du pinyin hakka en (initiale, finale, ton) et en jetons pour le TTS.

Exemple :
    >>> from hakka_g2p import HakkaG2P
    >>> g2p = HakkaG2P()
    >>> g2p.syllable("ngai2")
    Syllable(initial='ng', final='ai', tone=2)
    >>> g2p.tokens("ngai2 hok6")
    (['ng', 'ai', 'h', 'ok'], [2, 2, 6, 6])
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "phonemes.yaml"
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


@dataclass(frozen=True)
class Syllable:
    initial: str  # "" quand il n'y a pas d'initiale
    final: str
    tone: int


class G2PError(ValueError):
    pass


class HakkaG2P:
    def __init__(self, config_path: Path | str = DEFAULT_CONFIG):
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.initials: dict = cfg["initials"]
        self.finals: dict = cfg["finals"]
        self.tones: dict = {int(k): v for k, v in cfg["tones"].items()}
        self.checked_codas = tuple(cfg.get("checked_codas", []))
        # Initiales triées de la plus longue à la plus courte (ng avant n).
        self._initials_sorted = sorted(self.initials, key=len, reverse=True)

    @staticmethod
    def normalize(text: str) -> str:
        """Met le texte sous la forme « syl1 syl2 » attendue par `syllable`.

        Accepte la notation des corpus e_reo : tons en exposant (a¹kiu¹),
        syllabes collées, caractères chinois et ponctuation en fin de ligne.
        """
        text = unicodedata.normalize("NFC", text).lower()
        text = text.translate(_SUPERSCRIPTS).replace("ü", "v")
        text = re.sub(r"[^a-z0-9\s'-]", " ", text)  # hanzi, ponctuation...
        return re.sub(r"([0-9])(?=[a-z])", r"\1 ", text)  # a1kiu1 -> a1 kiu1

    def syllable(self, syl: str) -> Syllable:
        syl = self.normalize(syl).strip()
        m = re.fullmatch(r"([a-z]+)([0-9])", syl)
        if not m:
            raise G2PError(f"syllabe sans ton numérique : {syl!r}")
        body, tone = m.group(1), int(m.group(2))
        if tone not in self.tones:
            raise G2PError(f"ton inconnu {tone} dans {syl!r}")

        # On garde la première découpe dont la finale existe (initiale la plus
        # longue d'abord), puis on essaie sans initiale (ex. "an1", "ng2").
        candidates = [i for i in self._initials_sorted if body.startswith(i)] + [""]
        for ini in candidates:
            fin = body[len(ini):]
            if fin in self.finals:
                self._check_tone(fin, tone, syl)
                return Syllable(ini, fin, tone)
        raise G2PError(f"syllabe non reconnue : {syl!r}")

    def _check_tone(self, fin: str, tone: int, syl: str) -> None:
        checked = fin.endswith(self.checked_codas) and fin not in ("m", "n", "ng")
        if checked != bool(self.tones[tone].get("checked")):
            raise G2PError(f"ton {tone} incompatible avec la finale {fin!r} dans {syl!r}")

    def syllables(self, text: str) -> list[Syllable]:
        parts = re.split(r"[\s'-]+", self.normalize(text).strip())
        return [self.syllable(p) for p in parts if p]

    def tokens(self, text: str) -> tuple[list[str], list[int]]:
        """Phonèmes et tons alignés (un ton par phonème, comme MeloTTS)."""
        phones, tones = [], []
        for s in self.syllables(text):
            for p in ([s.initial] if s.initial else []) + [s.final]:
                phones.append(p)
                tones.append(s.tone)
        return phones, tones

    def mandarin_init(self, symbol: str, kind: str) -> str | None:
        """Phonème mandarin le plus proche, pour initialiser un embedding."""
        table = self.initials if kind == "initial" else self.finals
        return (table.get(symbol) or {}).get("mandarin")


if __name__ == "__main__":
    import sys

    g2p = HakkaG2P()
    for line in sys.argv[1:] or sys.stdin:
        try:
            print(line.strip(), "->", g2p.tokens(line))
        except G2PError as e:
            print(line.strip(), "-> ERREUR:", e)
