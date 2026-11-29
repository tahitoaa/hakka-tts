"""Module de langue « HAK » (hakka) pour MeloTTS.

Copié dans melo/text/ par patch_melo.py, avec hakka_g2p.py et phonemes.yaml.
MeloTTS appelle text_normalize, g2p et get_bert_feature (voir text/cleaner.py).

Les phonèmes hakka portent le préfixe HK_ : ce sont des symboles nouveaux,
distincts des symboles mandarins, mais initialisés à partir d'eux
(init_checkpoint.py). BERT n'est pas utilisé (entrée en pinyin seul) :
get_bert_feature renvoie des zéros, comme `disable_bert`.
"""
import re
import unicodedata
from pathlib import Path

from .hakka_g2p import _SUPERSCRIPTS, G2PError, HakkaG2P
from .symbols import punctuation

PREFIX = "HK_"
_g2p = HakkaG2P(Path(__file__).with_name("phonemes.yaml"))

_CJK = re.compile(r"[㐀-鿿豈-﫿\U00020000-\U0003134f]")
_PUNCT = str.maketrans({"，": ",", "、": ",", "；": ",", "：": ",", ";": ",", ":": ",",
                        "。": ".", "？": "?", "！": "!"})
# syllabe | ponctuation gardée comme pause | séparateurs ignorés | reste = erreur
_TOKEN = re.compile(r"([a-zv]+[0-9]?)|([!?…,.])|([\s'\-]+)|(.)")


def text_normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def g2p(text: str):
    """'ngai² hok⁶ 我学' -> phonèmes, tons, nombre de phonèmes par syllabe.

    Tout ce qui suit le premier caractère chinois est ignoré. Comme pour le
    chinois dans MeloTTS, la séquence est encadrée par "_" (ton 0) ; la
    ponctuation (ton 0) est rattachée à la syllabe qui la précède dans word2ph.
    """
    m = _CJK.search(text)
    pinyin = text[: m.start()] if m else text
    pinyin = pinyin.lower().translate(_SUPERSCRIPTS).translate(_PUNCT)
    pinyin = pinyin.replace("ü", "v")
    phones, tones, word2ph = ["_"], [0], [1]
    for m in _TOKEN.finditer(pinyin):
        syl, punct, _sep, other = m.groups()
        if other:
            raise G2PError(f"caractère inattendu {other!r} dans {text!r}")
        if punct:
            if punct in punctuation:
                phones.append(punct)
                tones.append(0)
                word2ph[-1] += 1
        elif syl:
            if not syl[-1].isdigit():
                raise G2PError(f"syllabe sans ton : {syl!r} dans {text!r}")
            s = _g2p.syllable(syl)
            ph = ([PREFIX + s.initial] if s.initial else []) + [PREFIX + s.final]
            phones += ph
            tones += [s.tone] * len(ph)
            word2ph.append(len(ph))
    if len(word2ph) == 1:
        raise G2PError(f"aucune syllabe dans {text!r}")
    phones.append("_")
    tones.append(0)
    word2ph.append(1)
    return phones, tones, word2ph


def get_bert_feature(norm_text, word2ph, device=None):
    import torch

    return torch.zeros(1024, sum(word2ph))
