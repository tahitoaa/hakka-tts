"""Ajoute la langue « HAK » à une copie de MeloTTS (commit 2091453).

Usage : python colab/patch_melo.py /content/MeloTTS

- copie hakka.py, hakka_g2p.py et phonemes.yaml dans melo/text/ ;
- symbols.py : symboles HK_*, 7 tons (0 = pause, 1 à 6) et une langue en plus,
  ajoutés À LA FIN pour garder les numéros des symboles existants ;
- cleaner.py : langues chargées sans erreur si leurs dépendances manquent
  (MeCab, g2p_en...), et enregistrement de HAK ;
- text/__init__.py : get_bert renvoie le module hakka pour HAK.

Le script peut être relancé : ce qui est déjà modifié est laissé tel quel.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MARK = "# --- hakka (ajouté par patch_melo.py) ---"
PREFIX = "HK_"

TOLERANT_IMPORT = '''import importlib as _il


def _load(name):
    # Les langues dont les dépendances manquent (MeCab, g2p_en...) sont ignorées.
    try:
        return _il.import_module("." + name, __package__)
    except Exception as e:
        print(f"[hakka] langue {name} non chargée : {e}")
        return None


chinese, japanese, english, chinese_mix, korean, french, spanish = (
    _load(n) for n in ("chinese", "japanese", "english", "chinese_mix", "korean", "french", "spanish")
)
'''


def hakka_symbols() -> list[str]:
    cfg = yaml.safe_load((ROOT / "config" / "phonemes.yaml").read_text(encoding="utf-8"))
    return sorted({PREFIX + s for s in list(cfg["initials"]) + list(cfg["finals"])})


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        return
    if text.count(old) != 1:
        sys.exit(f"{path} : texte attendu introuvable, version de MeloTTS différente ?\n{old}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def append_once(path: Path, block: str) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK not in text:
        path.write_text(text.rstrip() + "\n\n" + MARK + "\n" + block, encoding="utf-8")


def main(melo_root: Path) -> None:
    text_dir = melo_root / "melo" / "text"
    shutil.copy(HERE / "hakka.py", text_dir / "hakka.py")
    shutil.copy(ROOT / "scripts" / "hakka_g2p.py", text_dir / "hakka_g2p.py")
    shutil.copy(ROOT / "config" / "phonemes.yaml", text_dir / "phonemes.yaml")

    append_once(text_dir / "symbols.py", f"""hak_symbols = {hakka_symbols()!r}
symbols = symbols + hak_symbols
num_hak_tones = 7  # 0 (pause, ponctuation) + tons 1 à 6
language_tone_start_map["HAK"] = num_tones
num_tones = num_tones + num_hak_tones
language_id_map["HAK"] = num_languages
num_languages = num_languages + 1
""")

    cleaner = text_dir / "cleaner.py"
    replace_once(
        cleaner,
        "from . import chinese, japanese, english, chinese_mix, korean, french, spanish\n",
        TOLERANT_IMPORT,
    )
    append_once(cleaner, 'from . import hakka\nlanguage_module_map["HAK"] = hakka\n')

    replace_once(
        text_dir / "__init__.py",
        "    from .chinese_bert import get_bert_feature as zh_bert\n",
        '    if language == "HAK":\n'
        "        from .hakka import get_bert_feature as hak_bert\n"
        "        return hak_bert(norm_text, word2ph, device)\n"
        "    from .chinese_bert import get_bert_feature as zh_bert\n",
    )
    # Le serveur S3 de MyShell ne sert plus les poids pré-entraînés G/D/DUR (404) :
    # le générateur vient de G_init.pth (--pretrain_G), les discriminateurs partent de zéro.
    replace_once(
        melo_root / "melo" / "train.py",
        "    pretrain_G, pretrain_D, pretrain_dur = load_pretrain_model()\n",
        "    try:\n"
        "        pretrain_G, pretrain_D, pretrain_dur = load_pretrain_model()\n"
        "    except Exception as e:  # serveur S3 de MyShell fermé\n"
        '        print(f"[hakka] poids pré-entraînés indisponibles ({e}) : D et DUR partent de zéro")\n'
        "        pretrain_G = pretrain_D = pretrain_dur = None\n",
    )
    # 16 processus de chargement pour 2 processeurs sur Colab : risque de blocage.
    replace_once(
        melo_root / "melo" / "train.py",
        "        num_workers=16,\n",
        "        num_workers=min(16, os.cpu_count() or 2),  # [hakka] Colab : 2 processeurs\n",
    )
    # matplotlib >= 3.10 n'a plus canvas.tostring_rgb : l'image TensorBoard du
    # spectrogramme plantait au premier pas de chaque époque.
    utils_py = melo_root / "melo" / "utils.py"
    text = utils_py.read_text(encoding="utf-8")
    old = ('    data = np.fromstring(fig.canvas.tostring_rgb(), dtype=np.uint8, sep="")\n'
           '    data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))\n')
    new = "    data = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()  # [hakka] matplotlib récent\n"
    if new not in text:
        if text.count(old) != 2:
            sys.exit(f"{utils_py} : texte attendu introuvable, version de MeloTTS différente ?")
        utils_py.write_text(text.replace(old, new), encoding="utf-8")
    print(f"MeloTTS modifié : {len(hakka_symbols())} symboles hakka ajoutés.")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/content/MeloTTS"))
