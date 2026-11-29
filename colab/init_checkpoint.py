"""Point de départ de l'affinage : le modèle chinois de MeloTTS, agrandi pour le hakka.

Le chargeur de MeloTTS (utils.load_checkpoint) remplace par du hasard toute
table dont la taille change : il perdrait les tables de phonèmes, de tons et
de langues. On construit donc soi-même un G_init.pth aux bonnes dimensions :

- phonèmes : chaque symbole existant reprend sa ligne (retrouvée par son nom
  dans la config du modèle chinois) ; chaque symbole HK_x reprend la ligne de
  son équivalent mandarin (colonne `mandarin` de phonemes.yaml) ;
- tons : tons existants recopiés ; ton hakka k <- ton mandarin indiqué dans
  phonemes.yaml, ton 0 (pause) <- ton 0 du chinois ;
- langue HAK <- langue ZH ;
- locuteur unique <- locuteur ZH.

Usage (depuis MeloTTS/melo, MeloTTS modifié par patch_melo.py) :
    python init_checkpoint.py --config data/hakka/config.json --out G_init.pth
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
ZH_REPO = "myshell-ai/MeloTTS-Chinese"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config.json de l'entraînement")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--melo-dir", type=Path, default=Path.cwd(), help="dossier MeloTTS/melo")
    args = ap.parse_args()

    melo_dir = args.melo_dir.resolve()
    sys.path[:0] = [str(melo_dir), str(melo_dir.parent)]
    import utils  # noqa: E402  (modules de MeloTTS)
    from models import SynthesizerTrn  # noqa: E402
    from text.symbols import language_id_map, language_tone_start_map, symbols  # noqa: E402

    phon = yaml.safe_load((ROOT / "config" / "phonemes.yaml").read_text(encoding="utf-8"))
    zh_cfg = json.loads(Path(hf_hub_download(ZH_REPO, "config.json")).read_text(encoding="utf-8"))
    old = torch.load(hf_hub_download(ZH_REPO, "checkpoint.pth"), map_location="cpu")["model"]

    hps = utils.get_hparams_from_file(str(args.config))
    model = SynthesizerTrn(
        len(symbols),
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )
    new = model.state_dict()

    # Phonèmes
    old_idx = {s: i for i, s in enumerate(zh_cfg["symbols"])}
    w_old, w = old["enc_p.emb.weight"], new["enc_p.emb.weight"].clone()
    missing = []
    for i, s in enumerate(symbols):
        src = s
        if s.startswith("HK_"):
            name = s[3:]
            entry = phon["initials"].get(name) or phon["finals"].get(name) or {}
            src = entry.get("mandarin")
        if src in old_idx:
            w[i] = w_old[old_idx[src]]
        elif s.startswith("HK_"):
            missing.append(s)
    if missing:
        sys.exit(f"Symboles hakka sans équivalent mandarin dans le modèle : {missing}")
    new["enc_p.emb.weight"] = w

    # Tons : la disposition des 11 premiers tons est la même dans les deux versions.
    t_old, t = old["enc_p.tone_emb.weight"], new["enc_p.tone_emb.weight"].clone()
    start = language_tone_start_map["HAK"]
    n_keep = min(len(t_old), start)
    t[:n_keep] = t_old[:n_keep]
    zh0 = language_tone_start_map["ZH"]
    t[start] = t_old[zh0]
    for k, info in phon["tones"].items():
        t[start + int(k)] = t_old[zh0 + int(info["mandarin"])]
    new["enc_p.tone_emb.weight"] = t

    # Langues
    l_old, lw = old["enc_p.language_emb.weight"], new["enc_p.language_emb.weight"].clone()
    lw[: len(l_old)] = l_old
    lw[language_id_map["HAK"]] = l_old[language_id_map["ZH"]]
    new["enc_p.language_emb.weight"] = lw

    # Locuteur : le locuteur ZH devient le locuteur hakka.
    zh_spk = zh_cfg["data"]["spk2id"]["ZH"]
    new["emb_g.weight"] = old["emb_g.weight"][zh_spk : zh_spk + hps.data.n_speakers].clone()

    special = {"enc_p.emb.weight", "enc_p.tone_emb.weight", "enc_p.language_emb.weight", "emb_g.weight"}
    problems = []
    for k, v in new.items():
        if k in special:
            continue
        if k not in old or old[k].shape != v.shape:
            problems.append(k)
        else:
            new[k] = old[k]
    if problems:
        sys.exit(f"Poids absents ou de taille différente dans le modèle chinois : {problems[:20]}")

    model.load_state_dict(new, strict=True)  # vérifie que tout est cohérent
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": new, "iteration": 0, "optimizer": None,
         "learning_rate": hps.train.learning_rate},
        args.out,
    )
    n_hk = sum(s.startswith("HK_") for s in symbols)
    print(f"{args.out} écrit : {len(symbols)} symboles dont {n_hk} hakka, "
          f"{len(t)} tons, {len(lw)} langues.")


if __name__ == "__main__":
    main()
