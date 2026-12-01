"""Synthèse : pinyin hakka -> wav, avec un modèle affiné.

Usage (depuis MeloTTS/melo, MeloTTS modifié par patch_melo.py) :
    python infer.py --config logs/hakka/config.json --ckpt logs/hakka/G_5000.pth \\
        --text "ngai² hok⁶" --out essai.wav
Sans --ckpt, prend le G_<étape>.pth le plus avancé du dossier de la config,
ou G_hakka.pth (modèle téléchargé à l'étape 7 du notebook).
"""
from __future__ import annotations

import argparse
import re
import sys
import wave
from pathlib import Path

import numpy as np
import torch


def find_checkpoint(folder: Path) -> Path:
    """G_<étape>.pth le plus avancé, sinon G_hakka.pth (modèle téléchargé, étape 7)."""
    steps = {int(m.group(1)): p for p in folder.glob("G_*.pth")
             if (m := re.fullmatch(r"G_(\d+)\.pth", p.name))}
    if steps:
        return steps[max(steps)]
    if (folder / "G_hakka.pth").exists():
        return folder / "G_hakka.pth"
    sys.exit(f"Aucun G_*.pth dans {folder} : préciser --ckpt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", type=Path, default=Path("hakka.wav"))
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--melo-dir", type=Path, default=Path.cwd())
    args = ap.parse_args()

    melo_dir = args.melo_dir.resolve()
    sys.path[:0] = [str(melo_dir), str(melo_dir.parent)]
    import utils  # noqa: E402  (modules de MeloTTS)
    from models import SynthesizerTrn  # noqa: E402

    hps = utils.get_hparams_from_file(str(args.config))
    ckpt = args.ckpt or find_checkpoint(args.config.parent)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SynthesizerTrn(
        len(hps.symbols),
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        num_tones=hps.num_tones,
        num_languages=hps.num_languages,
        **hps.model,
    ).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"], strict=True)

    symbol_to_id = {s: i for i, s in enumerate(hps.symbols)}
    bert, ja_bert, phones, tones, lang_ids = utils.get_text_for_tts_infer(
        args.text, "HAK", hps, device, symbol_to_id
    )
    with torch.no_grad():
        audio = model.infer(
            phones.to(device).unsqueeze(0),
            torch.LongTensor([phones.size(0)]).to(device),
            torch.LongTensor([0]).to(device),
            tones.to(device).unsqueeze(0),
            lang_ids.to(device).unsqueeze(0),
            bert.to(device).unsqueeze(0),
            ja_bert.to(device).unsqueeze(0),
            sdp_ratio=0.2, noise_scale=0.6, noise_scale_w=0.8,
            length_scale=1.0 / args.speed,
        )[0][0, 0].cpu().float().numpy()

    data = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(args.out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(hps.data.sampling_rate)
        w.writeframes(data.tobytes())
    print(f"{args.out} ({len(data) / hps.data.sampling_rate:.2f} s, modèle {ckpt.name})")


if __name__ == "__main__":
    main()
